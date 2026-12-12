"""Affine GRPO task trainer: rejection-sampling fine-tuning of the text decoder with LoRA, under torchrun.

Reads the request written by affine_pipeline.py and the train/dev files written by affine_data.py, trains until the
request's training deadline, keeps the adapter with the best dev loss (token cross-entropy on held-out correct traces)
and saves it small (affine_weights.save_adapter). The pipeline merges it into the original checkpoint layout.

Prompts are rendered exactly as the evaluator renders them (validator/evaluation/grpo_generation.render_prompt): the
ORIGINAL model's chat template on [system, user] with a generation prompt and thinking on, tokenised without special
tokens. The target is the trace as the model would continue it, closed by the EOS token. Loss is on target tokens only.

Exit: success.txt in --output_dir once the adapter (or a "skipped" report) is written.
"""
import quiet_mode  # noqa: F401  (first: quiet by default, SN56_VERBOSE=1 for logs)
import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from datetime import timezone



def _fla_guard() -> str:
    """Keep flash-linear-attention (on PYTHONPATH from affine_pipeline) only if its kernels import here, and not on the
    third and later attempts, so a kernel problem costs at most two attempts. Runs before transformers is imported:
    transformers picks the Gated-DeltaNet fast path at import time."""
    dirs = [p for p in sys.path if p.rstrip("/").endswith("fla_pkgs")]
    if not dirs:
        return "absent"
    reason = None
    if os.environ.get("SN56_AFFINE_FLA", "1").strip() == "0":
        reason = "disabled"
    elif int(os.environ.get("SN56_ATTEMPT", "0") or 0) >= 2:
        reason = "attempt>=2"
    else:
        try:
            from fla.modules import FusedRMSNormGated  # noqa: F401
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
            return "on"
        except Exception as exc:
            reason = f"import failed: {type(exc).__name__}: {exc}"[:200]
    for d in dirs:
        while d in sys.path:
            sys.path.remove(d)
    for name in [m for m in sys.modules if m == "fla" or m.startswith("fla.")]:
        del sys.modules[name]
    return f"off ({reason})"


FLA_STATE = _fla_guard()

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

import affine_weights  # noqa: E402
from affine_data import normalize_output  # noqa: E402
from affine_data import render_prompt  # noqa: E402

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                "gate_proj", "up_proj", "down_proj")
CE_CHUNK = 1024


def env_float(name, default):
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def env_int(name, default):
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))


def log(msg):
    if RANK == 0:
        print(f"[sn56][affine] {msg}", flush=True)


def parse_end_time(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


# ------------------------------------------------------------------------------------------- data

def eos_id(tokenizer):
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tokenizer.get_vocab() else None
    if im_end is not None and im_end not in ids:
        ids.insert(0, int(im_end))
    return ids[0] if ids else None


LOOP_NGRAM_TOKENS = 48  # the evaluator's loop rule (GRPO_EVAL_LOOP_*): a sample in which one 48-token sequence
LOOP_REPEATS = 10       # appears 10 times is stopped and scores 0, so no target that does it is trained on


def has_loop(ids, n=LOOP_NGRAM_TOKENS, repeats=LOOP_REPEATS):
    if len(ids) < n * repeats:
        return False
    from array import array
    b = array("i", ids).tobytes()
    width, counts = n * 4, {}
    for i in range(0, len(b) - width + 1, 4):
        key = b[i:i + width]
        c = counts.get(key, 0) + 1
        if c >= repeats:
            return True
        counts[key] = c
    return False


def encode_examples(tokenizer, examples, system_prompt, max_length, stats=None):
    eos = eos_id(tokenizer)
    cache, out, dropped = {}, [], 0
    stats = stats if stats is not None else {}
    for ex in examples:
        p = ex["prompt"]
        if p not in cache:
            cache[p] = render_prompt(tokenizer, p, system_prompt)
        ptext, pids = cache[p]
        target = normalize_output(ptext, ex["output"])
        tids = tokenizer.encode(target, add_special_tokens=False)
        if eos is not None:
            tids = tids + [eos]
        if len(pids) + len(tids) > max_length or len(tids) < 2:
            dropped += 1
            stats["too_long"] = stats.get("too_long", 0) + 1
            continue
        if has_loop(tids):
            dropped += 1
            stats["loops"] = stats.get("loops", 0) + 1
            continue
        out.append({"ids": list(pids) + list(tids), "start": len(pids)})
    return out, dropped


def snake_shard(batch, world, rank):
    """Indices of rank's share of a global batch, longest first in snake order, so ranks get similar token counts."""
    order = sorted(range(len(batch)), key=lambda i: -len(batch[i]["ids"]))
    mine = []
    for pos, idx in enumerate(order):
        lap, off = divmod(pos, world)
        r = off if lap % 2 == 0 else world - 1 - off
        if r == rank:
            mine.append(batch[idx])
    return mine


# ------------------------------------------------------------------------------------------- model

def _ce_sum(h, w, tgt):
    return F.cross_entropy(F.linear(h, w).float(), tgt, reduction="sum")


class TargetLoss(nn.Module):
    """Sum of target-token cross-entropy, computed chunk by chunk from the decoder's hidden states so the
    [tokens x vocab] logits (248k vocab) never exist at once; each chunk is recomputed in backward."""

    def __init__(self, peft_model):
        super().__init__()
        self.peft_model = peft_model

    def forward(self, input_ids, start):
        base = self.peft_model.get_base_model()
        out = base.model(input_ids=input_ids, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        h = hidden[0, start - 1:-1]
        tgt = input_ids[0, start:]
        w = base.get_output_embeddings().weight
        total = h.new_zeros((), dtype=torch.float32)
        for c in range(0, h.shape[0], CE_CHUNK):
            hc, tc = h[c:c + CE_CHUNK], tgt[c:c + CE_CHUNK]
            if self.training and torch.is_grad_enabled():
                total = total + checkpoint(_ce_sum, hc, w, tc, use_reentrant=False)
            else:
                total = total + _ce_sum(hc, w, tc)
        return total


def lora_targets(model):
    names = set()
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(mod, nn.Linear) and leaf in LORA_TARGETS and "visual" not in name:
            names.add(leaf)
    if not names:  # an unknown architecture: every linear layer but the head
        names = {n.rsplit(".", 1)[-1] for n, m in model.named_modules()
                 if isinstance(m, nn.Linear) and "lm_head" not in n}
    return sorted(names)


def lora_snapshot(peft_model):
    """module name (text-model naming) -> (A, B, scaling), on CPU."""
    from peft.tuners.lora import LoraLayer
    snap = {}
    for name, mod in peft_model.named_modules():
        if isinstance(mod, LoraLayer) and "default" in getattr(mod, "lora_A", {}):
            clean = name
            for prefix in ("base_model.model.", "base_model."):
                if clean.startswith(prefix):
                    clean = clean[len(prefix):]
                    break
            snap[clean] = (mod.lora_A["default"].weight.detach().float().cpu().clone(),
                           mod.lora_B["default"].weight.detach().float().cpu().clone(),
                           float(mod.scaling["default"]))
    return snap


# ------------------------------------------------------------------------------------------- loop

def all_reduce_sum(values, device):
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if WORLD > 1:
        dist.all_reduce(t)
    return t.tolist()


def broadcast_flag(flag, device):
    t = torch.tensor([1 if flag else 0], device=device)
    if WORLD > 1:
        dist.broadcast(t, src=0)
    return bool(t.item())


@torch.no_grad()
def dev_loss(loss_mod, dev, device):
    loss_mod.eval()
    mine = dev[RANK::WORLD]
    s, n = 0.0, 0
    for ex in mine:
        ids = torch.tensor([ex["ids"]], device=device)
        s += float(loss_mod(ids, ex["start"]))
        n += len(ex["ids"]) - ex["start"]
    s, n = all_reduce_sum([s, n], device)
    loss_mod.train()
    return s / max(1.0, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--per_device_train_batch_size", type=int, default=1)  # kept for the OOM retry contract
    ap.add_argument("--learning_rate", type=float, default=None)
    args = ap.parse_args()

    with open(args.request_path) as f:
        req = json.load(f)["train_request"]
    hp = req["affine"]
    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "affine_train_report.json")
    adapter_path = os.path.join(args.output_dir, "affine_adapter.safetensors")
    for stale in (report_path, adapter_path, os.path.join(args.output_dir, "success.txt")):
        if RANK == 0 and os.path.exists(stale):
            os.remove(stale)

    t_launch = time.time()
    train_deadline = parse_end_time(req["end_time"]) - float(hp["reserve_seconds"])

    use_cuda = torch.cuda.is_available()  # CPU (gloo) only for local tests
    if WORLD > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    if use_cuda:
        torch.cuda.set_device(LOCAL_RANK)
    device = torch.device("cuda", LOCAL_RANK) if use_cuda else torch.device("cpu")
    torch.manual_seed(int(hp["seed"]))
    random.seed(int(hp["seed"]))

    def finish(report):
        if RANK == 0:
            report["wall_secs"] = round(time.time() - t_launch, 1)
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2)
            with open(os.path.join(args.output_dir, "success.txt"), "w") as f:
                f.write("ok\n")
        if WORLD > 1:
            dist.barrier()
            dist.destroy_process_group()

    if train_deadline - time.time() < float(hp["min_train_seconds"]):
        log(f"only {train_deadline - time.time():.0f}s before the training deadline: skipping training")
        finish({"skipped": "no_time"})
        return

    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer
    from peft import LoraConfig
    from peft import get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(req["model_path"])
    with open(req["affine_train_path"]) as f:
        train_raw = json.load(f)
    with open(req["affine_dev_path"]) as f:
        dev_raw = json.load(f)
    max_length = int(req.get("max_length") or hp["max_length"])
    drop_stats = {}
    train, dropped = encode_examples(tokenizer, train_raw, req.get("system_prompt"), max_length, drop_stats)
    dev, dev_dropped = encode_examples(tokenizer, dev_raw, req.get("system_prompt"), max_length)
    log(f"encoded train={len(train)} (dropped {dropped}: {drop_stats}), dev={len(dev)} "
        f"(dropped {dev_dropped}); mean train tokens={sum(len(e['ids']) for e in train) / max(1, len(train)):.0f}")
    if len(train) < int(hp["min_examples"]):
        finish({"skipped": "too_few_examples", "train": len(train)})
        return

    attn = os.environ.get("SN56_AFFINE_ATTN", "sdpa")
    model = AutoModelForCausalLM.from_pretrained(req["model_path"], dtype=torch.bfloat16, attn_implementation=attn,
                                                 device_map={"": LOCAL_RANK} if use_cuda else None)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = lora_targets(model)
    lcfg = LoraConfig(r=int(hp["lora_r"]), lora_alpha=int(hp["lora_alpha"]), lora_dropout=0.0, bias="none",
                      target_modules=targets, task_type="CAUSAL_LM")
    peft_model = get_peft_model(model, lcfg)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    log(f"fla fast path: {FLA_STATE}")
    log(f"model {type(model).__name__}, LoRA r={hp['lora_r']} alpha={hp['lora_alpha']} on {targets}: "
        f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable")
    loss_mod = TargetLoss(peft_model).to(device)
    loss_mod.train()
    if WORLD > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        ddp = DDP(loss_mod, device_ids=[LOCAL_RANK] if use_cuda else None, find_unused_parameters=False, broadcast_buffers=False)
    else:
        ddp = loss_mod
    peak_lr = float(args.learning_rate or hp["learning_rate"])
    opt = torch.optim.AdamW(params, lr=peak_lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, fused=use_cuda)

    global_batch = max(WORLD, min(int(hp["global_batch"]), len(train)) // WORLD * WORLD)
    steps_per_epoch = max(1, len(train) // global_batch)
    max_steps = max(1, int(steps_per_epoch * float(hp["max_epochs"])))
    warmup = max(1, min(int(hp["warmup_steps"]), max_steps // 10 or 1))
    min_ratio = float(hp["min_lr_ratio"])

    base_dev = dev_loss(loss_mod, dev, device) if dev else None
    log(f"base dev loss={base_dev}")
    best = {"dev": base_dev, "step": 0, "snap": None}
    t_train0 = time.time()
    budget = max(60.0, train_deadline - t_train0)
    eval_fracs = [float(x) for x in str(hp["eval_fracs"]).split(",") if x.strip()]
    next_eval = 0
    rng = random.Random(int(hp["seed"]))

    def epochs():
        while True:
            idx = list(range(len(train)))
            rng.shuffle(idx)
            for i in range(0, len(idx) - global_batch + 1, global_batch):
                yield [train[j] for j in idx[i:i + global_batch]]

    batches = epochs()
    step, tokens_seen, skipped_nonfinite = 0, 0, 0
    history = []

    def evaluate(tag):
        dl = dev_loss(loss_mod, dev, device) if dev else None
        history.append({"step": step, "frac": round((time.time() - t_train0) / budget, 3), "dev": dl, "tag": tag})
        log(f"eval[{tag}] step={step} dev={dl} (base {base_dev}, best {best['dev']} @ {best['step']})")
        if dl is not None and math.isfinite(dl) and (best["snap"] is None or dl < best["dev"]):
            best.update(dev=dl, step=step, snap=lora_snapshot(peft_model) if RANK == 0 else {})
        elif dl is None and RANK == 0:
            best.update(step=step, snap=lora_snapshot(peft_model))

    while True:
        frac = max((time.time() - t_train0) / budget, step / max_steps)
        stop = broadcast_flag(frac >= 1.0 or step >= max_steps, device)
        if stop:
            break
        batch = next(batches)
        mine = snake_shard(batch, WORLD, RANK)
        n_local = sum(len(e["ids"]) - e["start"] for e in mine)
        n_global = all_reduce_sum([n_local], device)[0]

        lr = peak_lr * min(1.0, (step + 1) / warmup) * (
            min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for k, ex in enumerate(mine):
            ids = torch.tensor([ex["ids"]], device=device)
            sync = (k == len(mine) - 1)
            ctx = ddp.no_sync() if (WORLD > 1 and not sync) else _nullctx()
            with ctx:
                loss = ddp(ids, ex["start"]) * (WORLD / max(1.0, n_global))
                loss.backward()
            loss_sum += float(loss.detach()) / WORLD * max(1.0, n_global)
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        finite = bool(torch.isfinite(gnorm))  # identical on every rank: gradients are all-reduced
        if finite:
            opt.step()
        else:
            skipped_nonfinite += 1
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens_seen += int(n_global)
        if step % 10 == 0 or step == 1:
            tl = all_reduce_sum([loss_sum], device)[0] / max(1.0, n_global)
            el = time.time() - t_train0
            log(f"step {step}/{max_steps} loss={tl:.4f} lr={lr:.2e} gnorm={float(gnorm):.3f} "
                f"tok/s={tokens_seen / max(1e-6, el):.0f} frac={frac:.3f}")
        if skipped_nonfinite > 20:
            log("too many non-finite steps; stopping")
            break
        frac_now = max((time.time() - t_train0) / budget, step / max_steps)
        # The decision to evaluate must be identical on every rank: dev_loss all-reduces, so one rank evaluating while
        # another does not would deadlock. Rank 0 decides and broadcasts.
        do_eval = broadcast_flag(next_eval < len(eval_fracs) and frac_now >= eval_fracs[next_eval], device)
        if do_eval:
            next_eval += 1  # advance one threshold per evaluation, in lockstep across ranks
            evaluate(f"f{frac_now:.2f}")

    if step > 0 and (not history or history[-1]["step"] != step):
        evaluate("final")

    report = {"steps": step, "max_steps": max_steps, "global_batch": global_batch, "tokens": tokens_seen,
              "train_examples": len(train), "dev_examples": len(dev), "base_dev": base_dev, "best_dev": best["dev"],
              "best_step": best["step"], "history": history, "lr": peak_lr, "skipped_nonfinite": skipped_nonfinite,
              "improved": bool(best["step"] > 0 and (base_dev is None or (best["dev"] is not None
                                                                           and best["dev"] < base_dev)))}
    if RANK == 0 and best["snap"] and best["step"] > 0:
        affine_weights.save_adapter(adapter_path, best["snap"])
        report["adapter"] = adapter_path
    log(f"done: {json.dumps({k: v for k, v in report.items() if k != 'history'})}")
    finish(report)


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    sys.exit(main())
