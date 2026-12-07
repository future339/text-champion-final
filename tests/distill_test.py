"""Distillation test (candidate N, step 1): does training the weight soup toward the members' PROBABILITY ensemble
carry the ensemble's dev gain into one model?

From a probe directory (SN56_SAVE_MEMBERS run): the final weight soup is the student; the teacher is the probability
ensemble of the full members (t_div_lr / t_div_batch / t_perturb / t_seed / t_layers, no branches). Both students are
trained on the same dev examples, same order, same steps; only the loss differs:

    (a) distill : 0.8 * soft CE to the teacher (top-K tokens + one remainder bucket) + 0.2 * CE on the labels
    (b) control : CE on the labels only
    (c) soup    : no training

Losses are per example token-means averaged over the batch (the test metric weights answers equally). Also writes the
teacher ensemble's own per-example TEST loss (formatted exactly as score.py does) as the upper bound.
Hyperparameters are fixed in advance (no tuning on test).

usage: distill_test.py ENS_DIR BASE_DIR TASK_DIR OUT_DIR
"""
import glob
import json
import math
import os
import random
import re
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ens_probe import split_rows  # noqa: E402

LR, EPOCHS, BATCH, ALPHA, TOPK, SEED, WARM = 1e-5, 2, 8, 0.8, 64, 20261128, 0.1
# v2 overrides (dev-pass recipe: constant lr, 1 epoch, ~56 examples per optimizer step)
LR = float(os.environ.get("DT_LR", LR)); BATCH = int(os.environ.get("DT_BATCH", BATCH))
CONST = os.environ.get("DT_SCHED", "") == "const"
RUNS = [(r.split(":")[0], int(r.split(":")[1])) for r in os.environ.get("DT_RUNS", f"distill:{EPOCHS},ce:{EPOCHS}").split(",")]
FULL = re.compile(r"^(t_div_lr|t_div_batch|t_perturb|t_seed|t_layers)_")
dev = "cuda"
LIMIT = int(os.environ.get("DT_LIMIT", "0"))   # smoke test: first N dev examples / test rows, 1 epoch
if LIMIT:
    EPOCHS = 1
    RUNS = [(m, 1) for m, _ in RUNS]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_state(model, path):
    st = torch.load(path, map_location="cpu")
    names = dict(model.named_parameters())
    hit = 0
    with torch.no_grad():
        for k, v in st.items():
            if k in names:
                names[k].data.copy_(v.to(names[k].dtype))
                hit += 1
    return hit, len(names)


def test_rows(task, tok, mp):
    rows = json.load(open(f"{task}/test.json"))
    dt = json.load(open(f"{task}/dataset_type.json"))
    seq = math.ceil(mp / 2) if mp and mp < 8192 else 4096
    out = []
    for r in rows:   # same formatting as score.py
        ins, inp = r.get("instruct") or "", (r.get("input") or "") if dt.get("field_input") else ""
        prompt = ((dt.get("format") or "{instruction} {input}").format(instruction=ins, input=inp) if inp
                  else (dt.get("no_input_format") or "{instruction}").format(instruction=ins))
        p = tok(prompt, add_special_tokens=True)["input_ids"]
        c = tok(r["output"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        out.append(None if (len(p) + len(c) > seq or not c) else (p, c))
    return out


def main():
    ens, base, task, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base)
    ex = split_rows(torch.load(os.path.join(ens, "dev_rows.pt")))
    if LIMIT:
        ex = ex[:LIMIT]
    files = sorted(f for f in glob.glob(os.path.join(ens, "*.pt")) if not f.endswith("dev_rows.pt"))
    nm = {f: re.sub(r"^\d+_", "", os.path.basename(f)[:-3]) for f in files}
    teach = [f for f in files if FULL.match(nm[f])]
    soup_f = [f for f in files if nm[f] == "final_soup"][0]
    log(f"dev examples {len(ex)}; teacher = {len(teach)} members: {[nm[f] for f in teach]}")

    # 1) teacher: soft targets on dev (top-K + remainder) and the ensemble's own test losses
    T = []
    for f in teach:
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).to(dev).eval()
        load_state(m, f)
        T.append(m)
    mp = getattr(T[0].config, "max_position_embeddings", None)
    targets = []
    with torch.no_grad():
        for e in ex:
            ids = torch.tensor([e["input_ids"]], device=dev)
            lab = torch.tensor(e["labels"][1:], device=dev)
            mask = lab != -100
            pr = None
            for m in T:
                p = torch.softmax(m(input_ids=ids).logits[0, :-1][mask].float(), -1)
                pr = p if pr is None else pr + p
            pr /= len(T)
            v, i = pr.topk(TOPK, -1)
            targets.append((v.half().cpu(), i.int().cpu()))
        log("teacher targets done")
        ens_test = []
        for pc in test_rows(task, tok, mp)[:LIMIT or None]:
            if pc is None:
                ens_test.append(None)
                continue
            p, c = pc
            x = torch.tensor([p + c], device=dev)
            y = x[0, 1:]
            lp = None
            for m in T:
                l_ = torch.log_softmax(m(input_ids=x).logits[0, :-1].float(), -1).gather(1, y.unsqueeze(1)).squeeze(1)
                lp = l_.unsqueeze(0) if lp is None else torch.cat([lp, l_.unsqueeze(0)])
            le = torch.logsumexp(lp, 0) - math.log(len(T))
            ens_test.append(float(-le[len(p) - 1:].mean()))
        ok = [v for v in ens_test if v is not None]
        json.dump({"test_loss": sum(ok) / len(ok), "n": len(ok), "per_example": ens_test},
                  open(os.path.join(out, "teacher_ensemble_score.json"), "w"))
        log(f"teacher ensemble TEST loss {sum(ok) / len(ok):.5f}")
    del T
    torch.cuda.empty_cache()

    # 2) students
    def save(model, name):
        d = os.path.join(out, name)
        model.to(torch.bfloat16).save_pretrained(d, safe_serialization=True)
        for fn in os.listdir(base):
            if fn.startswith(("tokenizer", "special_tokens", "chat_template", "generation_config")):
                shutil.copy(os.path.join(base, fn), d)
        log(f"saved {d}")

    soup = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    log("soup state", load_state(soup, soup_f))
    save(soup, "soup")
    del soup

    for mode, n_ep in RUNS:
        order = []
        rng = random.Random(SEED)
        for _ in range(n_ep):
            o = list(range(len(ex)))
            rng.shuffle(o)
            order += o
        n_steps = math.ceil(len(order) / BATCH)
        name = f"{mode}_e{n_ep}"
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(dev)
        load_state(m, soup_f)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
        warm = max(1, int(WARM * n_steps))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, (lambda s: 1.0) if CONST else
                                                (lambda s: min((s + 1) / warm, max(0.0, (n_steps - s) / max(1, n_steps - warm)))))
        t0 = time.time()
        for s in range(n_steps):
            idx = order[s * BATCH:(s + 1) * BATCH]
            tot = 0.0
            for j in idx:
                e = ex[j]
                ids = torch.tensor([e["input_ids"]], device=dev)
                lab = torch.tensor(e["labels"][1:], device=dev)
                mask = lab != -100
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(input_ids=ids).logits[0, :-1][mask].float()
                lq = torch.log_softmax(lg, -1)
                hard = -lq.gather(1, lab[mask].unsqueeze(1)).squeeze(1).mean()
                if mode == "distill":
                    v, i = targets[j]
                    v, i = v.to(dev).float(), i.to(dev).long()
                    lqk = lq.gather(1, i)
                    rem_p = (1.0 - v.sum(-1)).clamp_min(0.0)
                    rem_q = torch.log1p(-lqk.exp().sum(-1).clamp(max=1 - 1e-6))
                    soft = (-(v * lqk).sum(-1) - rem_p * rem_q).mean()
                    loss = ALPHA * soft + (1 - ALPHA) * hard
                else:
                    loss = hard
                (loss / len(idx)).backward()
                tot += float(loss)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            if s % 20 == 0 or s == n_steps - 1:
                log(f"{name} step {s + 1}/{n_steps} loss {tot / len(idx):.4f} lr {sch.get_last_lr()[0]:.2e}")
        log(f"{name} trained in {time.time() - t0:.0f}s ({n_steps} steps, batch {BATCH}, lr {LR:.2e}, const={CONST})")
        m.eval()
        save(m, name)
        del m, opt
        torch.cuda.empty_cache()
    log("DONE")


if __name__ == "__main__":
    main()
