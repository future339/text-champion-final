"""DPO update scale: fit, on the dev pairs, how far the shipped model moves from the base model.

The validator scores a DPO submission with TRL's DPO loss on held-out pairs, against the base model as the reference
(beta 0.1, completion log-probs summed over the whole answer, no truncation). Per pair the loss is
softplus(-beta * margin), where margin is the policy's chosen-minus-rejected log-ratio over the base model's. A pair the
model ranks wrongly costs about beta * |margin|, so an over-confident model pays on every pair it gets wrong, and an
under-confident one leaves loss on the pairs it gets right. Early stopping picks one point on the training path; this
stage rescales the whole update afterwards instead,

    weights = base + alpha * (trained - base),

much as temperature scaling calibrates a classifier. alpha = 1 (the trained model) is always a candidate, and another
alpha is kept only when it beats alpha = 1 on the dev pairs by more than the dev noise. The dev pairs are scored the way
the validator scores test pairs (EOS appended, prompt tokenized together with the completion, log-probs summed, full
length), so the choice is made on the quantity that is scored.

LoRA: the update is scaling * B @ A, so alpha multiplies every lora_B. Full fine-tune: every trainable parameter is
interpolated against the reference model, which holds the base weights. Sharded runs (ZeRO-3/FSDP) are skipped.
It runs where the dev pass runs, just before it: on the a0 model when no members were trained (train_dpo) and on the
cross soup otherwise (second_trajectory). Switch: SN56_DPO_SCALE (default on).
"""
from __future__ import annotations

import datetime
import math
import time
from typing import Callable, Optional

import torch

import release_defaults

ENV = "SN56_DPO_SCALE"
_FALSY = ("0", "false", "no", "off")

BETA = 0.1                      # validator.evaluation.constants.BETA_DPO
FIRST = (0.8, 1.25)             # first probes on both sides of the trained model
DOWN = (0.6, 0.45, 0.3)         # followed while they keep improving
UP = (1.5, 1.75, 2.0)
REL_FLOOR = 2e-3                # a new alpha must beat alpha = 1 by this fraction of the dev loss ...
Z = 1.0                         # ... and by Z paired standard errors of the per-pair change
DECIDED_NATS = 0.01             # validator BOSS_ROUND_TIE_DEADZONE_NATS, for the logged pair win rate
LOGSUMEXP_CHUNK = 1024
SAFETY_SECS = 60.0
MAX_EVALS = 1 + len(FIRST) + 3 + 2      # alpha = 1, first probes, one direction, two midpoints
PASS_COST = 0.5                 # one scoring pass over a pair ~ this fraction of a training micro-step per pair

_DEV: Optional[list] = None     # [(prompt, chosen, rejected)] raw strings, as the validator reads them
_REF: dict = {}                 # (rank, world) -> {index: (ref_chosen_logp, ref_rejected_logp)}
LAST: dict = {}


def enabled() -> bool:
    return release_defaults.raw(ENV).strip().lower() not in _FALSY


def register_dev(dev_ds, log: Callable[[str], None] = print) -> None:
    """Keep the dev pairs (raw strings). Only train_dpo calls it, so it also marks the run as a DPO run."""
    global _DEV
    _REF.clear()
    try:
        _DEV = [(str(r["prompt"]), str(r["chosen"]), str(r["rejected"])) for r in dev_ds]
    except Exception as exc:
        _DEV = None
        log(f"[sn56][dpo-scale] dev pairs unavailable ({exc}), stage off")


def registered() -> bool:
    return bool(_DEV) and enabled()


def estimate_secs(n_dev: int, world: int, micro_cost: Optional[float]) -> float:
    """Planned cost: one reference pass plus up to MAX_EVALS policy passes over this rank's dev share."""
    if not micro_cost or micro_cost <= 0 or not math.isfinite(float(micro_cost)):
        return 180.0
    per_pass = (float(n_dev) / max(1, int(world))) * float(micro_cost) * PASS_COST
    return (1 + MAX_EVALS) * per_pass + 30.0


def price_tail(tail, t_eval: Optional[float], t_write: Optional[float]):
    """Add the stage to an end-of-run reserve (planner_clock.TailReserve) on DPO runs. A TRL dev evaluation scores the
    policy and the reference in batches; a stage pass scores the policy alone, one sequence at a time."""
    if not registered() or not t_eval or t_eval <= 0 or not math.isfinite(float(t_eval)):
        return tail
    extra = (1 + MAX_EVALS) * 0.75 * float(t_eval) + max(0.0, float(t_write or 0.0))
    return tail.model_copy(update={"reserve": float(tail.reserve) + extra})


# ---------------------------------------------------------------- scoring (mirrors the validator's per-pair DPO loss)

def pair_ids(tokenizer, prompt: str, chosen: str, rejected: str) -> tuple:
    """validator.evaluation.evaluators.dpo._tokenize_dpo_pair."""
    eos = tokenizer.eos_token
    if eos is not None:
        if not chosen.endswith(eos):
            chosen = chosen + eos
        if not rejected.endswith(eos):
            rejected = rejected + eos
    p = tokenizer(text=prompt)["input_ids"]
    pc = tokenizer(text=prompt + chosen)["input_ids"]
    pr = tokenizer(text=prompt + rejected)["input_ids"]
    n = len(p)
    return list(p), list(pc[n:]), list(pr[n:])


@torch.no_grad()
def completion_logp(model, prompt_ids: list, completion_ids: list, max_length: int, device) -> Optional[float]:
    """validator.evaluation.evaluators.dpo._completion_logprob: summed log P over the completion, the prompt cut from
    the left so the completion stays whole; None when nothing of the completion is left to score."""
    keep_prompt = max(0, max_length - len(completion_ids))
    p = prompt_ids[len(prompt_ids) - keep_prompt:] if keep_prompt else []
    ids = (p + completion_ids)[:max_length]
    n_p = len(p)
    if len(ids) <= n_p:
        return None
    x = torch.tensor([ids], device=device)
    logits = model(input_ids=x, use_cache=False).logits[0, :-1]
    tgt = x[0, 1:]
    s = max(n_p - 1, 0)
    logits, tgt = logits[s:], tgt[s:]
    total = 0.0
    for i in range(0, logits.shape[0], LOGSUMEXP_CHUNK):
        c = logits[i:i + LOGSUMEXP_CHUNK].float()
        t = tgt[i:i + LOGSUMEXP_CHUNK]
        total += (c.gather(-1, t.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(c, dim=-1)).sum().item()
    return total


def pair_loss(pc: Optional[float], pr: Optional[float], rc: Optional[float], rr: Optional[float],
              beta: float = BETA) -> float:
    if None in (pc, pr, rc, rr):
        return float("nan")
    x = beta * ((pc - rc) - (pr - rr))
    return max(-x, 0.0) + math.log1p(math.exp(-abs(x)))          # -log(sigmoid(x)), stable


# ---------------------------------------------------------------- distributed helpers (every rank calls each one)

def _dist() -> tuple:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def _from_rank0(value):
    if _dist()[1] > 1:
        box = [value]
        torch.distributed.broadcast_object_list(box, src=0)
        return box[0]
    return value


def _gather(obj) -> list:
    if _dist()[1] > 1:
        parts = [None] * _dist()[1]
        torch.distributed.all_gather_object(parts, obj)
        return parts
    return [obj]


def _all_ok(ok: bool, what: str) -> None:
    """Raise on every rank when the step failed on any rank, so no rank is left waiting in a collective."""
    errs = [e for e in _gather(None if ok else what) if e]
    if errs:
        raise RuntimeError(f"{what} failed on {len(errs)} rank(s)")


def _barrier() -> None:
    if _dist()[1] > 1:
        torch.distributed.barrier()


# ---------------------------------------------------------------- the update and its scale

def _unwrap(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def _is_peft(model) -> bool:
    return hasattr(model, "peft_config") and hasattr(model, "disable_adapter")


class Scaler:
    """Sets weights = base + alpha * (trained - base) in place; alpha = 1 restores the trained weights exactly."""

    def __init__(self, model, ref_model=None):
        m = _unwrap(model)
        self.peft = _is_peft(m)
        if self.peft:
            odd = [n for n, _ in m.named_parameters() if "modules_to_save" in n or "lora_magnitude_vector" in n]
            if odd:
                raise ValueError(f"adapter has parts alpha cannot scale ({odd[0]})")
            self.params = [(n, p) for n, p in m.named_parameters() if "lora_B" in n or "lora_embedding_B" in n]
            if not self.params:
                raise ValueError("no lora_B parameters")
            self.base = None
            self.orig = [p.detach().clone() for _, p in self.params]
        else:
            if ref_model is None:
                raise ValueError("no reference model holding the base weights")
            ref = dict(_unwrap(ref_model).named_parameters())
            self.params = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
            bad = [n for n, p in self.params if n not in ref or tuple(ref[n].shape) != tuple(p.shape)]
            if not self.params or bad:
                raise ValueError(f"reference does not match the policy ({bad[:2] or 'no trainable parameters'})")
            self.base = [ref[n] for n, _ in self.params]
            self.orig = [p.detach().to("cpu", copy=True) for _, p in self.params]
        self.alpha = 1.0

    @torch.no_grad()
    def apply(self, alpha: float) -> None:
        alpha = float(alpha)
        for i, (_, p) in enumerate(self.params):
            o = self.orig[i].to(p.device)
            if alpha == 1.0:
                p.copy_(o)
            elif self.peft:
                p.copy_((o.float() * alpha).to(p.dtype))
            else:
                b = self.base[i].detach().to(p.device).float()
                p.copy_((b + alpha * (o.float() - b)).to(p.dtype))
        self.alpha = alpha


# ---------------------------------------------------------------- choosing alpha

def decide(res: dict) -> tuple:
    """(alpha, kept, reason, gain, se, threshold) from {alpha: (mean, {index: loss})}."""
    m1, rows1 = res[1.0]
    a, (mb, rowsb) = min(res.items(), key=lambda kv: (kv[1][0], abs(kv[0] - 1.0)))
    if a == 1.0 or not math.isfinite(mb):
        return 1.0, False, "trained_is_best", 0.0, None, None
    d = [rows1[i] - rowsb[i] for i in rows1 if i in rowsb and math.isfinite(rows1[i]) and math.isfinite(rowsb[i])]
    gain = m1 - mb
    if len(d) < 2:
        return 1.0, False, "too_few_pairs", gain, None, None
    mu = sum(d) / len(d)
    se = math.sqrt(sum((x - mu) ** 2 for x in d) / (len(d) - 1) / len(d))
    thr = max(REL_FLOOR * abs(m1), Z * se)
    if gain > thr:
        return float(a), True, "improves", gain, se, thr
    return 1.0, False, "within_noise", gain, se, thr


def search(evaluate: Callable[[float], tuple], ok: Callable[[], bool]) -> dict:
    """alpha = 1 and both first probes, then onward in the improving direction while it keeps improving, then the
    geometric midpoints between the best alpha and its neighbours. Stops wherever ok() says the budget is spent."""
    res = {1.0: evaluate(1.0)}

    def best():
        return min(res, key=lambda a: (res[a][0], abs(a - 1.0)))

    for a in FIRST:
        if ok():
            res[a] = evaluate(a)
    b = best()
    for a in (DOWN if b < 1.0 else UP if b > 1.0 else ()):
        if not ok():
            break
        res[a] = evaluate(a)
        if not res[a][0] < res[b][0]:
            break
        b = a
    b = best()
    grid = sorted(res)
    i = grid.index(b)
    for nb in (grid[i - 1] if i > 0 else None, grid[i + 1] if i + 1 < len(grid) else None):
        if nb is None or not ok():
            continue
        mid = round(math.sqrt(b * nb), 4)
        if mid not in res:
            res[mid] = evaluate(mid)
    return res


def pair_win_rate(rows1: dict, rows_b: dict) -> Optional[float]:
    """Share of the decided pairs (|change| > DECIDED_NATS) where rows_b beats rows1, as the paired test counts."""
    dec = [rows1[i] - rows_b[i] for i in rows1
           if i in rows_b and math.isfinite(rows1[i]) and math.isfinite(rows_b[i])
           and abs(rows1[i] - rows_b[i]) > DECIDED_NATS]
    return (sum(1 for x in dec if x > 0) / len(dec)) if dec else None


# ---------------------------------------------------------------- the stage

def fit_and_ship(model, *, trainer=None, ref_model=None, tokenizer=None, submission_dir: Optional[str] = None,
                 end_time: Optional[str] = None, hold_secs: float = 0.0, t_save: float = 0.0,
                 may_write: Optional[Callable[[], bool]] = None, log: Callable[[str], None] = print,
                 site: str = "a0") -> Optional[dict]:
    """Fit alpha on the dev pairs, leave the model at the chosen alpha and write it to the submission.

    Every rank must call it (collectives inside, decisions taken on rank 0). Returns the stage record, or None when the
    stage is off. On any failure the trained weights are restored and nothing is written."""
    global LAST
    if not registered():
        return None
    rank, world = _dist()
    t0 = time.time()
    rec = {"site": site, "ran": False, "alpha": 1.0, "kept": False, "reason": ""}
    LAST = rec
    if trainer is not None:
        try:
            import dev_pass
            if _from_rank0(bool(dev_pass._sharded(trainer))):
                rec["reason"] = "sharded"
                log(f"[sn56][dpo-scale] {site}: parâmetros fragmentados, pulando")
                return rec
        except Exception:
            pass
    tok = tokenizer if tokenizer is not None else getattr(trainer, "processing_class", None)
    if not _from_rank0(tok is not None):
        rec["reason"] = "no_tokenizer"
        return rec
    if may_write is not None and not _from_rank0(bool(may_write())):
        rec["reason"] = "submission_not_ours"
        log(f"[sn56][dpo-scale] {site}: a submissão é de outra tentativa, pulando")
        return rec

    deadline = None
    if end_time:
        end = datetime.datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
        deadline = end.timestamp() - float(hold_secs or 0.0) - float(t_save or 0.0) - SAFETY_SECS

    m = _unwrap(model)
    was_training = m.training
    scaler = None
    try:
        err = None
        try:
            scaler = Scaler(model, ref_model=ref_model)
        except Exception as exc:
            err = f"no_scaler: {exc}"[:200]
        errs = [e for e in _gather(err) if e]
        if errs:
            rec["reason"] = errs[0]
            log(f"[sn56][dpo-scale] {site}: {errs[0]}")
            return rec

        device = next(m.parameters()).device
        max_length = int(getattr(m.config, "max_position_embeddings", 8192) or 8192)
        mine = [i for i in range(len(_DEV)) if i % world == rank]
        cost = {"pass": None}
        m.eval()

        ok_local = True
        try:
            ids = {i: pair_ids(tok, *_DEV[i]) for i in mine}
            key = (rank, world)
            if key not in _REF:
                t = time.time()
                ref = {}
                if scaler.peft:
                    with m.disable_adapter():
                        for i in mine:
                            p, c, r = ids[i]
                            ref[i] = (completion_logp(m, p, c, max_length, device),
                                      completion_logp(m, p, r, max_length, device))
                else:
                    rm = _unwrap(ref_model)
                    rm_was_training = rm.training
                    rm.eval()
                    try:
                        for i in mine:
                            p, c, r = ids[i]
                            ref[i] = (completion_logp(rm, p, c, max_length, device),
                                      completion_logp(rm, p, r, max_length, device))
                    finally:
                        rm.train(rm_was_training)
                _REF[key] = ref
                cost["pass"] = time.time() - t
        except Exception as exc:
            ok_local = False
            log(f"[sn56][dpo-scale] {site}: passe de referência falhou ({exc})")
        _all_ok(ok_local, "reference pass")
        cost["pass"] = _from_rank0(cost["pass"])
        ref = _REF[(rank, world)]

        def evaluate(alpha: float) -> tuple:
            t = time.time()
            local, err = {}, None
            try:
                scaler.apply(alpha)
                for i in mine:
                    p, c, r = ids[i]
                    local[i] = pair_loss(completion_logp(m, p, c, max_length, device),
                                         completion_logp(m, p, r, max_length, device), *ref[i])
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"[:200]
            parts = _gather((err, local))
            errs = [e for e, _ in parts if e]
            if errs:
                raise RuntimeError(f"alpha={alpha} scoring failed: {errs[0]}")
            rows = {}
            for _, part in parts:
                rows.update(part)
            fin = [v for v in rows.values() if math.isfinite(v)]
            mean = sum(fin) / len(fin) if fin else float("nan")
            cost["pass"] = _from_rank0(time.time() - t)
            acc = sum(1 for v in fin if v < math.log(2.0)) / max(1, len(fin))
            log(f"[sn56][dpo-scale] {site}: alpha={alpha:.3f} dev={mean:.5f} acerto={acc:.3f} "
                f"({len(fin)} pares, {cost['pass']:.1f}s)")
            return mean, rows

        def ok() -> bool:
            if deadline is None:
                return True
            return bool(_from_rank0(time.time() + 1.3 * float(cost["pass"] or 0.0) < deadline))

        if not ok():
            rec["reason"] = "no_budget"
            log(f"[sn56][dpo-scale] {site}: sem orçamento, pulando")
            return rec
        res = search(evaluate, ok)
        alpha, kept, reason, gain, se, thr = _from_rank0(decide(res))
        rec.update(ran=True, alpha=alpha, kept=kept, reason=reason, gain=gain, se=se, threshold=thr,
                   dev={f"{a:.4f}": res[a][0] for a in sorted(res)}, n_dev=len(_DEV))
        if kept:
            rec["dev_pair_win_rate"] = pair_win_rate(res[1.0][1], res[alpha][1])
        scaler.apply(alpha)
        thr_txt = "" if thr is None else f", limiar {thr:.5f}"
        wr = rec.get("dev_pair_win_rate")
        wr_txt = "" if wr is None else f", vence {wr:.1%} dos pares decididos"
        log(f"[sn56][dpo-scale] {site}: escolhido alpha={alpha:.3f} ({reason}; ganho {gain:+.5f}{thr_txt}{wr_txt})")
        if kept and submission_dir:
            saved = False
            if rank == 0:
                import dev_pass
                try:
                    import save_guard as sg
                    sg.ship_marker_update(activity="dpo_scale_write")
                except Exception:
                    pass
                try:
                    saved = bool(dev_pass._save_weights_only(m, submission_dir, log))
                except Exception as exc:
                    log(f"[sn56][dpo-scale] {site}: falha ao salvar ({exc})")
            saved = bool(_from_rank0(saved))
            rec["saved"] = saved
            if not saved:
                scaler.apply(1.0)
                rec.update(alpha=1.0, kept=False, reason="save_failed")
                log(f"[sn56][dpo-scale] {site}: falha ao salvar, modelo treinado mantido")
        return rec
    except Exception as exc:
        if scaler is not None:
            try:
                scaler.apply(1.0)
            except Exception:
                pass
        rec.update(alpha=1.0, kept=False, reason=f"failed: {type(exc).__name__}: {exc}"[:300])
        log(f"[sn56][dpo-scale] {site}: falhou ({exc}), modelo treinado mantido")
        return rec
    finally:
        m.train(was_training)
        rec["secs"] = round(time.time() - t0, 1)
        _barrier()
