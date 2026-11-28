"""Candidate M: branch members (v3).

The old extra members (t_seed / t_lr / t_div_*) are full trainings from the base model that differ from the main run
only by a seed, an LR or a batch size. They land almost on the main run, their soup gain (0.1-0.3%) is of the same
size as the dev-loss noise, and each costs a whole main run (none fit on big-data tasks).

A branch member instead:
  * starts from a snapshot of the main run (a0), so every branch shares the a0 basin and their weight average stays
    well behaved. The snapshot is chosen once a0 has ended, from the snapshots a0 kept on the way:
      - an EPOCH BOUNDARY within one epoch before a0's best step, when there is one: at a boundary every row has been
        seen the same number of times, so the branch's data stays exactly balanced (multi-epoch runs);
      - otherwise the grid point nearest BRANCH_AT * best_step (runs that end inside their first epoch). The main run
        often stops long before its planned horizon (after 1 of 2 epochs, at an eval point, or rolls back to an earlier
        best), so a0 keeps a few snapshots on a geometric grid and the one for the current best step;
  * re-trains the rest of the run, with a short warmup (fresh optimizer) and a0's decay length;
  * differs from the other branches in ONE known way, its data: branch k trains on every row EXCEPT shard k of K
    (one seeded permutation, shard k = perm[k::K]), for (K-1)/K of the remaining steps = one pass over its rows, so no
    row is repeated and each branch misses a different, known quarter of the data (leave-one-shard-out);
  * optionally (SN56_BRANCH_RMS, default on) branch #1 trains with the per-answer RMS loss, as in candidate G.

v2 trained on all rows + shard k twice from a mid-epoch snapshot: on Llama-3.2-1B / OpenSchnabeltier (snapshot at
1.33 epochs, a0 overfitting from 2 epochs) the uneven repeats gave dev 0.739 against the a0 soup's 0.676, rejected.

Merging, acceptance and shipping are the existing online soup of the member phase (per-answer dev loss, G2).
Each accepted/rejected branch also logs crown-style counts: dev answers that got > 0.01 nats better / worse.

Switches:
  SN56_BRANCH          (1)    on/off
  SN56_BRANCH_AT       (0.65) grid snapshot point as a fraction of a0's best step
  SN56_BRANCH_K        (4)    number of branches (= number of data shards)
  SN56_BRANCH_EPOCH    (1)    prefer an epoch-boundary snapshot
  SN56_BRANCH_RMS      (1)    branch #1 uses the RMS loss
  SN56_BRANCH_ONLY     (1)    launch branches before any old member kind
  SN56_BRANCH_FALLBACK (1)    after the K branches, let the old planner use any time left
  SN56_BRANCH_MIN_STEPS(12)   fewest steps a branch may have
  SN56_BRANCH_WARM_FRAC(0.05) warmup share of a branch (fresh Adam moments)
  SN56_BRANCH_MAX_SNAPS(6)    most a0 snapshots held in host RAM at once
"""
import math
import os
from typing import Optional

import torch
from transformers import TrainerCallback

T_BRANCH = "t_branch"
SEED_BASE = 20_000
PARTITION_SEED = 20_260_808
DEADZONE = 0.01
GRID_RATIO = 1.25

_FALSY = ("0", "false", "no", "off")

STATE: dict = {"state": None, "step": None, "lr": None, "spe": None, "kind": None, "reason": "not_taken"}
# a0 snapshots kept by SnapshotCallback: {step: {"state": dict | None (ranks > 0), "lr": float}}
SNAPS: dict = {}
TASK: dict = {"n_examples": None}
# a0 row order (v4): indices fetched from the train dataset, and len(ORDER) at the end of every optimizer step
ORDER: list = []
MARKS: dict = {}
REC: dict = {"on": False, "ok": False, "why": "not_installed"}


def _flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in _FALSY


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return float(default)


def active() -> bool:
    return _flag("SN56_BRANCH", "1")


def branch_at() -> float:
    v = _float("SN56_BRANCH_AT", 0.65)
    return v if 0.05 <= v <= 0.95 else 0.65


def n_branches() -> int:
    return max(1, int(_float("SN56_BRANCH_K", 4)))


def epoch_on() -> bool:
    return _flag("SN56_BRANCH_EPOCH", "1")


def rms_on() -> bool:
    return _flag("SN56_BRANCH_RMS", "1")


def only() -> bool:
    return _flag("SN56_BRANCH_ONLY", "1")


def fallback() -> bool:
    return _flag("SN56_BRANCH_FALLBACK", "1")


def min_steps() -> int:
    return max(1, int(_float("SN56_BRANCH_MIN_STEPS", 12)))


def warm_frac() -> float:
    v = _float("SN56_BRANCH_WARM_FRAC", 0.05)
    return v if 0.0 <= v < 0.5 else 0.05


def max_snaps() -> int:
    return max(1, int(_float("SN56_BRANCH_MAX_SNAPS", 6)))


def ready() -> bool:
    """Same answer on every rank (steps are agreed in the callback); the tensors live on rank 0 only."""
    return active() and STATE.get("step") is not None


def set_examples(n: Optional[int]) -> None:
    try:
        TASK["n_examples"] = int(n) if n is not None else None
    except (TypeError, ValueError):
        TASK["n_examples"] = None


C_MODE_KEYS = ("SN56_MACRO_DEV", "SN56_BRANCH", "SN56_BIG_BATCH", "SN56_MEMBER_RMS")


def c_mode(n_examples: Optional[int]) -> bool:
    """M6 on big-data tasks (>= big_data.min_rows() original examples, 40k): run exactly C's code paths. Switch off the
    four additions over C (G2 per-answer dev metric, branch members, G2B batch floor, G RMS seed members); C's own
    big-data mode (big_data.py / batch_policy.py, identical in both) stays as it is.
    Why: instruct-aira (LFM2.5-2.6B, 121.7k examples): C 0.42940, G2B 0.44715, M6 0.46448 (node 3 / node 4).
    Switch: SN56_BIGDATA_C (default on). Idempotent."""
    if TASK.get("c_mode"):
        return True
    if not _flag("SN56_BIGDATA_C", "1") or n_examples is None:
        return False
    import big_data
    if int(n_examples) < big_data.min_rows():
        return False
    for k in C_MODE_KEYS:
        os.environ[k] = "0"
    TASK["c_mode"] = True
    return True


def seed_for(k: int) -> int:
    return SEED_BASE + int(k)


def index_of(seed: int) -> int:
    return int(seed) - SEED_BASE


def _int_set(name: str, default: str) -> set:
    out = set()
    for x in (os.environ.get(name, default) or "").split(","):
        x = x.strip()
        if x.lstrip("-").isdigit():
            out.add(int(x))
    return out


def is_rms(seed: int) -> bool:
    """v6.3: branches #1 and #3 use the per-answer RMS loss (SN56_BRANCH_RMS_SET, default "1,3"). The RMS branch was
    accepted on every task and gave the largest branch gain (MiniCPM5-1B +0.0017, granite +0.0008)."""
    return rms_on() and n_branches() >= 2 and index_of(seed) in _int_set("SN56_BRANCH_RMS_SET", "1")


def batch_div(seed: int) -> int:
    """v6.3: branches #2 and #3 train at 1/SN56_BRANCH_DIV (2) of a0's batch (SN56_BRANCH_DIV_SET, default "2,3"),
    one pass over the same rows (twice the steps), LR x (1/2)^0.25 as t_div_batch. t_div_batch members gave the largest
    soup gains of all member kinds (Nanbeige +0.0049 / +0.0034 / +0.0031 ...). With the RMS set this is a 2x2 design:
    #0 mean/full, #1 RMS/full, #2 mean/half, #3 RMS/half."""
    if index_of(seed) not in _int_set("SN56_BRANCH_DIV_SET", ""):
        return 1
    return max(1, int(_float("SN56_BRANCH_DIV", 2)))


def strict_keep() -> bool:
    """v6.3: a member (branch or full) is kept only if it lowers the online dev soup; the member-tolerance rule that
    also kept members within ~1 SE of the best (about 10 kept with a negative dev gain in this sweep) is off."""
    return _flag("SN56_STRICT_KEEP", "0")


def early_perturb() -> bool:
    """v6.4: on 1-GPU runs launch one t_perturb member right after the first full member (the planner otherwise tries
    it only after 3 rejections in a row: 7 tries in the whole node-5 sweep). t_perturb starts halfway between the base
    and the a0 soup, adds weight noise and trains a full member length; on gemma-2-2b-it / GossipCop it gave +0.027,
    +0.011, +0.009 (test 0.94287 vs 0.97359 / 0.98124 without it). The keep rule drops it if it does not help.
    v6.4 also returns to the v6.2 branch design (RMS on #1 only, no half-batch branches) and keeps the member
    tolerance (v6.3's strict keep cut dev-neutral members that helped on test). Switch: SN56_EARLY_PERTURB (1).
    v6.5: only after an epoch-1 main run (6 of 7 kept there in the v6.4 test; the one epoch-2 run lost -0.0126 and a
    full member), with its own seed (SEED_PERTURB_BASE + 900); the dev-fitted logit temperature is on
    (SN56_LOGIT_CALIB=1, release_defaults) for the confident misses on one-token answers."""
    return _flag("SN56_EARLY_PERTURB", "1")


def keep_frac() -> float:
    """Share of the rows a branch trains on (all but one shard)."""
    k = n_branches()
    return (k - 1) / k if k >= 2 else 1.0


def branch_steps(best_step: int, snap_step: int) -> int:
    """One pass over the branch's rows: a0 covered (best - snap) steps of all rows; the branch has keep_frac of them
    (one shard out of K). Shards are a random partition, so the share of the a0 continuation is keep_frac too."""
    return int(round((int(best_step) - int(snap_step)) * keep_frac()))


def schedule(steps: int, a0_horizon: int, decay_frac: float = 0.20, min_decay: int = 20) -> tuple:
    """(warmup, decay) for a branch of `steps` steps: a short warmup for the fresh optimizer, and the decay length
    a0 itself used (decay_frac of its horizon), never more than what the branch has after its warmup."""
    steps = int(steps)
    warm = max(1, int(round(warm_frac() * steps)))
    want = max(int(min_decay), int(round(float(decay_frac) * max(1, int(a0_horizon)))))
    decay = max(1, min(want, steps - warm - 1))
    return warm, decay


def shard_of(n: int) -> list:
    """shard id of every row: one seeded permutation (PARTITION_SEED), shard k = perm[k::K]."""
    K = n_branches()
    gen = torch.Generator(device="cpu").manual_seed(PARTITION_SEED)
    perm = torch.randperm(max(0, int(n)), generator=gen).tolist()
    out = [0] * max(0, int(n))
    for j, i in enumerate(perm):
        out[i] = j % K
    return out


def continuation_rows(snap_step: int, best_step: int) -> Optional[list]:
    """The rows a0 trained on between the snapshot and its best step (a multiset, in a0's order), from the record."""
    if not REC.get("ok") or snap_step not in MARKS or best_step not in MARKS:
        return None
    a, b = int(MARKS[snap_step]), int(MARKS[best_step])
    if b <= a or best_step <= snap_step:
        return None
    last = max(MARKS)
    rate_all = float(MARKS[last]) / max(1, last)
    if (b - a) / float(best_step - snap_step) < 0.5 * rate_all:   # the record stopped (dataloader rebuilt): unusable
        return None
    return list(ORDER[a:b])


def train_indices(n: int, k: int) -> list:
    """Rows branch k trains on: every row except shard k = perm[k::K] of one seeded permutation (PARTITION_SEED)."""
    n = max(0, int(n))
    K = n_branches()
    if n <= 0 or K < 2:
        return list(range(n))
    gen = torch.Generator(device="cpu").manual_seed(PARTITION_SEED)
    perm = torch.randperm(n, generator=gen).tolist()
    out = set(perm[(int(k) % K)::K])
    return [i for i in range(n) if i not in out]


def apply_trainer(cand, trainer2) -> dict:
    k = index_of(int(getattr(cand, "seed", SEED_BASE)))
    rows = STATE.get("rows")
    ds0 = getattr(trainer2, "train_dataset", None)
    if rows and ds0 is not None:
        try:
            n0 = len(ds0)
        except TypeError:
            n0 = None
        if n0 and max(rows) < n0:
            sh = shard_of(n0)
            idx = [i for i in rows if sh[i] != k % n_branches()]
            info = {"k": k, "applied": bool(idx), "mode": "a0_continuation_minus_shard", "n_train": n0,
                    "n_rows": len(idx), "n_cont": len(rows), "n_distinct": len(set(idx)),
                    "rms": is_rms(int(getattr(cand, "seed", 0) or 0))}
            if idx:
                trainer2.train_dataset = torch.utils.data.Subset(ds0, idx)
            return info
    ds = getattr(trainer2, "train_dataset", None)
    info = {"k": k, "applied": False, "mode": "leave_shard_out", "n_train": None, "n_rows": None,
            "rms": is_rms(int(getattr(cand, "seed", 0) or 0))}
    if ds is None:
        info["reason"] = "no_train_dataset"
        return info
    try:
        n = len(ds)
    except TypeError:
        info["reason"] = "no_length"
        return info
    idx = train_indices(n, k)
    info.update(n_train=n, n_rows=len(idx))
    if not idx or len(idx) >= n:
        info["reason"] = "whole_set"
        return info
    trainer2.train_dataset = torch.utils.data.Subset(ds, idx)
    info["applied"] = True
    return info


@torch.no_grad()
def load_into(ckpt_avg, model) -> bool:
    """Rank 0: overwrite the trainable params of a freshly built model with the chosen a0 snapshot."""
    st = STATE.get("state")
    if st is None:
        return False
    import host_snapshot
    ckpt_avg._restore(model, st)
    host_snapshot.weights_changed("traj2.branch_init")
    return True


# ---- snapshot grid / choice ---------------------------------------------------------------------------------------

def snapshot_grid(horizon: int) -> list:
    """Grid steps: BRANCH_AT * horizon / 1.25^i, down to 10% of the horizon."""
    h = max(1, int(horizon))
    out, x = set(), branch_at() * h
    while x >= max(1.0, 0.10 * h):
        out.add(max(1, int(round(x))))
        x /= GRID_RATIO
    return sorted(out)


def is_boundary(step: int, spe: Optional[int]) -> bool:
    return bool(spe) and int(spe) > 0 and int(step) > 0 and int(step) % int(spe) == 0


def prune_keep(snap_step: int, step: int, spe: Optional[int] = None) -> bool:
    """Keep a snapshot while it can still be chosen for a run that ends at >= step: a grid point at or above one grid
    ratio below BRANCH_AT * step, or one of the two latest epoch boundaries."""
    if is_boundary(snap_step, spe) and snap_step >= step - 2 * int(spe):
        return True
    return snap_step >= branch_at() * step / GRID_RATIO * 0.999


def boundary_for(keys, best_step: int, spe: Optional[int]) -> Optional[int]:
    """The epoch boundary E in keys with best - spe <= E <= best - min_steps(), E > 0 (largest one)."""
    if not (epoch_on() and spe and best_step):
        return None
    ok = [s for s in keys if is_boundary(s, spe) and int(best_step) - int(spe) <= s
          and branch_steps(best_step, s) >= min_steps()]
    return max(ok) if ok else None


def best_match(keys, best_step: Optional[int], spe: Optional[int] = None) -> Optional[int]:
    """The snapshot step select(best_step) picks among keys (None if none leaves min_steps() to train)."""
    if not best_step:
        return None
    b = boundary_for(keys, best_step, spe)
    if b is not None:
        return b
    target = branch_at() * float(best_step)
    ok = [s for s in keys if branch_steps(best_step, s) >= min_steps()]
    if not ok:
        return None
    return min(ok, key=lambda s: abs(math.log(max(1, s) / max(1.0, target))))


def select(best_step: Optional[int]) -> Optional[int]:
    """Member phase (every rank, same answer): move the chosen snapshot to STATE and free the others."""
    STATE.update(state=None, step=None, kind=None, rows=None)
    spe = STATE.get("spe")
    pick = best_match(SNAPS, best_step, spe) if (SNAPS and best_step) else None
    if pick is None:
        STATE["reason"] = ("no_snapshot" if not SNAPS else
                           ("no_best_step" if not best_step else f"no_snapshot_before_{best_step}"))
        SNAPS.clear()
        return None
    e = SNAPS.pop(pick)
    SNAPS.clear()
    rows = continuation_rows(int(pick), int(best_step))
    dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    if dist:
        allr = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(allr, rows)
        rows = None if any(r is None for r in allr) else [i for r in allr for i in r]
    STATE.update(state=e.get("state"), step=int(pick), lr=e.get("lr"), rows=rows,
                 kind=("epoch_boundary" if is_boundary(pick, spe) else "grid"), reason="selected")
    ORDER.clear()
    MARKS.clear()
    return int(pick)


def tie_rel() -> float:
    v = _float("SN56_EPOCH_TIE_REL", 0.003)
    return v if 0.0 <= v < 0.1 else 0.003


def epoch_of(step: int, spe: Optional[int]) -> int:
    """1-based epoch of an optimizer step (the step that closes epoch k counts as epoch k)."""
    if not spe or int(spe) <= 0:
        return 1
    return max(1, (int(step) + int(spe) - 1) // int(spe))


def epoch_tiebreak(ckpt_avg, spe: Optional[int], log=print) -> Optional[dict]:
    """v6.2: when a0's best eval sits in a later epoch but beats the best checkpoint of the earlier epochs by no more
    than SN56_EPOCH_TIE_REL (0.3%) of its dev loss, roll back to the earlier one: the pool keeps only checkpoints up to
    that epoch, and best_step / best_loss / best_state follow (the greedy soup, the branches and the member length all
    build on them). Llama-3.2-1B-Instruct: step 944 (epoch 2) 0.7044 vs step 413 (epoch 1) 0.7053 (0.13%) -> v6.1 kept
    944, scored 0.68389 vs G2 0.67490 (G2 kept 413). Switch: SN56_EPOCH_TIE (default on). Same answer on every rank
    (only steps and losses are read)."""
    if not _flag("SN56_EPOCH_TIE", "1") or not spe:
        return None
    pool = [e for e in (getattr(ckpt_avg, "pool", None) or [])
            if e.get("loss") is not None and e.get("loss") == e.get("loss") and e.get("step") is not None
            and int(e.get("step")) > 0]
    if len(pool) < 2:
        return None
    best = min(pool, key=lambda e: float(e["loss"]))
    eb = epoch_of(int(best["step"]), spe)
    if eb <= 1:
        return None
    earlier = [e for e in pool if epoch_of(int(e["step"]), spe) < eb]
    if not earlier:
        return None
    alt = min(earlier, key=lambda e: float(e["loss"]))
    gain = float(alt["loss"]) - float(best["loss"])
    info = {"best_step": int(best["step"]), "best_loss": float(best["loss"]), "alt_step": int(alt["step"]),
            "alt_loss": float(alt["loss"]), "gain_rel": gain / max(1e-12, float(alt["loss"])), "rel": tie_rel()}
    if gain > tie_rel() * float(alt["loss"]):
        info["kept"] = "later"
        log(f"[sn56][epoca] melhor no passo {info['best_step']} (época {eb}) ganha "
            f"{info['gain_rel']:.2%} sobre o passo {info['alt_step']}: mantido")
        return info
    keep_epoch = epoch_of(int(alt["step"]), spe)
    dropped = [e for e in ckpt_avg.pool if e.get("step") is not None and int(e["step"]) > 0
               and epoch_of(int(e["step"]), spe) > keep_epoch]
    for e in dropped:
        ckpt_avg.pool.remove(e)
    ckpt_avg.best_step = int(alt["step"])
    ckpt_avg.best_loss = float(alt["loss"])
    if alt.get("state") is not None:
        ckpt_avg.best_state = alt["state"]
    info.update(kept="earlier", dropped=[int(e["step"]) for e in dropped])
    log(f"[sn56][epoca] empate: passo {info['best_step']} (época {eb}, {info['best_loss']:.5f}) só {info['gain_rel']:.2%} "
        f"melhor que o passo {info['alt_step']} (época {keep_epoch}, {info['alt_loss']:.5f}) <= {tie_rel():.1%}: "
        f"volta para o passo {info['alt_step']}, pool sem os passos {info['dropped']}")
    return info


def early_layers() -> bool:
    """v8: one t_layers member right after the early t_perturb (epoch-1 main runs only): start from the a0 soup, add
    t_perturb-style noise ONLY to the most important tensors (per-tensor dev importance, see fisher_merge) and train
    ONLY those; the other tensors stay frozen at the a0 soup. Switch: SN56_EARLY_LAYERS (1)."""
    return _flag("SN56_EARLY_LAYERS", "1")


def layers_frac() -> float:
    v = _float("SN56_LAYERS_FRAC", 0.4)
    return v if 0.05 <= v <= 1.0 else 0.4


def layers_min_steps() -> int:
    """v8.2: a t_layers member is issued only with >= this many steps (Llama-1B-Instruct 413 steps: accepted, +0.0016;
    Nanbeige 52 steps: rejected, -0.0150: noise on 40% of the weights needs a long run to recover)."""
    try:
        return max(1, int(float(os.environ.get("SN56_LAYERS_MIN_STEPS", "") or 200)))
    except (TypeError, ValueError):
        return 200


def layers_kappa() -> float:
    v = _float("SN56_LAYERS_KAPPA", 0.5)
    return v if v >= 0 else 0.5


def layer_select(imp: dict, numel: dict, frac: Optional[float] = None, ndim: Optional[dict] = None) -> set:
    """v8.1: matrices (ndim >= 2) in descending TOTAL importance (mean importance x elements) until they hold >= frac
    of the matrix elements. v8 ranked by the per-element mean, so tiny LayerNorm / bias vectors (high gradient per
    element) came first: 213/291 tensors on Nanbeige, mostly norms, and both t_layers were much worse than any member
    (Nanbeige -0.0110, Llama-1B-Instruct -0.0085). 1-D tensors are never selected (they stay trainable, without noise)."""
    frac = layers_frac() if frac is None else float(frac)
    ndim = ndim or {}
    mats = [n for n in imp if int(ndim.get(n, 2)) >= 2]
    total = sum(int(numel.get(n, 0)) for n in mats)
    if total <= 0:
        return set()
    out, got = set(), 0
    for n in sorted(mats, key=lambda k: -float(imp[k]) * float(numel.get(k, 0))):
        if got >= frac * total:
            break
        out.add(n)
        got += int(numel.get(n, 0))
    return out


def release() -> None:
    STATE["state"] = None


def paired_stats(before: Optional[list], after: Optional[list]) -> Optional[dict]:
    """Crown-style comparison of two per-answer dev loss lists (gap = before - after, > 0 is better)."""
    if not before or not after or len(before) != len(after):
        return None
    d = []
    for b, a in zip(before, after):
        if b is None or a is None:
            continue
        b, a = float(b), float(a)
        if math.isfinite(b) and math.isfinite(a):
            d.append(b - a)
    if not d:
        return None
    n = len(d)
    win = sum(1 for x in d if x > DEADZONE)
    lose = sum(1 for x in d if x < -DEADZONE)
    dec = win + lose
    return {"n": n, "mean_gap": sum(d) / n, "better": win, "worse": lose,
            "win_rate": (win / dec) if dec else None, "mean_abs": sum(abs(x) for x in d) / n}


_REC_CLASSES: dict = {}


def _recording_class(cls):
    if cls in _REC_CLASSES:
        return _REC_CLASSES[cls]

    def __getitem__(self, idx):
        if REC["on"] and not REC.get("inner"):
            if isinstance(idx, int):
                ORDER.append(idx)
            elif isinstance(idx, (list, tuple)):
                ORDER.extend(int(i) for i in idx)
        return cls.__getitem__(self, idx)

    attrs = {"__getitem__": __getitem__}
    if hasattr(cls, "__getitems__"):
        def __getitems__(self, idxs):
            if not REC["on"] or REC.get("inner"):
                return cls.__getitems__(self, idxs)
            ORDER.extend(int(i) for i in idxs)
            REC["inner"] = True          # HF datasets' __getitems__ calls __getitem__: count each row once
            try:
                return cls.__getitems__(self, idxs)
            finally:
                REC["inner"] = False
        attrs["__getitems__"] = __getitems__
    sub = type(f"Recording{cls.__name__}", (cls,), attrs)
    _REC_CLASSES[cls] = sub
    return sub


def install_recorder(dl, args) -> None:
    """Record the a0 row order: swap the class of the dataset the train dataloader fetches from for a subclass whose
    __getitem__/__getitems__ also append the indices to ORDER. Only with in-process loading (num_workers == 0), where
    every fetch happens in this process right when the batch is drawn (one batch of prefetch at most)."""
    ORDER.clear()
    MARKS.clear()
    REC.update(on=False, ok=False)
    if dl is None:
        REC["why"] = "no_dataloader"
        return
    if int(getattr(args, "dataloader_num_workers", 0) or 0) > 0:
        REC["why"] = "num_workers>0"
        return
    ds = getattr(dl, "dataset", None)
    if ds is None or not hasattr(type(ds), "__getitem__"):
        REC["why"] = "no_map_dataset"
        return
    try:
        ds.__class__ = _recording_class(type(ds))
    except TypeError as exc:
        REC["why"] = f"class_swap:{exc}"[:120]
        return
    REC.update(on=True, ok=True, why="recording")


def _steps_per_epoch(args, kwargs) -> Optional[int]:
    dl = kwargs.get("train_dataloader")
    try:
        n = len(dl) if dl is not None else None
    except TypeError:
        n = None
    if not n:
        return None
    acc = max(1, int(getattr(args, "gradient_accumulation_steps", 1) or 1))
    return max(1, int(math.ceil(int(n) / acc)))


class EpochSizeCallback(TrainerCallback):
    """Records a0's optimizer steps per epoch for the v6.2 epoch tie-break, also when branches (and so the snapshot
    callback) are off: 2-GPU runs and C mode."""

    def on_train_begin(self, args, state, control, **kwargs):
        spe = _steps_per_epoch(args, kwargs)
        if spe:
            STATE["spe"] = spe


class SnapshotCallback(TrainerCallback):
    """a0 callback. Rank 0 copies the trainable params to host RAM (if the RAM budget of the checkpoint pool allows it)
    at every grid step and every epoch boundary; every rank records the agreed step and LR. Snapshots that can no
    longer be chosen are dropped (the one for the current best step is always kept), at most max_snaps() at once.
    The member phase picks one with select(best_step)."""

    def __init__(self, ckpt_avg, log=print) -> None:
        self.ckpt_avg = ckpt_avg
        self.log = log

    def on_train_begin(self, args, state, control, **kwargs):
        spe = _steps_per_epoch(args, kwargs)
        if spe:
            STATE["spe"] = spe
        install_recorder(kwargs.get("train_dataloader"), args)

    def on_train_end(self, args, state, control, **kwargs):
        REC["on"] = False

    def on_step_end(self, args, state, control, model=None, lr_scheduler=None, **kwargs):
        if not active():
            return
        horizon = int(getattr(state, "max_steps", 0) or 0)
        step = int(getattr(state, "global_step", 0) or 0)
        if horizon <= 0 or step <= 0:
            return
        if REC.get("on"):
            MARKS[step] = len(ORDER)
        spe = STATE.get("spe")
        best = getattr(self.ckpt_avg, "best_step", None)
        guard = best_match(SNAPS, int(best), spe) if best else None
        guards = {guard}
        try:   # v6.4: keep the start point for the best earlier-epoch checkpoint too (Llama-1B-Instruct v6.3 rolled back
            #       from step 944 to 413 and found no snapshot left for 413, so no branch ran)
            pool = [e for e in (getattr(self.ckpt_avg, "pool", None) or [])
                    if e.get("step") and e.get("loss") is not None and int(e["step"]) > 0]
            if best and spe and pool:
                eb = epoch_of(int(best), spe)
                early = [e for e in pool if epoch_of(int(e["step"]), spe) < eb]
                if early:
                    alt = min(early, key=lambda e: float(e["loss"]))
                    guards.add(best_match(SNAPS, int(alt["step"]), spe))
        except Exception:
            pass
        guards.discard(None)
        for s in [s for s in SNAPS if not prune_keep(s, step, spe) and s not in guards]:
            SNAPS.pop(s, None)
        if step in SNAPS or not (step in snapshot_grid(horizon) or (epoch_on() and is_boundary(step, spe))):
            return
        lr = None
        try:
            if lr_scheduler is not None:
                lr = float(lr_scheduler.get_last_lr()[0])
        except Exception:
            lr = None
        dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        main = (not dist) or torch.distributed.get_rank() == 0
        while len(SNAPS) >= max_snaps():
            _drop = [k for k in sorted(SNAPS) if k not in guards] or sorted(SNAPS)
            SNAPS.pop(_drop[0], None)
        ok, why, st = False, "", None
        if main and model is not None:
            try:
                if self.ckpt_avg._can_admit_snapshot(model):
                    st = self.ckpt_avg._snapshot(model, step=None, consumer="branch")
                    ok = True
                else:
                    why = "host_ram"
            except Exception as exc:
                why = f"{type(exc).__name__}: {exc}"[:200]
                st = None
        if dist:
            dev = next(model.parameters()).device if model is not None else "cpu"
            t = torch.tensor([1.0 if ok else 0.0, float(lr or 0.0)], device=dev)
            torch.distributed.broadcast(t, src=0)
            ok, lr = bool(t[0].item() > 0.5), (float(t[1].item()) or None)
        if ok:
            SNAPS[step] = {"state": st, "lr": lr}
        self.log(f"[sn56][ramo] snapshot a0 no passo {step}/{horizon}"
                 f"{' (fronteira de época)' if is_boundary(step, spe) else ''} (lr={lr}): "
                 f"{'ok' if ok else 'FALHOU ' + why} -> guardados {sorted(SNAPS)}")
