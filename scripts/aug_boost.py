"""Per-tensor learning-rate boost for weight matrices damaged by the validator's layer_reinit augmentation.

Off by default since G.O.D's mixed (v2) augmentation (Mon 14 Dec): every augmented text task is v2, which has no
layer_reinit, and its calibrated init loss (<= 2x the clean loss) passes the 4.5 gate only on tasks whose clean loss is
high, where the boost was never tested. SN56_AUG_BOOST=1.5 turns it back on. PreciseAdamW multiplies the group lr by
mult_for(name, param) for the boosted tensors during the phases in SN56_AUG_PHASES (default "train,member").
Which tensors are boosted depends on SN56_AUG_MASK:

  all   (default) every 2-D weight inside a numbered decoder block: attention and MLP matrices, no norms,
        embeddings or lm_head. Used only when decide() said "on" for this job, see below.
  file  the names listed in SN56_AUG_MASK_FILE (a JSON list such as "model.layers.3.mlp.up_proj.weight");
        replay experiments only, the list comes from comparing with the original model.

decide() runs once in text_trainer.py on the untouched base model, before tokenizing and training, and
passes its answer to the training processes in SN56_AUG_DECISION. It says "on" only when all of these hold:

  - the task is an InstructTextTask (the only type the boost was tested on);
  - the validator's baseline stats put the model's starting loss above SN56_AUG_GATE_INIT_LOSS (default 4.5),
    i.e. the model arrives badly damaged (clean 1-2B instruct models start below 4 on their task data);
  - restore_scaling.detect() finds no weight_scaling (the boost made a restored weight_scaling model worse);
  - no block matrix has more than SN56_AUG_MAX_ZERO_FRAC (default 0.10) exact zeros (magnitude_pruning).

The live container never sees the augmented model's name (the validator passes an anonymous cache dir), so
the gate reads BASELINE_STATS_PATH / BASELINE_STATS, which the validator sets whenever model prep ran."""
import glob
import json
import os
import re
import time

_STATE = {"loaded": False, "boost": 1.0, "mode": "off", "names": set(), "logged": False, "why": ""}
_PREFIX = re.compile(r"^(?:_orig_mod\.|module\.|base_model\.model\.)+")
_BLOCK = re.compile(r"(?:^|\.)(?:layers|h|blocks|block)\.\d+\.")
_SKIP = ("norm", "embed", "lm_head", "wte", "wpe")
DECISION_ENV = "SN56_AUG_DECISION"
LOG = "/tmp/trainer/aug_boost.log"


def _norm(name: str) -> str:
    return _PREFIX.sub("", name or "")


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _boost() -> float:
    return _float_env("SN56_AUG_BOOST", 1.0)


def _mode() -> str:
    mode = (os.environ.get("SN56_AUG_MASK", "") or "").strip().lower()
    if not mode:
        mode = "file" if os.environ.get("SN56_AUG_MASK_FILE") else "all"
    return mode


def is_block_matrix(name: str, ndim=None) -> bool:
    n = _norm(name)
    if ndim is not None and ndim != 2:
        return False
    return n.endswith(".weight") and bool(_BLOCK.search(n)) and not any(s in n for s in _SKIP)


def baseline_init_loss():
    raw = os.environ.get("BASELINE_STATS_PATH") or os.environ.get("BASELINE_STATS") or ""
    if not raw:
        return None
    try:
        if os.path.isfile(raw):
            with open(raw) as f:
                stats = json.load(f)
        else:
            stats = json.loads(raw)
        v = ((stats or {}).get("training") or {}).get("init_loss")
        return float(v) if v is not None else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def max_zero_fraction(model_dir: str):
    """Largest fraction of exact zeros over the block matrices in model_dir's safetensors files."""
    from safetensors import safe_open
    worst, worst_name = 0.0, ""
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if not is_block_matrix(key):
                    continue
                t = f.get_tensor(key)
                if t.ndim != 2 or t.numel() == 0:
                    continue
                z = float((t == 0).sum().item()) / t.numel()
                if z > worst:
                    worst, worst_name = z, _norm(key)
    return worst, worst_name


def decide(model_dir: str, task_type: str) -> str:
    """Decide once per job whether the "all" boost runs; the answer goes to child processes via the env."""
    t0 = time.time()
    rec = {"t": time.strftime("%F %T"), "decide": None, "task_type": task_type, "model_dir": model_dir}
    boost, mode = _boost(), _mode()
    if boost <= 1.0 or mode != "all":
        decision = f"off:boost={boost} mode={mode}"
    elif task_type != "InstructTextTask":
        decision = f"off:task_type {task_type}"
    else:
        gate = _float_env("SN56_AUG_GATE_INIT_LOSS", 4.5)
        il = baseline_init_loss()
        rec.update(init_loss=il, gate=gate)
        if il is None or il <= gate:
            decision = f"off:init_loss {il} not > {gate}"
        else:
            decision = ""
            try:
                import restore_scaling
                det = restore_scaling.detect(model_dir)
                rec.update(scaling_detected=bool(det.detected), scaling_reason=str(getattr(det, "reason", "")),
                           scaling_s=getattr(det, "s", None))
                if det.detected:
                    decision = f"off:weight_scaling s={getattr(det, 's', None)}"
            except Exception as exc:
                decision = f"off:scaling_check_error {type(exc).__name__}: {exc}"[:300]
            if not decision:
                try:
                    limit = _float_env("SN56_AUG_MAX_ZERO_FRAC", 0.10)
                    zf, zname = max_zero_fraction(model_dir)
                    rec.update(max_zero_frac=round(zf, 4), max_zero_name=zname)
                    if zf > limit:
                        decision = f"off:pruned {zname} zeros={zf:.3f}"
                except Exception as exc:
                    decision = f"off:zero_check_error {type(exc).__name__}: {exc}"[:300]
            if not decision:
                decision = f"on:init_loss {il:.3f} > {gate}, no scaling, no pruning"
    os.environ[DECISION_ENV] = decision
    rec.update(decide=decision, secs=round(time.time() - t0, 1))
    _write(rec)
    print(f"[sn56][aug_boost] {decision}", flush=True)
    return decision


def _load() -> None:
    if _STATE["loaded"]:
        return
    _STATE["loaded"] = True
    boost, mode = _boost(), _mode()
    if boost <= 1.0:
        _STATE.update(boost=1.0, mode="off", why="boost<=1")
        return
    if mode == "file":
        path = os.environ.get("SN56_AUG_MASK_FILE", "")
        names = {_norm(n) for n in json.load(open(path))} if path and os.path.isfile(path) else set()
        _STATE.update(boost=boost if names else 1.0, mode="file" if names else "off", names=names,
                      why=f"mask file {len(names)} names")
        return
    if mode == "all":
        decision = os.environ.get(DECISION_ENV, "")
        if decision.startswith("on"):
            _STATE.update(boost=boost, mode="all", why=decision)
        else:
            _STATE.update(boost=1.0, mode="off", why=decision or "no decision")
        return
    _STATE.update(boost=1.0, mode="off", why=f"unknown mode {mode}")


def active() -> bool:
    _load()
    return _STATE["boost"] > 1.0


def phases() -> tuple:
    """Optimizer phases that get the boost: SN56_AUG_PHASES, comma-separated (default "train,member")."""
    raw = os.environ.get("SN56_AUG_PHASES", "") or "train,member"
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def mult_for(name: str, param=None) -> float:
    _load()
    if _STATE["boost"] <= 1.0:
        return 1.0
    if _STATE["mode"] == "file":
        return _STATE["boost"] if _norm(name) in _STATE["names"] else 1.0
    return _STATE["boost"] if is_block_matrix(name, getattr(param, "ndim", None)) else 1.0


def _write(rec: dict) -> None:
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass


def log_once(n_boosted: int, n_total: int, phase: str) -> None:
    if _STATE["logged"]:
        return
    _STATE["logged"] = True
    _write({"t": time.strftime("%F %T"), "phase": phase, "boost": _STATE["boost"], "mode": _STATE["mode"],
            "mask": len(_STATE["names"]), "why": _STATE["why"], "boosted_params": n_boosted, "total_params": n_total})


def log_plan(phase: str, on: bool, mode: str, reason: str) -> None:
    _load()
    _write({"t": time.strftime("%F %T"), "plan_phase": phase, "precise_on": on, "mode": mode, "reason": reason,
            "aug_mode": _STATE["mode"], "aug_boost": _STATE["boost"], "aug_why": _STATE["why"]})
