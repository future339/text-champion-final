"""Affine GRPO task, end to end: prep -> LoRA training -> merge into the original layout -> generation guard -> ship.

Called by text_trainer.py for a GrpoTask whose dataset type names a rollout or SFT column (affine_data.is_affine_task).
Every step fails soft: whatever goes wrong, the submission directory ends up holding a valid model, at worst the
original weights (affine_weights.fallback), never a text-only re-save that the evaluator would not count as a fine-tune.

Switches (environment):
  SN56_AFFINE_TRAIN        "0" (default) skips prep/training/guard and ships the original weights; "1" trains.
                           Training on off-policy traces lowered held-out accuracy 0.617 -> 0.445 (GPU run 1, 12/12).
  SN56_AFFINE_GUARD        "1" (default) runs the vLLM guard when time allows, "0" skips it
  SN56_AFFINE_LR, SN56_AFFINE_LORA_R, SN56_AFFINE_LORA_ALPHA, SN56_AFFINE_GLOBAL_BATCH, SN56_AFFINE_EPOCHS,
  SN56_AFFINE_MAX_LENGTH, SN56_AFFINE_RESERVE_SECONDS     training hyperparameters (defaults in HYPER)
  SN56_AFFINE_DISABLE      "1" routes the task to the generic GRPO trainer instead (affine_data.is_affine_task)
"""
import json
import os
import shutil
import statistics
import subprocess
import time
from datetime import datetime
from datetime import timezone

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
FLA_DIR = "/workspace/fla_pkgs"
GRPO_PY = "/workspace/grpo_py/bin/python"
TASK_LABEL = "AffineGrpoTask"  # run_training applies no GRPO-specific retry edits to this label

HYPER = {
    "learning_rate": ("SN56_AFFINE_LR", 5e-5),
    "lora_r": ("SN56_AFFINE_LORA_R", 64),
    "lora_alpha": ("SN56_AFFINE_LORA_ALPHA", 128),
    "global_batch": ("SN56_AFFINE_GLOBAL_BATCH", 32),
    "max_epochs": ("SN56_AFFINE_EPOCHS", 2.0),
    "warmup_steps": ("SN56_AFFINE_WARMUP", 15),
    "min_lr_ratio": ("SN56_AFFINE_MIN_LR_RATIO", 0.1),
    "eval_fracs": ("SN56_AFFINE_EVAL_FRACS", "0.4,0.7"),
    "max_length": ("SN56_AFFINE_MAX_LENGTH", 8448),
    "min_train_seconds": ("SN56_AFFINE_MIN_TRAIN_SECONDS", 900),
    "min_examples": ("SN56_AFFINE_MIN_EXAMPLES", 64),
    "seed": ("SN56_AFFINE_SEED", 1234),
}
GUARD_RESERVE_SECONDS = 25 * 60   # merge + two vLLM runs + slack, kept back from training when the guard is on
PLAIN_RESERVE_SECONDS = 12 * 60   # merge + slack when it is off
GUARD_MIN_SECONDS = 12 * 60       # the guard is skipped when less than this is left after the merge (4 samples x 64 prompts at 16k: ~10 min on 2xH100)
SHIP_MARGIN_SECONDS = 4 * 60      # always left for the final copy


def log(msg: str) -> None:
    print(f"[sn56][affine] {msg}", flush=True)


def _env(name, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return type(default)(raw)
    except ValueError:
        return default


def train_wanted() -> bool:
    return os.environ.get("SN56_AFFINE_TRAIN", "0").strip().lower() in ("1", "true", "yes", "on")


def guard_wanted() -> bool:
    return os.environ.get("SN56_AFFINE_GUARD", "1").strip().lower() not in ("0", "false", "no", "off")


def hyperparameters() -> dict:
    hp = {k: _env(env, default) for k, (env, default) in HYPER.items()}
    reserve = GUARD_RESERVE_SECONDS if (guard_wanted() and os.path.exists(GRPO_PY)) else PLAIN_RESERVE_SECONDS
    hp["reserve_seconds"] = _env("SN56_AFFINE_RESERVE_SECONDS", reserve)
    return hp


def end_timestamp(end_time: str) -> float:
    return datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def build_request(train_info: dict, ds_folder: str, output_dir: str) -> dict:
    task_id = train_info["task_id"]
    dataset_type = train_info["dataset_type"]
    hp = hyperparameters()
    req = {
        "task_id": task_id,
        "model_name": train_info["model_name"],
        "model_path": train_info["model_path"],
        "dataset": train_info["dataset"],
        "dataset_type": dataset_type,
        "system_prompt": dataset_type.get("system_prompt"),
        "end_time": train_info["end_time"],
        "hours_to_complete": train_info["hours_to_complete"],
        "max_length": int(hp["max_length"]),
        "affine_train_path": os.path.join(ds_folder, f"affine_train_{task_id}.json"),
        "affine_dev_path": os.path.join(ds_folder, f"affine_dev_{task_id}.json"),
        "affine_guard_path": os.path.join(ds_folder, f"affine_guard_{task_id}.json"),
        "output_dir": output_dir,
        "affine": hp,
    }
    return {"train_request": req}


def train_command(request_path: str, output_dir: str, gpus: int, lr: float) -> str:
    fla = f"PYTHONPATH={FLA_DIR}:${{PYTHONPATH:-}} " if os.path.isdir(FLA_DIR) else ""
    port = 29500 + (os.getpid() % 1000)
    return (f"{fla}torchrun --nproc_per_node={max(1, gpus)} --master_port={port} train_affine.py "
            f"--request_path {request_path} --output_dir {output_dir} --per_device_train_batch_size 1 "
            f"--learning_rate {lr}")


def _run(cmd: list, log_path: str, timeout: float = None, env: dict = None) -> bool:
    with open(log_path, "w") as f:
        try:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=SCRIPTS_DIR, timeout=timeout,
                               env={**os.environ, **(env or {})})
            ok = p.returncode == 0
        except subprocess.TimeoutExpired:
            f.write(f"\n[sn56][affine] timed out after {timeout}s\n")
            ok = False
    _tail(log_path)
    return ok


def _tail(path: str, n: int = 15) -> None:
    try:
        with open(path) as f:
            lines = f.readlines()[-n:]
        for line in lines:
            print(f"    | {line.rstrip()}", flush=True)
    except OSError:
        pass


def _read_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def run_guard(model_path: str, cand_dir: str, request_path: str, work: str, timeout: float, gpus: int) -> dict:
    """Base and candidate sampled on the same prompts and seeds; concurrent on two GPUs, else one after the other."""
    outs = {"base": os.path.join(work, "guard_base.json"), "cand": os.path.join(work, "guard_cand.json")}
    for p in outs.values():
        if os.path.exists(p):
            os.remove(p)
    jobs = {"base": model_path, "cand": cand_dir}
    t0 = time.time()
    if gpus >= 2:
        procs = {}
        for i, (name, model) in enumerate(jobs.items()):
            lf = open(os.path.join(work, f"guard_{name}.log"), "w")
            procs[name] = (subprocess.Popen(
                [GRPO_PY, "affine_guard.py", "--model", model, "--tokenizer", model_path, "--request", request_path,
                 "--out", outs[name]], cwd=SCRIPTS_DIR, stdout=lf, stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "VLLM_USE_FLASHINFER_SAMPLER": "0"}), lf)
        for name, (proc, lf) in procs.items():
            try:
                proc.wait(timeout=max(1.0, timeout - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                proc.kill()
                log(f"guard {name} timed out")
            lf.close()
            _tail(os.path.join(work, f"guard_{name}.log"), 6)
    else:
        for name, model in jobs.items():
            left = timeout - (time.time() - t0)
            if left <= 60:
                break
            _run([GRPO_PY, "affine_guard.py", "--model", model, "--tokenizer", model_path, "--request", request_path,
                  "--out", outs[name]], os.path.join(work, f"guard_{name}.log"), timeout=left,
                 env={"CUDA_VISIBLE_DEVICES": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    return {name: _read_json(path) for name, path in outs.items()}


GUARD_TIE = 0.005  # the candidate ships when its paired mean is at most this far below the original's


def guard_verdict(base: dict, cand: dict) -> tuple:
    """(ship candidate?, reason). Paired over the same prompts and seeds, the candidate ships only when it measures at
    least as well as the original model (GUARD_TIE): the original is the known alternative, so a candidate that measures
    worse is not shipped on the chance that it is not. A candidate that fails in the guard while the original runs there
    is broken (does not serve, NaNs) and is not shipped; when both fail (the guard's own infrastructure) it is."""
    base_ok = bool(base and base.get("per_prompt"))
    cand_ok = bool(cand and cand.get("per_prompt"))
    if not cand_ok:
        if base_ok:
            return False, "candidate failed in the guard while the original model ran: shipping the original"
        return True, "guard failed for both models: kept the candidate"
    if not base_ok or len(base["per_prompt"]) != len(cand["per_prompt"]):
        return True, "guard has no paired result for the original model: kept the candidate"
    diffs = [c - b for b, c in zip(base["per_prompt"], cand["per_prompt"])]
    mean = sum(diffs) / len(diffs)
    se = (statistics.pstdev(diffs) / (len(diffs) ** 0.5)) if len(diffs) > 1 else 1.0
    capped_jump = float(cand.get("capped_rate", 0)) - float(base.get("capped_rate", 0))
    detail = (f"acc base={base['acc']:.4f} cand={cand['acc']:.4f} diff={mean:+.4f} (se {se:.4f}), "
              f"capped base={base.get('capped_rate', 0):.3f} cand={cand.get('capped_rate', 0):.3f}, "
              f"loop base={base.get('loop_rate', 0):.3f} cand={cand.get('loop_rate', 0):.3f}")
    if capped_jump > 0.15:
        return False, "capped-rate jump: " + detail
    if mean < -GUARD_TIE:
        return False, "candidate measured worse: " + detail
    return True, "ok: " + detail


def ship_dir(src: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    for entry in os.listdir(dst):
        p = os.path.join(dst, entry)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    for entry in os.listdir(src):
        shutil.move(os.path.join(src, entry), os.path.join(dst, entry))


class _SkipTraining(Exception):
    pass


def run(train_info: dict, ds_folder: str, output_dir: str, submission_dir: str, gpus: int, retries: int,
        expected_repo_name: str, run_training) -> bool:
    """Train and ship the Affine GRPO task. Returns whether a trained candidate (not the fallback) was shipped."""
    task_id = train_info["task_id"]
    model_path = train_info["model_path"]
    end_ts = end_timestamp(train_info["end_time"])
    info = build_request(train_info, ds_folder, output_dir)
    request_path = os.path.join(ds_folder, f"affine_request_{task_id}.json")
    with open(request_path, "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    hp = info["train_request"]["affine"]
    log(f"Affine GRPO task: model={train_info['model_name']} gpus={gpus} hp={json.dumps(hp)} "
        f"guard={'on' if guard_wanted() and os.path.exists(GRPO_PY) else 'off'} fla={os.path.isdir(FLA_DIR)}")

    shipped_candidate = False
    cand_dir = os.path.join(output_dir, "affine_candidate")
    if not train_wanted():
        log("training off (SN56_AFFINE_TRAIN=0): shipping the original weights")
    try:
        if not train_wanted():
            raise _SkipTraining()
        prep_ok = _run(["python", "affine_data.py", request_path], os.path.join(ds_folder, f"affine_prep_{task_id}.log"))
        if prep_ok:
            cmd = train_command(request_path, output_dir, gpus, float(hp["learning_rate"]))
            log(f"train: {cmd}")
            run_training(cmd, os.path.join(ds_folder, f"train_{task_id}.log"), task_id, max(1, min(retries, 3)),
                         TASK_LABEL, expected_repo_name)
        else:
            log("prep failed: shipping the original weights")
        report = _read_json(os.path.join(output_dir, "affine_train_report.json")) or {}
        adapter = os.path.join(output_dir, "affine_adapter.safetensors")
        log(f"train report: {json.dumps({k: v for k, v in report.items() if k != 'history'})}")
        candidate = False
        if os.path.exists(adapter) and report.get("improved"):
            if os.path.exists(cand_dir):
                shutil.rmtree(cand_dir)
            candidate = _run(["python", "affine_weights.py", "merge", model_path, adapter, cand_dir],
                             os.path.join(ds_folder, f"affine_merge_{task_id}.log"))
        elif os.path.exists(adapter):
            log("dev loss did not improve on the original model: shipping the original weights")
        if candidate:
            left = end_ts - time.time() - SHIP_MARGIN_SECONDS
            if guard_wanted() and os.path.exists(GRPO_PY) and left > GUARD_MIN_SECONDS:
                res = run_guard(model_path, cand_dir, request_path, output_dir, timeout=left, gpus=gpus)
                candidate, reason = guard_verdict(res.get("base"), res.get("cand"))
                log(f"guard: {reason}")
            else:
                log(f"guard skipped ({left:.0f}s left, venv={os.path.exists(GRPO_PY)}, wanted={guard_wanted()})")
        if candidate:
            ship_dir(cand_dir, submission_dir)
            shipped_candidate = True
    except _SkipTraining:
        pass
    except Exception as exc:  # never leave the submission empty
        log(f"pipeline error {type(exc).__name__}: {exc}")
    if not shipped_candidate:
        ok = _run(["python", "affine_weights.py", "fallback", model_path, submission_dir],
                  os.path.join(ds_folder, f"affine_fallback_{task_id}.log"))
        if not ok:  # last resort: the original files as they are
            log("fallback write failed: copying the original files")
            os.makedirs(submission_dir, exist_ok=True)
            for entry in os.listdir(model_path):
                s = os.path.join(model_path, entry)
                if os.path.isfile(s):
                    shutil.copy2(s, os.path.join(submission_dir, entry))
    log(f"shipped {'the trained candidate' if shipped_candidate else 'the original weights'} to {submission_dir}")
    return shipped_candidate
