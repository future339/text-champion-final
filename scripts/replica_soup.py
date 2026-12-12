"""Two-GPU tasks: one complete trainer per GPU, and the two results averaged.

Why. On a two-GPU task the base trainer runs one job across both GPUs (torchrun), and in that mode it switches
off its own best parts: the precise weight update (precise_update.py refuses a world size above 1) and the extra
"member" runs that it averages into the result (spare_budget.multi_gpu_guard). Measured on the round-3 task of
the 2026-11-23 tournament (Llama-3.1-8B, 1 hour), held-out loss, lower is better:

    base trainer on two GPUs (one job)                 1.137911
    base trainer on ONE GPU, seed 42                   1.137595
    base trainer on ONE GPU, seed 7                    1.140011
    float32 average of those two one-GPU results       1.136182

One GPU alone already matches the two-GPU job, so the second GPU was adding nothing. Used for a second,
independent run it adds a model whose average with the first is better than either.

The precise weight update is set per task type (PRECISE_OFF_TASKS, ENV_PRECISE):

  * Instruct tasks: off in the children. The one-GPU runs above had it off, as it is in the two-GPU job. With it
    on, the same task on one GPU scored 1.154282: its extra memory left room for one row per step instead of two,
    a pass took twice as long and only one member run fitted.
  * Chat tasks: the trainer's default (on). On the continuous chat task of the same tournament (8B model,
    1.5 hours) the searched learning rate is 2.7e-07. Updates of that size are smaller than the spacing of 16-bit
    weights, which is what the precise update is for; without it the result stays at the start model:

        start model, untrained                             0.621536
        two trainers, precise update off, averaged         0.621590
        one trainer on one GPU, precise update on          0.619625
        two trainers, precise update on, averaged          0.619738

What this module does when the container has exactly two GPUs and the task is an instruct or chat task:

  1. run(): starts the normal trainer (text_trainer.py, unchanged flow) twice, as two child processes.
     Each child sees one GPU, has its own working copy, state file and output directories, and its own seed.
     The children get the task's time minus MERGE_MINUTES. Memory checks inside a child count on half of the
     container's memory (host_snapshot.ram_budget).
  2. merge(): when both children finished a normal training run, the weights are averaged tensor by tensor in
     float32 and stored in the model's own number format; config and tokenizer files come from the first.
  3. Fall-backs, so the task always ends with one valid model: if only one child trained normally its model is
     the result; if averaging fails for any reason the first child's model is the result.

Everything else (tokenising, rate search, soups inside a run, the dev pass) is the base trainer's own code,
running once per GPU.
"""
import glob
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import release_defaults

ENV_INDEX = "SN56_REPLICA"            # set here for the children: "0" or "1"
ENV_COUNT = "SN56_REPLICAS"           # set here for the children: how many trainers share the container
ENV_STATE_FILE = "SN56_STATE_FILE"    # set here for the children: private trainer state file
ENV_SEED = "SN56_REPLICA_SEED"        # set here for the children: training seed
ENV_CPU_SHARE = "SN56_LOCAL_WORLD_SIZE"   # read by host_cpu.py: processes sharing the container's CPU cores
ENV_PRECISE = "SN56_PRECISE_UPDATE"       # read by precise_update.py
# Children of these task types run with the precise weight update off; the others keep the trainer's default (on).
PRECISE_OFF_TASKS = ("InstructTextTask",)
TASKS = ("InstructTextTask", "ChatTask")
REPLICAS = 2
SEEDS = (42, 7)                       # 42 is the base trainer's seed
MERGE_MINUTES = 5.0                   # kept back for the averaging step (an 8B model takes about 1.5 minutes)
MIN_TASK_MINUTES = 30.0               # shorter tasks keep the base flow
LATE_GRACE_SECONDS = 150.0            # a child still running this long after its own deadline is stopped


def enabled() -> bool:
    return release_defaults.raw("SN56_REPLICA_SOUP").strip().lower() not in ("0", "false", "no", "off")


def is_child() -> bool:
    return os.environ.get(ENV_INDEX, "") != ""


def replica_count() -> int:
    """How many trainers share this container's memory (1 outside replica mode)."""
    try:
        return max(1, int(os.environ.get(ENV_COUNT, "1")))
    except ValueError:
        return 1


def child_seed():
    """Seed for this child, or None when the base seed applies."""
    raw = os.environ.get(ENV_SEED, "").strip()
    return int(raw) if raw.lstrip("-").isdigit() else None


def _gpu_names() -> list:
    """The container's GPUs as CUDA_VISIBLE_DEVICES entries."""
    listed = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    if listed:
        return listed
    try:
        import torch
        return [str(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return []


def wanted(task_type: str, hours: float, repo_name) -> bool:
    """True when this process should run two one-GPU trainers and average them."""
    if not enabled() or is_child() or task_type not in TASKS or not repo_name:
        return False
    if float(hours) * 60.0 < MIN_TASK_MINUTES:
        return False
    return len(_gpu_names()) == REPLICAS


def _arg(argv: list, name: str) -> str:
    """Value of a command-line option given as `--name value` or `--name=value`; "" when absent."""
    for position, item in enumerate(argv):
        if item == name and position + 1 < len(argv):
            return argv[position + 1]
        if item.startswith(name + "="):
            return item.split("=", 1)[1]
    return ""


def _with_args(argv: list, changes: dict) -> list:
    """argv with the given '--name' values replaced ('--name value' and '--name=value' forms)."""
    out, i, seen = [], 0, set()
    while i < len(argv):
        tok = argv[i]
        name = tok.split("=", 1)[0]
        if name in changes:
            seen.add(name)
            out += [name, str(changes[name])]
            i += 1 if "=" in tok else 2
            continue
        out.append(tok)
        i += 1
    for name, value in changes.items():
        if name not in seen:
            out += [name, str(value)]
    return out


def _workdir(index: int) -> str:
    """Working directory of a child: the code directory itself for the first, a private copy for the others."""
    here = os.getcwd()
    if index == 0:
        return here
    copy = f"{here.rstrip('/')}_replica{index}"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(here, copy, symlinks=True,
                    ignore=shutil.ignore_patterns("soutputs", "datasets", "__pycache__", "wandb"))
    return copy


def _pump(stream, tag: str) -> None:
    """Copy a child's output to ours, each line marked with the replica. Never stops reading."""
    for line in iter(stream.readline, ""):
        try:
            sys.stdout.write(f"[{tag}] {line}")
            sys.stdout.flush()
        except Exception:
            pass
    stream.close()


def _trained_ok(workdir: str, task_id: str) -> bool:
    """The base trainer's own success marker of a normal training run."""
    return os.path.exists(os.path.join(workdir, "soutputs", task_id, "success.txt"))


def _weight_files(directory: str) -> list:
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(directory, "*.safetensors")))


def merge(dirs: list, out: str) -> int:
    """Average the *.safetensors of the model directories into `out`; other files are copied from the first.

    Float tensors: float32 mean, stored in the first model's own dtype. Integer tensors: taken from the first.
    Raises when the models do not have the same files, tensor names and shapes. Returns the tensors averaged.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    names = _weight_files(dirs[0])
    if not names or any(_weight_files(d) != names for d in dirs[1:]):
        raise ValueError("the models do not have the same weight files")
    os.makedirs(out, exist_ok=True)
    for path in glob.glob(os.path.join(dirs[0], "*")):
        if os.path.isfile(path) and not path.endswith(".safetensors"):
            shutil.copy(path, os.path.join(out, os.path.basename(path)))
    averaged = 0
    for name in names:
        handles = [safe_open(os.path.join(d, name), "pt") for d in dirs]
        keys = list(handles[0].keys())
        if any(sorted(h.keys()) != sorted(keys) for h in handles[1:]):
            raise ValueError(f"{name}: the models do not have the same tensors")
        tensors = {}
        for key in keys:
            first = handles[0].get_tensor(key)
            if not first.is_floating_point():
                tensors[key] = first
                continue
            total = first.float()
            for handle in handles[1:]:
                other = handle.get_tensor(key)
                if other.shape != first.shape:
                    raise ValueError(f"{name}:{key}: shapes differ")
                total = total + other.float()
            mean = total / len(handles)
            if not bool(mean.isfinite().all()):
                raise ValueError(f"{name}:{key}: the average is not finite")
            tensors[key] = mean.to(first.dtype)
            averaged += 1
        save_file(tensors, os.path.join(out, name), metadata=handles[0].metadata())
        del tensors, handles
    return averaged


def _install(src: str, dest: str) -> None:
    """Move every file of `src` into `dest` (same volume: a rename per file), replacing what is there."""
    os.makedirs(dest, exist_ok=True)
    for path in glob.glob(os.path.join(src, "*")):
        target = os.path.join(dest, os.path.basename(path))
        if os.path.isdir(target) and not os.path.islink(target):
            shutil.rmtree(target, ignore_errors=True)
        os.replace(path, target)


def run(argv: list, task_id: str, hours: float, repo_name: str, submission_dir: str):
    """Train one replica per GPU and leave the task's model in `submission_dir`.

    Returns how the model was made, or None when the replicas could not be started (nothing was run)."""
    gpus = _gpu_names()[:REPLICAS]
    task_type = _arg(argv, "--task-type")
    child_hours = float(hours) - MERGE_MINUTES / 60.0
    started = time.time()
    print(f"[replica_soup] {REPLICAS} GPUs: one trainer per GPU, {child_hours:.3f} h each, then the average "
          f"({MERGE_MINUTES:.0f} min kept back)", flush=True)

    try:
        workdirs = [_workdir(index) for index in range(len(gpus))]
    except Exception as exc:   # nothing started yet: the caller runs the normal flow
        print(f"[replica_soup] could not prepare the working copies ({type(exc).__name__}: {exc})", flush=True)
        return None

    children = []
    for index, gpu in enumerate(gpus):
        workdir = workdirs[index]
        child_repo = f"{repo_name}-replica{index}"
        env = dict(os.environ)
        env.pop("SN56_RUN_ROOT", None)   # each child derives its own from its repo name
        env.update({"CUDA_VISIBLE_DEVICES": gpu, ENV_INDEX: str(index), ENV_COUNT: str(REPLICAS),
                    ENV_STATE_FILE: f"/tmp/trainer_state_replica{index}.json", ENV_SEED: str(SEEDS[index]),
                    ENV_CPU_SHARE: str(REPLICAS)})
        env.setdefault("SN56_LR_PIN", "1.0")   # the x1.3 one-GPU pin was validated on one-GPU tasks only
        if task_type in PRECISE_OFF_TASKS:
            env[ENV_PRECISE] = "0"
        env.setdefault("PYTHONUNBUFFERED", "1")
        cmd = [sys.executable, "-m", "text_trainer"] + _with_args(
            argv, {"--hours-to-complete": f"{child_hours:.5f}", "--expected-repo-name": child_repo})
        try:
            # own process group, so that a late child can be stopped together with the trainer it started
            proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, errors="replace", start_new_session=True)
        except Exception as exc:
            print(f"[replica_soup] replica {index} could not be started ({type(exc).__name__}: {exc})", flush=True)
            continue
        threading.Thread(target=_pump, args=(proc.stdout, f"r{index}"), daemon=True).start()
        children.append({"index": index, "proc": proc, "workdir": workdir,
                         "dir": os.path.join(os.path.dirname(submission_dir.rstrip("/")), child_repo)})
    if not children:
        return None

    deadline = started + child_hours * 3600.0 + LATE_GRACE_SECONDS
    for child in children:
        try:
            child["proc"].wait(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            print(f"[replica_soup] replica {child['index']} is past its deadline: stopped", flush=True)
            try:
                os.killpg(child["proc"].pid, signal.SIGKILL)
            except OSError:
                child["proc"].kill()
            child["proc"].wait()

    for child in children:
        child["weights"] = bool(_weight_files(child["dir"]))
        child["trained"] = child["weights"] and _trained_ok(child["workdir"], task_id)
        print(f"[replica_soup] replica {child['index']}: exit={child['proc'].returncode} "
              f"weights={child['weights']} trained={child['trained']}", flush=True)

    trained = [c for c in children if c["trained"]]
    made = None
    if len(trained) == REPLICAS:   # only models of normal training runs are averaged
        staging = submission_dir.rstrip("/") + ".merging"
        try:
            shutil.rmtree(staging, ignore_errors=True)
            t0 = time.time()
            n = merge([c["dir"] for c in trained], staging)
            _install(staging, submission_dir)
            made = f"average of {REPLICAS} replicas ({n} tensors, {time.time() - t0:.0f} s)"
        except Exception as exc:   # any failure: the first replica's own model is the result
            print(f"[replica_soup] averaging failed ({type(exc).__name__}: {exc}); using one replica", flush=True)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    if made is None:
        pick = (trained or [c for c in children if c["weights"]] or [None])[0]
        if pick is None:
            print("[replica_soup] no replica left a model", flush=True)
            return "none"
        _install(pick["dir"], submission_dir)
        made = f"replica {pick['index']} alone"
    for child in children:
        shutil.rmtree(child["dir"], ignore_errors=True)
    print(f"[replica_soup] result: {made}; {time.time() - started:.0f} s in all", flush=True)
    return made
