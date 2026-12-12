"""Member runs (second trajectory) for DPO on more than one GPU.

The member code (second_trajectory) already runs on several GPUs for instruct tasks: every decision is taken on
rank 0 and broadcast, failures are agreed across ranks, and training collectives run under a short timeout so a
stuck rank ends the member instead of the run.  DPO called it only on one GPU.  The validator sizes a DPO job at 3x
the model's parameters, so every DPO model over 1.33B gets 2 or 4 GPUs, and on those tasks the time A0 leaves was
never used.  Here DPO calls it on any plain DDP run.  DeepSpeed and FSDP runs (9B and up) shard the weights, which
the member code does not handle; they stay single-trajectory, as before.
"""
from typing import Optional

import member_guard
import release_defaults

ENV = "SN56_DPO_MULTI_GPU_MEMBERS"
_FALSY = {"", "0", "false", "no", "off"}


def enabled() -> bool:
    return release_defaults.raw(ENV).strip().lower() not in _FALSY


def world_ok(world_size, sharded: bool) -> tuple:
    """(members allowed, why) for a run on `world_size` processes."""
    world = int(world_size or 1)
    if world <= 1:
        return True, "single_gpu"
    if sharded:
        return False, f"world_size={world}:sharded"
    if not enabled():
        return False, f"world_size={world}:{ENV}=0"
    return True, f"ddp:{world}"


def a0_step_secs(facts) -> Optional[float]:
    """Seconds per optimizer step: the LR search's measure, else A0's own (train runtime over steps)."""
    t = getattr(facts, "t_per_step_search", None)
    if t:
        return float(t)
    rt, n = getattr(facts, "train_runtime", None), int(getattr(facts, "steps_run", 0) or 0)
    if rt and n > 0:
        return float(rt) / n
    return None


def collective_timeout(facts, training_args) -> Optional[float]:
    """Collective timeout for the post-soup dev pass on several GPUs, as instruct sets it (none on one GPU)."""
    if int(getattr(training_args, "world_size", 1) or 1) <= 1:
        return None
    return member_guard.collective_timeout_secs(a0_step_secs(facts), getattr(facts, "eval_runtime", None))
