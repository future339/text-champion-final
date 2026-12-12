"""dpo_members: DPO calls the member code (second trajectory) on plain DDP runs, not only on one GPU; sharded runs
and the switch keep the old behaviour, and the member code's own gate lets such a run through on a real 2-process
group (CPU, gloo)."""
import importlib.machinery
import json
import os
import socket
import sys
import tempfile
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import dpo_members  # noqa: E402
import member_guard  # noqa: E402


def import_second_trajectory():
    """second_trajectory pulls in bitsandbytes and wandb (unused on these paths): stub them for that import only."""
    if "second_trajectory" in sys.modules:
        return sys.modules["second_trajectory"]
    names = ("bitsandbytes", "bitsandbytes.functional", "wandb")
    added = []
    for n in names:
        if n in sys.modules:
            continue
        m = types.ModuleType(n)
        m.__spec__ = importlib.machinery.ModuleSpec(n, None, is_package=(n == "bitsandbytes"))
        if n == "bitsandbytes":
            m.__path__ = []
        sys.modules[n] = m
        added.append(n)
    if "bitsandbytes" in added:
        sys.modules["bitsandbytes"].functional = sys.modules["bitsandbytes.functional"]
    try:
        import second_trajectory
        return second_trajectory
    finally:
        for n in added:
            del sys.modules[n]


class Args(types.SimpleNamespace):
    pass


def test_world_ok(monkeypatch):
    monkeypatch.delenv(dpo_members.ENV, raising=False)
    assert dpo_members.world_ok(1, False) == (True, "single_gpu")
    assert dpo_members.world_ok(1, True)[0]                         # one GPU: unchanged
    assert dpo_members.world_ok(4, False) == (True, "ddp:4")
    assert dpo_members.world_ok(2, False)[0]
    ok, why = dpo_members.world_ok(4, True)
    assert not ok and "sharded" in why
    monkeypatch.setenv(dpo_members.ENV, "0")
    ok, why = dpo_members.world_ok(4, False)
    assert not ok and dpo_members.ENV in why
    assert dpo_members.world_ok(1, False)[0]


def test_collective_timeout_is_instructs_rule_on_several_gpus_only(monkeypatch):
    monkeypatch.delenv(member_guard.ENV_TIMEOUT, raising=False)
    facts = types.SimpleNamespace(t_per_step_search=4.0, eval_runtime=50.0, train_runtime=None, steps_run=0)
    assert dpo_members.collective_timeout(facts, Args(world_size=1)) is None
    want = max(member_guard.MIN_COLLECTIVE_TIMEOUT_SECS, member_guard.TIMEOUT_STEP_MULT * 4.0,
               member_guard.TIMEOUT_POINT_MULT * 50.0)
    assert dpo_members.collective_timeout(facts, Args(world_size=4)) == want
    no_search = types.SimpleNamespace(t_per_step_search=None, eval_runtime=None, train_runtime=900.0, steps_run=100)
    assert dpo_members.a0_step_secs(no_search) == 9.0                # A0's own pace when the LR search was cached
    assert dpo_members.collective_timeout(no_search, Args(world_size=2)) == max(
        member_guard.MIN_COLLECTIVE_TIMEOUT_SECS, member_guard.TIMEOUT_STEP_MULT * 9.0)
    nothing = types.SimpleNamespace(t_per_step_search=None, eval_runtime=None, train_runtime=None, steps_run=0)
    assert dpo_members.collective_timeout(nothing, Args(world_size=2)) == member_guard.MIN_COLLECTIVE_TIMEOUT_SECS


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _single(rank, out_dir):
    import test_dpo_members as t
    st = t.import_second_trajectory()
    facts = st.Attempt0Facts(best_step=10, world_size=2, avg_mode="ram", is_final_run=True)
    with open(os.path.join(out_dir, "single.json"), "w") as f:
        json.dump({"members_on_world_4": st.members_on_world(4),
                   "gate": st._gate(facts, t.Args(deepspeed=None, fsdp=""))}, f)


def _worker(rank, world, port, out_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import torch.distributed as dist
    import test_dpo_members as t
    st = t.import_second_trajectory()
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        facts = st.Attempt0Facts(best_step=10, world_size=world, avg_mode="ram", is_final_run=True)
        out = {"ddp": st._gate(facts, t.Args(deepspeed=None, fsdp="")),
               "deepspeed": st._gate(facts, t.Args(deepspeed="ds_config/zero3.json", fsdp="")),
               "fsdp": st._gate(facts, t.Args(deepspeed=None, fsdp="full_shard")),
               "disk": st._gate(st.Attempt0Facts(best_step=10, world_size=world, avg_mode="disk",
                                                 is_final_run=True), t.Args(deepspeed=None, fsdp="")),
               "train_dpo": dpo_members.world_ok(world, False)}
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
    finally:
        dist.destroy_process_group()


def _spawn(fn, args, nprocs):
    """Child processes only: importing second_trajectory here would leave stubbed modules behind for other tests."""
    import torch.multiprocessing as mp
    ctx = mp.start_processes(fn, args=args, nprocs=nprocs, join=False, start_method="spawn")
    for _ in range(240):
        if ctx.join(timeout=0.5):
            return
    for p in ctx.processes:
        p.kill()
    pytest.fail("child processes did not finish")


def test_member_code_wants_the_process_group_a_multi_gpu_dpo_run_says_it_has():
    out_dir = tempfile.mkdtemp()
    _spawn(_single, (out_dir,), 1)
    out = json.load(open(os.path.join(out_dir, "single.json")))
    assert out["members_on_world_4"]                                # SN56_ST_MULTI_GPU defaults on
    assert out["gate"] == "world_size=2:process_group=1"


def test_member_code_lets_a_ddp_dpo_run_through_on_a_real_process_group():
    out_dir = tempfile.mkdtemp()
    _spawn(_worker, (2, _port(), out_dir), 2)
    for r in range(2):
        out = json.load(open(os.path.join(out_dir, f"rank{r}.json")))
        assert out["ddp"] is None, out                               # members would launch
        assert out["deepspeed"] == "sharded:deepspeed" and out["fsdp"] == "sharded:fsdp"
        assert out["disk"] == "avg_mode=disk"
        assert out["train_dpo"] == [True, "ddp:2"]
