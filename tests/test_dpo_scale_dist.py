"""dpo_scale across ranks: two CPU processes (gloo) reach the same alpha and dev losses as one process, and a failure
on one rank ends the stage on every rank, weights restored, instead of leaving a rank waiting in a collective."""
import json
import os
import socket
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank, world, port, tok_dir, out_dir, fail_rank):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import torch.distributed as dist
    import transformers
    import dpo_scale
    import test_dpo_scale as t
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        tok = transformers.PreTrainedTokenizerFast.from_pretrained(tok_dir)
        ref, pol = t._model(tok, 0), t._model(tok, 0)
        torch.manual_seed(1)
        with torch.no_grad():
            for p in pol.parameters():
                p.add_(2.0 * torch.randn_like(p) * p.detach().abs().mean().clamp_min(1e-3))
        before = {n: p.detach().clone() for n, p in pol.named_parameters()}
        t._register()
        if rank == fail_rank:
            def boom(*a, **k):
                raise RuntimeError("injected")
            dpo_scale.completion_logp = boom
        rec = dpo_scale.fit_and_ship(pol, ref_model=ref, tokenizer=tok, log=lambda m: None)
        rec["restored"] = (not rec.get("kept")) and all(torch.equal(p, before[n]) for n, p in pol.named_parameters())
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump({k: rec.get(k) for k in ("alpha", "kept", "reason", "dev", "restored")}, f)
    finally:
        dist.destroy_process_group()


def _run(world, fail_rank=-1):
    import torch.multiprocessing as mp
    import test_dpo_scale as t
    tok_dir, out_dir = tempfile.mkdtemp(), tempfile.mkdtemp()
    t.tok.__wrapped__().save_pretrained(tok_dir)
    ctx = mp.start_processes(_worker, args=(world, _port(), tok_dir, out_dir, fail_rank), nprocs=world,
                             join=False, start_method="spawn")
    for _ in range(240):                       # 2 min: a stuck collective fails the test instead of hanging it
        if ctx.join(timeout=0.5):
            break
    else:
        for p in ctx.processes:
            p.kill()
        pytest.fail("ranks did not finish: a collective was left waiting")
    return [json.load(open(os.path.join(out_dir, f"rank{r}.json"))) for r in range(world)]


def test_two_ranks_agree_with_one():
    one = _run(1)[0]
    two = _run(2)
    assert two[0] == two[1]
    assert two[0]["alpha"] == one["alpha"] and two[0]["reason"] == one["reason"]
    for k, v in one["dev"].items():
        assert abs(two[0]["dev"][k] - v) < 1e-6


def test_a_failing_rank_ends_the_stage_everywhere():
    out = _run(2, fail_rank=1)
    for rec in out:
        assert rec["reason"].startswith("failed") and rec["alpha"] == 1.0 and not rec["kept"], rec
        assert rec["restored"]
