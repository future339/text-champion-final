"""cand_v6_a025_lrc_tol_fe_g8: GRPO trains with 8 completions per prompt (was 2); evaluation keeps 2, as the
validator scores it. The generation batch (batch * gpus * grad_accum) must hold whole prompt groups (TRL 1.10)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", "scripts"), "/workspace/scripts"):
    if os.path.isfile(os.path.join(_p, "grpo_config.py")):
        sys.path.insert(0, _p)
        break


def _src():
    import grpo_config
    return open(grpo_config.__file__).read()


def test_defaults():
    import grpo_config as gc
    assert gc.GRPO_NUM_GENERATIONS == 8
    assert gc.GRPO_NUM_GENERATIONS_EVAL == 2


def test_run_cmd_passes_both_generation_counts():
    s = _src()
    assert "--num_generations {num_generations} --num_generations_eval {num_generations_eval}" in s
    assert '"num_generations": GRPO_NUM_GENERATIONS' in s
    assert '"num_generations_eval": GRPO_NUM_GENERATIONS_EVAL' in s


def test_fit_keeps_whole_groups():
    from grpo_config import fit_generations as fit
    for bs, ga, gpus in [(40, 1, 1), (42, 1, 1), (24, 2, 1), (16, 4, 1), (10, 4, 1), (2, 4, 1), (8, 4, 1),
                         (21, 1, 1), (33, 1, 2), (6, 4, 1), (1, 4, 2), (42, 1, 8), (12, 1, 1), (3, 1, 1)]:
        b, g = fit(bs, ga, gpus, 8)
        assert (b * ga * gpus) % g == 0, (bs, ga, gpus, b, g)
        assert g in (8, 4, 2) and 1 <= b <= bs, (bs, ga, gpus, b, g)


def test_fit_examples():
    from grpo_config import fit_generations as fit
    assert fit(40, 1, 1, 8) == (40, 8)      # 1-2B bucket, unchanged
    assert fit(42, 1, 1, 8) == (40, 8)      # 2-4B bucket: 42 -> 40
    assert fit(2, 4, 1, 8) == (2, 8)        # big models: 2 * 4 = 8
    assert fit(10, 4, 1, 8) == (10, 8)      # slow-reward 1-2B: 40
    assert fit(3, 1, 1, 8) == (2, 2)        # no batch >= 3/4 fits 8 or 4: 2 generations, batch 3 -> 2 (3 is odd)


def test_switch_restores_two(monkeypatch):
    import importlib
    monkeypatch.setenv("SN56_GRPO_NUM_GENERATIONS", "2")
    import grpo_config
    gc = importlib.reload(grpo_config)
    try:
        assert gc.GRPO_NUM_GENERATIONS == 2
        assert gc.fit_generations(42, 1, 1, 2) == (42, 2)
    finally:
        monkeypatch.delenv("SN56_GRPO_NUM_GENERATIONS")
        importlib.reload(grpo_config)


def test_built_on_fast_eval():
    import grpo_config
    src = open(os.path.join(os.path.dirname(grpo_config.__file__), "train_instruct.py")).read()
    assert 'environ.get("SN56_ALLOC_EXPANDABLE", "0")' in src
