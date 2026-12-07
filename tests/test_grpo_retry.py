"""GRPO retries in text_trainer.run_training. The GRPO venv and the main env both run TRL 1.10.

1. Every GRPO command ends with --use_vllm True. replace_args_in_cmd needed whitespace after the value, so turning
   vLLM off (vLLM out of memory, or out of memory at batch 1) returned None and the retry crashed on None.replace.
2. The out-of-memory retry halves the batch. TRL needs the generation batch (batch * processes * accumulation) to be
   whole prompt groups, so 40 -> 20 with 8 generations on one GPU raised in GRPOConfig, and so did every later
   attempt. The retry now raises gradient accumulation by the least that keeps whole groups.
"""
import ast
import os
import re
import sys
import types

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = next(p for p in (os.path.join(_HERE, "..", "scripts"), "/workspace/scripts")
                if os.path.isfile(os.path.join(p, "text_trainer.py")))
sys.path.insert(0, _SCRIPTS)

_PROBES = ("get_model_architecture", "get_model_num_params", "get_use_liger", "disable_flash_attention",
           "get_use_vllm", "get_gradient_checkpointing", "get_gpu_count")
QWEN_05B = 494_032_768  # Qwen/Qwen2.5-0.5B, the 2026-12-01 GRPO task


@pytest.fixture
def grpo(monkeypatch):
    """grpo_config; a stand-in model_utility where torch is not installed (each test replaces the probes it calls)."""
    try:
        import grpo_config
    except ImportError:
        stub = types.ModuleType("model_utility")
        for name in _PROBES:
            setattr(stub, name, None)
        monkeypatch.setitem(sys.modules, "model_utility", stub)
        import grpo_config
    return grpo_config


def _run_cmd(grpo, monkeypatch, params, gpus):
    """The command text_trainer runs for a GRPO task on a Qwen2-style model of `params` with `gpus` GPUs."""
    probes = {
        "get_model_architecture": lambda path: "qwen2forcausallm",
        "get_model_num_params": lambda name, path: params,
        "get_use_liger": lambda arch: "True",
        "disable_flash_attention": lambda arch, name: "False",
        "get_use_vllm": lambda arch, name, path="": True,
        "get_gradient_checkpointing": lambda name: "True",
        "get_gpu_count": lambda: gpus,
    }
    for name, probe in probes.items():
        monkeypatch.setattr(grpo, name, probe)
    info = {
        "model_name": "org/model", "model_path": "/cache/models/model", "task_id": "t", "dataset": "d",
        "hours_to_complete": 1.5, "expected_repo_name": "r", "end_time": "2026-12-01 06:00:00",
        "submission_dir": "/app/checkpoints/t/r", "output_dir": "/workspace/scripts/soutputs/t",
        "request_path": "datasets/training_request_t.json", "reg_ratio": 1.0, "baseline_stats": None,
        "dataset_type": {"field_prompt": "instruction", "reward_functions": [
            {"reward_func": "def reward(completions, **kwargs):\n    return [0.0] * len(completions)",
             "reward_weight": 1.0}]},
    }
    return grpo.get_training_json(info)["run_cmd"]


def _trainer(grpo):
    """text_trainer's retry helpers, run from its source: importing text_trainer needs the whole training stack."""
    with open(os.path.join(_SCRIPTS, "text_trainer.py")) as f:
        tree = ast.parse(f.read())
    wanted = {"replace_args_in_cmd", "extract_value_from_cmd", "grpo_main_env_without_vllm", "grpo_keep_whole_groups"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted
    ns = {"re": re, "GRPO_VENV_TORCHRUN": grpo.GRPO_VENV_TORCHRUN, "fit_accumulation": grpo.fit_accumulation}
    exec(compile(ast.Module(nodes, type_ignores=[]), "text_trainer.py", "exec"), ns)
    return types.SimpleNamespace(**{name: ns[name] for name in wanted})


def _shape(t, cmd):
    return tuple(int(t.extract_value_from_cmd(cmd, name)) for name in
                 ("per_device_train_batch_size", "gradient_accumulation_steps", "num_generations"))


def test_flag_at_the_end(grpo):
    t = _trainer(grpo)
    cmd = "torchrun train.py --a 1 --b 2 --c 3"
    assert t.extract_value_from_cmd(cmd, "c") == "3"
    assert t.replace_args_in_cmd(cmd, "c", "4").split() == "torchrun train.py --a 1 --b 2 --c 4".split()
    assert t.replace_args_in_cmd(cmd, "b", "5") == "torchrun train.py --a 1  --b 5  --c 3"  # as before
    assert t.replace_args_in_cmd(cmd, "d", "1") is None


def test_vllm_off_retry(grpo, monkeypatch):
    t = _trainer(grpo)
    cmd = _run_cmd(grpo, monkeypatch, QWEN_05B, 1)
    assert cmd.rstrip().endswith("--use_vllm True")
    cmd = t.grpo_main_env_without_vllm(t.replace_args_in_cmd(cmd, "use_vllm", "False"))
    assert t.extract_value_from_cmd(cmd, "use_vllm") == "False"
    assert "--use_vllm True" not in cmd and grpo.GRPO_VENV_TORCHRUN not in cmd


def test_fit_accumulation(grpo):
    fit = grpo.fit_accumulation
    assert fit(20, 1, 1, 8) == 2      # 0.5B task, 40 -> 20
    assert fit(10, 2, 1, 8) == 4
    assert fit(5, 4, 1, 8) == 8
    assert fit(2, 8, 1, 8) == 8       # 16 is 2 whole groups: unchanged
    assert fit(5, 1, 1, 2) == 2       # 2 generations, odd batch
    assert fit(21, 4, 2, 8) == 4      # 3B on 2 GPUs: 168 is whole groups


@pytest.mark.parametrize("params,gpus", [(QWEN_05B, 1), (1_500_000_000, 1), (3_000_000_000, 1),
                                         (3_000_000_000, 2), (7_000_000_000, 4), (16_000_000_000, 4)])
def test_oom_halving_keeps_whole_groups(grpo, monkeypatch, params, gpus):
    """run_training's out-of-memory branch, down to batch 1, on the command each model size gets."""
    t = _trainer(grpo)
    cmd = _run_cmd(grpo, monkeypatch, params, gpus)
    batch, accum, gens = _shape(t, cmd)
    assert (batch * gpus * accum) % gens == 0
    while batch > 1:
        cmd = t.replace_args_in_cmd(cmd, "per_device_train_batch_size", str(batch // 2))
        cmd = t.grpo_keep_whole_groups(cmd)
        new_batch, new_accum, new_gens = _shape(t, cmd)
        assert (new_batch, new_gens) == (batch // 2, gens)
        assert (new_batch * gpus * new_accum) % gens == 0  # TRL 1.10 GRPOConfig.__post_init__
        if (new_batch * gpus * accum) % gens == 0:
            assert new_accum == accum                      # where halving alone was fine, nothing changes
        batch, accum = new_batch, new_accum


def test_oom_sequence_for_the_0_5b_task(grpo, monkeypatch):
    t = _trainer(grpo)
    cmd = _run_cmd(grpo, monkeypatch, QWEN_05B, 1)
    shapes = [_shape(t, cmd)[:2]]
    while shapes[-1][0] > 1:
        cmd = t.replace_args_in_cmd(cmd, "per_device_train_batch_size", str(shapes[-1][0] // 2))
        cmd = t.grpo_keep_whole_groups(cmd)
        shapes.append(_shape(t, cmd)[:2])
    assert shapes == [(40, 1), (20, 2), (10, 4), (5, 8), (2, 8), (1, 8)]


def test_run_training_wires_it():
    with open(os.path.join(_SCRIPTS, "text_trainer.py")) as f:
        src = f.read()
    oom = src[src.index("if error_type == OOM_ERROR and not _fp32_relaunch:"):
              src.index("elif error_type == VLLM_OOM_ERROR:")]
    assert "train_cmd = grpo_keep_whole_groups(train_cmd)" in oom
