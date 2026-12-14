"""Behaviour ported from 56-gradient and sn56-text-gendarsenx."""
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

_STUBS = []
try:
    import bitsandbytes  # noqa: F401
except ImportError:      # CPU test environment: dev_pass only names it
    from unittest import mock
    _STUBS = ["bitsandbytes", "bitsandbytes.functional", "bitsandbytes.optim"]
    for _m in _STUBS:
        sys.modules[_m] = mock.MagicMock()

import dev_pass
for _m in _STUBS:        # other test files must not see the stubs
    sys.modules.pop(_m, None)
import lfm2_posid_conv
import replica_soup
import scored_rows


def test_window_follows_the_scorer_rule():
    assert scored_rows.scorer_window(None) == 4096
    assert scored_rows.scorer_window(32768) == 4096
    assert scored_rows.scorer_window(8192) == 4096
    assert scored_rows.scorer_window(2048) == 1024
    assert scored_rows.scorer_window(2049) == 1025


def test_length_is_capped_only_above_the_window():
    r = scored_rows.training_length(18432, 40960, median=653)
    assert (r.length, r.capped) == (4096, True)
    r = scored_rows.training_length(2048, 32768, median=100)
    assert (r.length, r.capped) == (2048, False)
    r = scored_rows.training_length(None, 2048)
    assert (r.length, r.capped) == (1024, True)


def test_no_cap_when_most_rows_are_above_the_window():
    r = scored_rows.training_length(12000, 40960, median=9000)
    assert (r.length, r.capped) == (12000, False)


def test_window_switch(monkeypatch):
    monkeypatch.setenv("SN56_SCORED_WINDOW", "0")
    assert scored_rows.training_length(18432, 40960).length == 18432


def test_replicas_are_off_by_default_and_need_two_gpus(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert not replica_soup.wanted("InstructTextTask", 1.0, "repo")
    monkeypatch.setenv("SN56_REPLICA_SOUP", "1")
    assert replica_soup.wanted("InstructTextTask", 1.0, "repo")
    assert replica_soup.wanted("ChatTask", 3.0, "repo")
    assert not replica_soup.wanted("DpoTask", 1.0, "repo")
    assert not replica_soup.wanted("InstructTextTask", 0.4, "repo")
    monkeypatch.setenv("SN56_REPLICA", "0")          # a child never starts replicas of its own
    assert not replica_soup.wanted("InstructTextTask", 1.0, "repo")
    monkeypatch.delenv("SN56_REPLICA")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert not replica_soup.wanted("InstructTextTask", 1.0, "repo")


def test_replica_merge_averages_and_refuses_mismatch(tmp_path):
    from safetensors.torch import load_file, save_file
    a, b, out = (str(tmp_path / n) for n in ("a", "b", "out"))
    for d, v in ((a, 1.0), (b, 3.0)):
        os.makedirs(d)
        save_file({"w": torch.full((4,), v, dtype=torch.bfloat16)}, f"{d}/model.safetensors", metadata={"format": "pt"})
        open(f"{d}/config.json", "w").write("{}")
    assert replica_soup.merge([a, b], out) == 1
    w = load_file(f"{out}/model.safetensors")["w"]
    assert w.dtype == torch.bfloat16 and torch.equal(w.float(), torch.full((4,), 2.0))
    assert os.path.exists(f"{out}/config.json")
    save_file({"other": torch.zeros(4)}, f"{b}/model.safetensors")
    with pytest.raises(ValueError):
        replica_soup.merge([a, b], out)


def test_replicas_share_host_memory(monkeypatch):
    import host_snapshot
    one = host_snapshot.ram_budget(files=[], host_avail_fn=lambda: 1000)
    monkeypatch.setenv("SN56_REPLICAS", "2")
    two = host_snapshot.ram_budget(files=[], host_avail_fn=lambda: 1000)
    assert two.avail == one.avail // 2


def test_dev_pass_is_refused_when_it_diverges():
    assert dev_pass.devfit_verdict([1.0, 1.1, 0.9, 1.0])[0]
    assert dev_pass.devfit_verdict([])[0]
    assert not dev_pass.devfit_verdict([1.0, float("nan")])[0]
    assert not dev_pass.devfit_verdict([1.0, 1.0, 2.0, 4.0])[0]


def test_stateful_layers_switch_packing_off(tmp_path):
    cfg = types.SimpleNamespace(to_dict=lambda: {"model_type": "x", "layer_types": ["full_attention", "linear_attention"]})
    assert lfm2_posid_conv.stateful_mixer_evidence(str(tmp_path), cfg)
    cfg = types.SimpleNamespace(to_dict=lambda: {"model_type": "gemma2", "layer_types": ["sliding_attention", "full_attention"]})
    assert not lfm2_posid_conv.stateful_mixer_evidence(str(tmp_path), cfg)
    cfg = types.SimpleNamespace(to_dict=lambda: {"model_type": "qwen2"})
    assert not lfm2_posid_conv.stateful_mixer_evidence(str(tmp_path), cfg)


def test_kl_dev_metric_is_the_scorers(tmp_path, monkeypatch):
    """eval_loss = mean over rows of the row's mean token loss + kl_coef x KL pooled over label tokens."""
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import TrainingArguments
    from transformers.modeling_outputs import CausalLMOutput
    if "utility" not in sys.modules:     # it pulls wandb in; only its log line is used here
        monkeypatch.setitem(sys.modules, "utility", types.SimpleNamespace(log_info=lambda *a, **k: None))
    from kl_trainer import KLRegularizedTrainer

    class LM(nn.Module):
        def __init__(self, seed):
            super().__init__()
            torch.manual_seed(seed)
            self.e = nn.Embedding(11, 8)
            self.h = nn.Linear(8, 11)
            self.config = types.SimpleNamespace()

        @property
        def device(self):
            return self.h.weight.device

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, labels=None):
            return CausalLMOutput(logits=self.h(self.e(input_ids)))

    rows = []
    for n, p in ((10, 2), (6, 4), (9, 1)):
        ids = torch.randint(0, 11, (n,))
        lab = ids.clone()
        lab[:p] = -100
        rows.append({"input_ids": ids, "labels": lab, "attention_mask": torch.ones(n, dtype=torch.long)})
    m, base = LM(0), LM(1)
    args = TrainingArguments(output_dir=str(tmp_path), per_device_eval_batch_size=1, report_to=[], use_cpu=True,
                             remove_unused_columns=False, prediction_loss_only=True)
    tr = KLRegularizedTrainer(model=m, args=args, eval_dataset=rows, kl_coef=0.7, base_model=base,
                              data_collator=lambda b: {k: torch.stack([x[k] for x in b]) for k in b[0]})
    got = tr.evaluate()
    ce, kl, n = [], 0.0, 0
    for r in rows:
        with torch.no_grad():
            a, b = (x(input_ids=r["input_ids"][None]).logits[0] for x in (m, base))
        ce.append(F.cross_entropy(a[:-1], r["labels"][1:], ignore_index=-100).item())
        la, lb = a.log_softmax(-1), b.log_softmax(-1)
        k = (la.exp() * (la - lb)).sum(-1)[r["labels"] != -100]
        kl, n = kl + k.sum().item(), n + k.numel()
    assert got["eval_loss"] == pytest.approx(sum(ce) / 3 + 0.7 * kl / n, rel=1e-4)


def test_row_alpha_by_length_spread(monkeypatch, tmp_path):
    import importlib, json
    if "utility" not in sys.modules:
        monkeypatch.setitem(sys.modules, "utility", types.SimpleNamespace(log_info=lambda *a, **k: None))
    import row_weighted_loss as rwl
    monkeypatch.delenv(rwl.ENV_ALPHA, raising=False)
    monkeypatch.delenv("BASELINE_STATS", raising=False)
    # completion p50 / p95 of the four replayed tasks -> the alpha that won there
    for p50, p95, want in ((197, 646, 1.0), (107, 391, 1.0), (43, 113, 0.25), (67, 89, 0.25)):
        f = tmp_path / f"b{p50}.json"
        f.write_text(json.dumps({"task_type": "instruct", "dataset": {
            "completion_length_distribution": {"p50": p50, "p95": p95}}}))
        monkeypatch.setenv("BASELINE_STATS_PATH", str(f))
        importlib.reload(rwl)
        assert rwl.row_weight_alpha() == want, (p50, p95)
    monkeypatch.delenv("BASELINE_STATS_PATH")
    importlib.reload(rwl)
    assert rwl.row_weight_alpha() == 0.25                 # no stats -> v3
    monkeypatch.setenv(rwl.ENV_ALPHA, "0.5")
    assert rwl.row_weight_alpha() == 0.5                  # env still overrides
    monkeypatch.delenv(rwl.ENV_ALPHA)
    importlib.reload(rwl)


def test_large_model_switches(monkeypatch):
    import importlib, os
    if "utility" not in sys.modules:
        monkeypatch.setitem(sys.modules, "utility", types.SimpleNamespace(log_info=lambda *a, **k: None))
    import row_weighted_loss as rwl
    importlib.reload(rwl)
    monkeypatch.setenv("SN56_LARGE_NO_REPAIR", "1")
    assert not rwl.large_model_off("SN56_LARGE_NO_REPAIR")      # size unknown (DPO/GRPO never set it)
    rwl.set_model_params(1_100_000_000)
    assert not rwl.large_model_off("SN56_LARGE_NO_REPAIR")      # small model: untouched
    importlib.reload(rwl)
    rwl.set_model_params(7_240_000_000)
    assert rwl.large_model_off("SN56_LARGE_NO_REPAIR")
    monkeypatch.delenv("SN56_LARGE_NO_REPAIR")
    import release_defaults
    assert rwl.large_model_off("SN56_LARGE_NO_REPAIR") == (release_defaults.DEFAULTS["SN56_LARGE_NO_REPAIR"] == "1")
    importlib.reload(rwl)


def _ladder(peak, fracs, secs=0.4):
    return [{"micro": m, "accum": 1, "fits": True, "secs": secs, "tok_s": peak * f} for m, f in fracs]


def test_batch_step_down_only_moves_64_plus(monkeypatch):
    import batch_policy as bp
    kw = dict(world_size=1, n_rows=22408, row_tokens=467.0, total_secs=5400.0, epochs_plan=3.0)
    r1 = _ladder(74510, [(8, 0.5), (16, 0.7), (32, 0.8818), (64, 1.0), (128, 0.99)])     # 12/07 R1 on H100 SXM
    r2 = _ladder(42920, [(8, 0.45), (16, 0.8333), (32, 1.0), (64, 0.98)])                 # 12/07 R2: best as is
    a15 = _ladder(44370, [(4, 0.64), (8, 0.8689), (16, 1.0), (32, 0.99)])                # a15b846a: best as is
    for on, want in (("1", (32, 32, 16)), ("0", (64, 32, 16))):
        monkeypatch.setenv("SN56_BATCH_STEP_DOWN", on)
        got = tuple(bp.plan_v3(t, ladder=t, **kw).micro for t in (r1, r2, a15))
        assert got == want, (on, got)


def test_large_div_repeat_only_for_large_instruct(monkeypatch):
    import importlib
    if "utility" not in sys.modules:
        monkeypatch.setitem(sys.modules, "utility", types.SimpleNamespace(log_info=lambda *a, **k: None))
    import row_weighted_loss as rwl
    importlib.reload(rwl)
    monkeypatch.setenv("SN56_LARGE_DIV_REPEAT", "1")
    assert not rwl.large_model_off("SN56_LARGE_DIV_REPEAT")     # DPO/GRPO: size never recorded
    rwl.set_model_params(7_240_000_000)
    assert rwl.large_model_off("SN56_LARGE_DIV_REPEAT")
    monkeypatch.setenv("SN56_LARGE_DIV_REPEAT", "0")
    assert not rwl.large_model_off("SN56_LARGE_DIV_REPEAT")
    importlib.reload(rwl)
