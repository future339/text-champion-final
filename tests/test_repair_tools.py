import json, os, random, sys, tempfile
import pytest, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, "/root/sn56-gradient/G.O.D")
import repair_tools as rt  # noqa: E402
from core.models.model_prep_models import AugmentationConfig, AugmentationScope, AugmentationType  # noqa: E402
from trainer.model_prep.augmentation import augment_model  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    from huggingface_hub import snapshot_download
    return snapshot_download("hf-internal-testing/tiny-random-LlamaForCausalLM")


def _model(tiny, aug=None, q=0.4):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(tiny)
    if aug:
        augment_model(m, AugmentationConfig(aug_type=aug, scope=AugmentationScope.ALL_LAYERS, seed=7, intensity=q))
    return m


def _loader(tiny, n=64):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny)
    rng = random.Random(0)
    rows = []
    for _ in range(n):
        k = rng.randint(8, 30)
        ids = [rng.randrange(3, 1000) for _ in range(k)]
        rows.append({"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, k, dtype=torch.long),
                     "labels": torch.tensor([[-100] * (k // 2) + ids[k // 2:]])})
    return rows, tok


def test_detect_clean_and_other_damage(tiny):
    assert rt.detect(_model(tiny)) == {}
    for aug in (AugmentationType.GAUSSIAN_NOISE, AugmentationType.WEIGHT_SCALING, AugmentationType.LAYER_REINIT):
        assert rt.detect(_model(tiny, aug, 0.3 if aug != AugmentationType.WEIGHT_SCALING else 0.7)) == {}


def test_detect_pruned(tiny):
    m = _model(tiny, AugmentationType.MAGNITUDE_PRUNING, 0.4)
    found = rt.detect(m)
    weights = [n for n, p in m.named_parameters() if not rt._skip_name(n) and p.dim() == 2 and p.numel() >= 1024]
    assert len(found) >= 0.9 * len(weights)
    p = dict(m.named_parameters())
    for k, t in found.items():
        nz = p[k][p[k] != 0].abs()
        assert float(nz.min()) == pytest.approx(t)


def test_phase_repairs_and_reapply(tiny, monkeypatch):
    monkeypatch.setattr(rt, "PHASE_FRAC", 1.0)
    monkeypatch.setattr(rt, "PHASE_STEPS", 20)
    m = _model(tiny, AugmentationType.MAGNITUDE_PRUNING, 0.4)
    found = rt.detect(m)
    before = {k: v.detach().clone() for k, v in m.named_parameters()}
    rows, _ = _loader(tiny)
    rt._REPAIRED.clear()
    rt.run_phase(m, rows, budget_secs=3600)
    assert rt.INFO["status"] == "repaired" and rt.INFO["steps"] == 20
    after = dict(m.named_parameters())
    for k, v in before.items():
        if k in found:
            mask = v == 0
            assert torch.equal(after[k][~mask], v[~mask])            # kept weights untouched
            assert float((after[k][mask] != 0).float().mean()) > 0.5  # holes filled
            assert float(after[k].abs()[mask].max()) <= found[k] + 1e-6
        else:
            assert torch.equal(after[k], v)                           # other tensors untouched
    m2 = _model(tiny, AugmentationType.MAGNITUDE_PRUNING, 0.4)
    rt.reapply(m2)
    for k in found:
        assert torch.equal(dict(m2.named_parameters())[k], after[k])
    rt._REPAIRED.clear()


def test_phase_clean_model_noop(tiny):
    m = _model(tiny)
    before = {k: v.detach().clone() for k, v in m.named_parameters()}
    rows, _ = _loader(tiny)
    rt.run_phase(m, rows, budget_secs=3600)
    assert rt.INFO["status"] == "clean_model"
    assert all(torch.equal(before[k], v) for k, v in m.named_parameters())


def test_phase_failure_restores(tiny, monkeypatch):
    monkeypatch.setattr(rt, "PHASE_FRAC", 1.0)
    m = _model(tiny, AugmentationType.MAGNITUDE_PRUNING, 0.4)
    before = {k: v.detach().clone() for k, v in m.named_parameters()}
    rows, _ = _loader(tiny)
    bad = rows[:3] + [{"input_ids": None}]
    rt.run_phase(m, bad, budget_secs=3600)
    assert rt.INFO["status"].startswith("phase_failed")
    assert all(torch.equal(before[k], v) for k, v in m.named_parameters())
    assert rt._REPAIRED == {}


def _hf_train(tiny, m, steps=6):
    from transformers import AutoTokenizer, TrainingArguments, Trainer
    from utility import MyDataset, DynamicPaddingCollator
    tok = AutoTokenizer.from_pretrained(tiny)
    tok.pad_token = tok.pad_token or tok.eos_token
    rng = random.Random(0)
    d = tempfile.mkdtemp()
    rows = []
    for _ in range(64):
        n = rng.randint(8, 30)
        ids = [rng.randrange(3, 1000) for _ in range(n)]
        rows.append({"input_ids": ids, "attention_mask": [1] * n, "labels": [-100] * (n // 2) + ids[n // 2:]})
    json.dump(rows, open(f"{d}/t.json", "w"))
    args = TrainingArguments(output_dir=f"{d}/o", max_steps=steps, per_device_train_batch_size=4, use_cpu=True,
                             report_to=[], save_strategy="no", learning_rate=1e-3, logging_steps=1, weight_decay=0.0)
    cls = rt.RepairBoostMixin and type("T", (rt.RepairBoostMixin, Trainer), {})
    t = cls(model=m, args=args, train_dataset=MyDataset(tok, f"{d}/t.json", 64), processing_class=tok,
            data_collator=DynamicPaddingCollator(pad_token_id=tok.pad_token_id, max_length=64))
    t.train()
    return t


def test_boost_moves_holes_more_and_clamps(tiny, monkeypatch):
    monkeypatch.setattr(rt, "MODE", "boost")
    monkeypatch.setattr(rt, "BOOST_STEPS", 4)
    torch.manual_seed(0)
    m_b = _model(tiny, AugmentationType.MAGNITUDE_PRUNING, 0.4)
    found = rt.detect(m_b)
    masks = {k: (v == 0).clone() for k, v in m_b.named_parameters() if k in found}
    _hf_train(tiny, m_b, steps=4)
    torch.manual_seed(0)
    m_p = _model(tiny, AugmentationType.MAGNITUDE_PRUNING, 0.4)
    monkeypatch.setattr(rt, "MODE", "phase")
    _hf_train(tiny, m_p, steps=4)
    pb, pp = dict(m_b.named_parameters()), dict(m_p.named_parameters())
    mb = sum(float(pb[k][masks[k]].abs().mean()) for k in masks)
    mp = sum(float(pp[k][masks[k]].abs().mean()) for k in masks)
    assert mb > 1.5 * mp
    for k in masks:
        assert float(pb[k][masks[k]].abs().max()) <= found[k] + 1e-6


def test_boost_acts_on_master():
    """Simulated PreciseAdamW: master copy written back into p each step."""
    p = torch.nn.Parameter(torch.tensor([[0.0, 0.5], [0.0, -0.4]]))
    master = p.detach().clone()

    class Opt:
        def __init__(self):
            self.state = {p: {"master": master}}
            self.rule = None
        def step(self):
            master.add_(0.01)
            p.data.copy_(master)

    class Tr(rt.RepairBoostMixin):
        pass

    tr = Tr()
    tr.optimizer = Opt()
    tr.state = type("S", (), {"global_step": 0})()
    tr._rb = {"w": {"p": p, "mask": p.data == 0, "t": 0.4}}
    tr._rb_wrap()
    tr.optimizer.step()
    k = rt.BOOST
    assert float(master[0, 0]) == pytest.approx(0.01 * k) and float(p.data[0, 0]) == pytest.approx(0.01 * k)
    assert float(master[0, 1]) == pytest.approx(0.51)              # kept weight: normal update only


# ------------------------------------------------------------------ R2 fix: warm-up decoupling, target stop, log
def test_warmup_factor():
    class O:
        def __init__(self, g): self.param_groups = [g]
    assert rt.warmup_factor(O({"initial_lr": 1e-3, "lr": 1e-4})) == pytest.approx(10.0)
    assert rt.warmup_factor(O({"initial_lr": 1e-3, "lr": 1e-6})) == rt.WARM_CAP
    assert rt.warmup_factor(O({"initial_lr": 1e-3, "lr": 1e-3})) == 1.0     # at/after the peak: no change
    assert rt.warmup_factor(O({"initial_lr": 1e-3, "lr": 0.0})) == 1.0
    assert rt.warmup_factor(object()) == 1.0


def test_regrowth_ratio_is_one_at_expected_size():
    t = 0.3
    p = torch.nn.Parameter(torch.tensor([[t / 3 ** 0.5, 0.9], [-t / 3 ** 0.5, 0.8]]))
    mask = torch.tensor([[True, False], [True, False]])
    assert rt.regrowth({"w": {"p": p, "mask": mask, "t": t}})["w"] == pytest.approx(1.0)


def test_tensor_stops_boosting_at_target(monkeypatch):
    monkeypatch.setattr(rt, "CHECK_EVERY", 2)
    p1 = torch.nn.Parameter(torch.tensor([[0.0, 0.5], [0.0, -0.4]]))     # grows fast: reaches the target
    p2 = torch.nn.Parameter(torch.tensor([[0.0, 0.5], [0.0, -0.4]]))
    m1, m2 = p1.detach().clone(), p2.detach().clone()

    class Opt:
        def __init__(self):
            self.state = {p1: {"master": m1}, p2: {"master": m2}}
            self.rule = None
        def step(self):
            m1.add_(0.05); p1.data.copy_(m1)
            m2.add_(1e-5); p2.data.copy_(m2)

    class Tr(rt.RepairBoostMixin):
        pass

    tr = Tr()
    tr.optimizer = Opt()
    tr.state = type("S", (), {"global_step": 0})()
    tr._rb = {"a": {"p": p1, "mask": p1.data == 0, "t": 0.4}, "b": {"p": p2, "mask": p2.data == 0, "t": 0.4}}
    tr._rb_wrap()
    rt.INFO.pop("regrowth", None)
    for s in range(2):
        tr.state.global_step = s
        tr.optimizer.step()
    assert "a" not in tr._rb and "b" in tr._rb                      # a reached t/sqrt(3) and stopped
    assert float(p1.data[0, 0]) <= 0.4 + 1e-6                        # still clamped to the cut-off
    assert rt.INFO["regrowth"][-1]["max"] >= rt.TARGET
    before = float(p1.data[0, 0])
    tr.state.global_step = 2
    tr.optimizer.step()
    assert float(p1.data[0, 0]) == pytest.approx(before + 0.05)      # a: plain update from now on
