"""dpo_scale: the update scale is fitted on validator-style per-pair DPO losses and only kept when it beats alpha = 1.

Runs on CPU with a tiny random Llama and a byte-level BPE tokenizer trained on the fly (no downloads). Needs torch,
transformers, peft and trl; skipped where they are missing."""
import math
import os
import sys
import tempfile
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
import dpo_scale  # noqa: E402


def _import_dev_pass():
    """dev_pass imports bitsandbytes (unused on these paths): stub it for that import only, so peft still sees it
    as missing."""
    if "dev_pass" in sys.modules or "bitsandbytes" in sys.modules:
        return
    bnb, bnbf = types.ModuleType("bitsandbytes"), types.ModuleType("bitsandbytes.functional")
    bnb.__path__, bnb.functional = [], bnbf
    sys.modules["bitsandbytes"], sys.modules["bitsandbytes.functional"] = bnb, bnbf
    try:
        import dev_pass  # noqa: F401
    finally:
        del sys.modules["bitsandbytes"], sys.modules["bitsandbytes.functional"]


_import_dev_pass()

PAIRS = [
    ("Translate to French: the cat sleeps.", " Le chat dort.", " Le chien court vite."),
    ("What is two plus two?", " Four.", " Five, maybe six."),
    ("Name a primary colour.", " Red.", " Purple and also green."),
    ("Is water wet?", " Yes, water makes things wet.", " No."),
    ("Say hello politely.", " Hello, nice to meet you.", " Go away."),
    ("Capital of Japan?", " Tokyo.", " Osaka, I think, or Kyoto."),
    ("Spell cat.", " C-A-T.", " K-A-T."),
    ("Count to three.", " One, two, three.", " One, three, two."),
]


@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=400, special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t.train_from_iterator([p + c + r for p, c, r in PAIRS] * 20, tr)
    t.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", t.token_to_id("<s>"))])
    return transformers.PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>",
                                                pad_token="<pad>", unk_token="<unk>")


def _model(tok, seed):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                                   bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                                   pad_token_id=tok.pad_token_id)
    return transformers.LlamaForCausalLM(cfg).eval()


@pytest.fixture()
def ref_and_policy(tok):
    ref = _model(tok, 0)
    pol = _model(tok, 0)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in pol.parameters():
            p.add_(0.5 * torch.randn_like(p) * p.detach().abs().mean().clamp_min(1e-3))
    return ref, pol


def _register():
    dpo_scale.register_dev([{"prompt": p, "chosen": c, "rejected": r} for p, c, r in PAIRS])


def _validator_completion_logprob(model, prompt_ids, completion_ids, max_length):
    """validator.evaluation.evaluators.dpo._completion_logprob, verbatim apart from the device."""
    import torch.nn.functional as F
    keep_prompt = max(0, max_length - len(completion_ids))
    prompt_ids = prompt_ids[len(prompt_ids) - keep_prompt:] if keep_prompt else []
    ids = (prompt_ids + completion_ids)[:max_length]
    prompt_len = len(prompt_ids)
    if len(ids) <= prompt_len:
        return None
    input_ids = torch.tensor([ids])
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits.float()
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets = input_ids[:, 1:]
    token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_log_probs[0, max(prompt_len - 1, 0):].sum().item()


def test_pair_loss_is_ln2_at_zero_margin_and_falls_with_the_margin():
    assert abs(dpo_scale.pair_loss(-5.0, -7.0, -5.0, -7.0) - math.log(2.0)) < 1e-12
    assert dpo_scale.pair_loss(-4.0, -9.0, -5.0, -7.0) < math.log(2.0)          # chosen up, rejected down
    assert dpo_scale.pair_loss(-6.0, -6.0, -5.0, -7.0) > math.log(2.0)
    assert math.isnan(dpo_scale.pair_loss(None, -1.0, -1.0, -1.0))
    big = dpo_scale.pair_loss(0.0, 0.0, 0.0, -1e4)                               # stable far out
    assert math.isfinite(big) and abs(big - 1e3) < 1e-6


def test_tokenization_and_logprob_match_the_validator(tok, ref_and_policy):
    _, pol = ref_and_policy
    for p, c, r in PAIRS:
        pi, ci, ri = dpo_scale.pair_ids(tok, p, c, r)
        assert ci[-1] == tok.eos_token_id and pi[0] == tok.bos_token_id
        for comp in (ci, ri):
            for max_len in (128, len(comp) + 2, len(comp)):
                got = dpo_scale.completion_logp(pol, pi, comp, max_len, "cpu")
                want = _validator_completion_logprob(pol, pi, comp, max_len)
                assert (got is None) == (want is None)
                if got is not None:
                    assert abs(got - want) < 1e-4 * max(1.0, abs(want))


def test_full_finetune_scaler_interpolates_and_restores(ref_and_policy):
    ref, pol = ref_and_policy
    trained = {n: p.detach().clone() for n, p in pol.named_parameters()}
    base = dict(ref.named_parameters())
    s = dpo_scale.Scaler(pol, ref_model=ref)
    s.apply(0.0)
    assert all(torch.allclose(p, base[n], atol=1e-6) for n, p in pol.named_parameters())
    s.apply(0.5)
    n0, p0 = next(iter(pol.named_parameters()))
    assert torch.allclose(p0, 0.5 * (base[n0] + trained[n0]), atol=1e-5)
    s.apply(1.0)
    assert all(torch.equal(p, trained[n]) for n, p in pol.named_parameters())


def test_lora_scaler_scales_the_adapter_and_alpha0_is_the_base(tok):
    peft = pytest.importorskip("peft")
    base = _model(tok, 0)
    m = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear"))
    torch.manual_seed(2)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn_like(p) * 0.3)
    x = torch.tensor([tok("hello there")["input_ids"]])
    with torch.no_grad():
        with m.disable_adapter():
            out_base = m(input_ids=x).logits
        out_trained = m(input_ids=x).logits
    s = dpo_scale.Scaler(m)
    assert s.peft and all("lora_B" in n for n, _ in s.params)
    s.apply(0.0)
    with torch.no_grad():
        assert torch.allclose(m(input_ids=x).logits, out_base, atol=1e-5)
    s.apply(1.0)
    with torch.no_grad():
        assert torch.equal(m(input_ids=x).logits, out_trained)


def test_search_follows_the_improving_side_and_refines():
    calls = []

    def ev(a):
        calls.append(a)
        return (a - 0.5) ** 2 + 1.0, {0: (a - 0.5) ** 2 + 1.0}

    res = dpo_scale.search(ev, lambda: True)
    best = min(res, key=lambda a: res[a][0])
    assert calls[:3] == [1.0, 0.8, 1.25] and 0.6 in res and 0.45 in res
    assert abs(best - 0.5) < 0.06 and len(calls) <= dpo_scale.MAX_EVALS
    assert dpo_scale.search(ev, lambda: False).keys() == {1.0}                 # no budget: alpha = 1 only


def test_decide_needs_a_gain_beyond_noise():
    rows1 = {i: 0.60 + 0.01 * (i % 3) for i in range(200)}
    better = {i: v - 0.05 for i, v in rows1.items()}
    mean = lambda r: sum(r.values()) / len(r)                                    # noqa: E731
    a, kept, reason, *_ = dpo_scale.decide({1.0: (mean(rows1), rows1), 0.6: (mean(better), better)})
    assert kept and a == 0.6 and reason == "improves"
    tiny = {i: v - 1e-4 for i, v in rows1.items()}                               # below the 0.2% floor
    a, kept, reason, *_ = dpo_scale.decide({1.0: (mean(rows1), rows1), 0.9: (mean(tiny), tiny)})
    assert not kept and a == 1.0 and reason == "within_noise"
    noisy = {i: v + (0.3 if i % 2 else -0.31) for i, v in rows1.items()}         # mean gain 0.005, se ~0.02
    a, kept, *_ = dpo_scale.decide({1.0: (mean(rows1), rows1), 1.5: (mean(noisy), noisy)})
    assert not kept and a == 1.0
    assert dpo_scale.pair_win_rate(rows1, better) == 1.0


def _submission(model, tok):
    d = tempfile.mkdtemp()
    model.save_pretrained(d, safe_serialization=True)
    tok.save_pretrained(d)
    with open(os.path.join(d, "loss.txt"), "w") as f:
        f.write("10,0.5\n")
    return d


def test_fit_and_ship_writes_the_scaled_model(tok, ref_and_policy):
    from safetensors.torch import load_file
    ref, pol = ref_and_policy
    _register()
    sub = _submission(pol, tok)
    log = []
    rec = dpo_scale.fit_and_ship(pol, ref_model=ref, tokenizer=tok, submission_dir=sub, log=log.append)
    assert rec["ran"], rec
    dev = {float(k): v for k, v in rec["dev"].items()}
    assert rec["alpha"] in dev and dev[rec["alpha"]] == min(dev.values()) or not rec["kept"]
    if rec["kept"]:
        assert rec["saved"] and os.path.exists(os.path.join(sub, "loss.txt"))     # non-weight files kept
        saved = load_file(os.path.join(sub, "model.safetensors"))
        live = {n: p for n, p in pol.state_dict().items()}
        assert all(torch.equal(saved[k], live[k]) for k in saved if k in live)
    assert any("escolhido alpha" in line for line in log)


def test_a_wrongly_trained_model_is_scaled_down_and_shipped(tok):
    """Train on swapped pairs: every dev pair is ranked wrongly and confidently, so a smaller alpha must win clearly,
    and the submission must then hold exactly the scaled weights."""
    trl = pytest.importorskip("trl")
    from datasets import Dataset
    from safetensors.torch import load_file
    ref, pol = _model(tok, 0), _model(tok, 0)
    swapped = Dataset.from_list([{"prompt": p, "chosen": r, "rejected": c} for p, c, r in PAIRS])
    args = trl.DPOConfig(output_dir=tempfile.mkdtemp(), per_device_train_batch_size=4, num_train_epochs=15,
                         learning_rate=5e-3, report_to="none", bf16=False, use_cpu=True, beta=0.1, max_length=None,
                         logging_steps=100, save_strategy="no")
    trl.DPOTrainer(model=pol, ref_model=ref, args=args, train_dataset=swapped, processing_class=tok).train()
    _register()
    sub = _submission(pol, tok)
    rec = dpo_scale.fit_and_ship(pol, ref_model=ref, tokenizer=tok, submission_dir=sub, log=lambda m: None)
    assert rec["kept"] and rec["alpha"] < 1.0 and rec["saved"], rec
    dev = {float(k): v for k, v in rec["dev"].items()}
    assert dev[rec["alpha"]] == min(dev.values()) and dev[1.0] > math.log(2.0)
    saved = load_file(os.path.join(sub, "model.safetensors"))
    live = pol.state_dict()
    assert all(torch.equal(saved[k], live[k]) for k in saved if k in live)
    assert os.path.exists(os.path.join(sub, "loss.txt"))


def test_alpha_zero_scores_every_pair_at_ln2(tok, ref_and_policy):
    ref, pol = ref_and_policy
    s = dpo_scale.Scaler(pol, ref_model=ref)
    s.apply(0.0)
    for p, c, r in PAIRS:
        pi, ci, ri = dpo_scale.pair_ids(tok, p, c, r)
        lp = [dpo_scale.completion_logp(m, pi, x, 128, "cpu") for m in (pol, ref) for x in (ci, ri)]
        assert abs(dpo_scale.pair_loss(lp[0], lp[1], lp[2], lp[3]) - math.log(2.0)) < 1e-4
    s.apply(1.0)


def test_skips_without_ownership_or_time(tok, ref_and_policy):
    ref, pol = ref_and_policy
    _register()
    before = {n: p.detach().clone() for n, p in pol.named_parameters()}
    rec = dpo_scale.fit_and_ship(pol, ref_model=ref, tokenizer=tok, may_write=lambda: False)
    assert rec["reason"] == "submission_not_ours" and not rec["ran"]
    rec = dpo_scale.fit_and_ship(pol, ref_model=ref, tokenizer=tok, end_time="2000-01-01 00:00:00")
    assert not rec["kept"] and rec["alpha"] == 1.0
    assert all(torch.equal(p, before[n]) for n, p in pol.named_parameters())
    rec = dpo_scale.fit_and_ship(pol, ref_model=None, tokenizer=tok)              # full fine-tune needs the base
    assert rec["reason"].startswith("no_scaler") and not rec["ran"]


def test_switch_off(monkeypatch, tok, ref_and_policy):
    ref, pol = ref_and_policy
    _register()
    monkeypatch.setenv("SN56_DPO_SCALE", "0")
    assert not dpo_scale.registered()
    assert dpo_scale.fit_and_ship(pol, ref_model=ref, tokenizer=tok) is None


def test_reserve_estimates():
    assert dpo_scale.estimate_secs(400, 1, None) == 180.0
    e1, e4 = dpo_scale.estimate_secs(400, 1, 0.05), dpo_scale.estimate_secs(400, 4, 0.05)
    assert e1 > e4 > 30.0

    class Tail:
        reserve = 100.0

        def model_copy(self, update):
            t = Tail()
            t.reserve = update["reserve"]
            return t
    _register()
    assert dpo_scale.price_tail(Tail(), 10.0, 5.0).reserve == 100.0 + (1 + dpo_scale.MAX_EVALS) * 7.5 + 5.0
    assert dpo_scale.price_tail(Tail(), None, 5.0).reserve == 100.0


def test_mean_matches_trl_dpo_eval_loss(tok, ref_and_policy):
    """The validator asserts its per-pair vector against TRL's eval_loss; ours must agree with TRL the same way."""
    trl = pytest.importorskip("trl")
    from datasets import Dataset
    ref, pol = ref_and_policy
    ds = Dataset.from_list([{"prompt": p, "chosen": c, "rejected": r} for p, c, r in PAIRS])
    args = trl.DPOConfig(output_dir=tempfile.mkdtemp(), per_device_eval_batch_size=1, report_to="none", bf16=False,
                         use_cpu=True, beta=0.1, max_length=None)
    trainer = trl.DPOTrainer(model=pol, ref_model=ref, args=args, train_dataset=ds, eval_dataset=ds,
                             processing_class=tok)
    want = trainer.evaluate()["eval_loss"]
    losses = []
    for p, c, r in PAIRS:
        pi, ci, ri = dpo_scale.pair_ids(tok, p, c, r)
        lp = [dpo_scale.completion_logp(m, pi, x, 128, "cpu") for m in (pol, ref) for x in (ci, ri)]
        losses.append(dpo_scale.pair_loss(*lp))
    got = sum(losses) / len(losses)
    assert math.isclose(got, want, rel_tol=5e-3, abs_tol=1e-3), (got, want)
