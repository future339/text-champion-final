"""CPU checks for v8.4 logit calibration (logit_calib.py). Run: python tests/test_logit_calib.py"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import torch
import transformers as tf

import logit_calib as lc

torch.manual_seed(0)
x = torch.randint(1, 60, (1, 12))


def check_scale(model, want_kind):
    model.eval()
    tgt, why = lc.resolve_target(model)
    assert tgt is not None, why
    assert tgt.kind == want_kind, (tgt.kind, want_kind)
    with torch.no_grad():
        a = model(input_ids=x).logits.float()
        saved = lc.snapshot(tgt); lc.apply_scale(tgt, 0.9); b = model(input_ids=x).logits.float(); lc.restore(tgt, saved)
        c = model(input_ids=x).logits.float()
    assert torch.allclose(b, 0.9 * a, atol=1e-4, rtol=1e-4), float((b - 0.9 * a).abs().max())
    assert torch.equal(a, c), "restore failed"
    print(f"{type(model).__name__}: target {tgt.kind}/{tgt.form} {tgt.names} -> logits x0.9 exact")


small = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
             num_key_value_heads=2, max_position_embeddings=64)
check_scale(tf.LlamaForCausalLM(tf.LlamaConfig(**small, tie_word_embeddings=True)), "final_norm")
check_scale(tf.LlamaForCausalLM(tf.LlamaConfig(**small, tie_word_embeddings=False)), "lm_head")
if hasattr(tf, "Lfm2ForCausalLM"):   # v8.4: LFM2's final norm is model.embedding_norm (v6.5: tied_no_final_norm)
    cfg = tf.Lfm2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                        num_key_value_heads=2, max_position_embeddings=64, layer_types=["conv", "full_attention"],
                        tie_word_embeddings=True)
    check_scale(tf.Lfm2ForCausalLM(cfg), "final_norm")
else:
    print("Lfm2 not in this transformers: skipped")

# gate: 2x paired SE (v6.5 used 1x)
R = random.Random(1)
rows0 = [1.0 + R.gauss(0, 0.3) for _ in range(600)]
noise = [R.gauss(0, 0.05) for _ in range(600)]
mu = sum(noise) / len(noise); noise = [n - mu for n in noise]   # centred: the gain is exactly the shift
se = (sum(n * n for n in noise) / 599) ** 0.5 / 600 ** 0.5


def trial(shift):
    r = [a + n - shift for a, n in zip(rows0, noise)]
    return (sum(r) / len(r), r)


dev0 = sum(rows0) / len(rows0)
t, kept, why, *_ = lc.decide(dev0, rows0, {0.95: trial(1.5 * se)})
assert not kept and why == "within_noise", (t, kept, why)
t, kept, why, *_ = lc.decide(dev0, rows0, {0.95: trial(3.0 * se)})
assert kept and t == 0.95, (t, kept, why)
os.environ["SN56_LOGIT_CALIB_SE"] = "1"
t, kept, why, *_ = lc.decide(dev0, rows0, {0.95: trial(1.5 * se)})
assert kept, "1x SE gate should keep a 1.5 SE gain"
del os.environ["SN56_LOGIT_CALIB_SE"]
print(f"gate: 1.5 SE gain rejected, 3 SE kept (SE {se:.5f}, mult {lc.se_mult()}); grid {lc.GRID}; enabled={lc.enabled()}")
assert lc.enabled(), "v8.4 default should be on"
print("ALL OK logit_calib")
