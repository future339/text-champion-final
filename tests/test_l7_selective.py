"""L7 selective checkpointing: identical loss and gradients to no checkpointing, on several architectures."""
import os, sys
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import gc_tools as gt  # noqa: E402
gt.L7_ENABLED = True     # exercise L7 itself

SMALL = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
             num_attention_heads=4, num_key_value_heads=2)


def _build(arch):
    import transformers as tf
    torch.manual_seed(0)
    if arch == "falcon_h1":
        cfg = tf.FalconH1Config(**SMALL, head_dim=16, mamba_d_ssm=128, mamba_n_heads=8, mamba_d_head=16,
                                mamba_d_state=16, mamba_n_groups=1, mamba_chunk_size=16, mamba_d_conv=4,
                                mamba_expand=2, lm_head_multiplier=0.0390625, max_position_embeddings=256)
        return tf.FalconH1ForCausalLM(cfg)
    cfgs = {"llama": (tf.LlamaConfig, tf.LlamaForCausalLM), "qwen2": (tf.Qwen2Config, tf.Qwen2ForCausalLM),
            "qwen3": (tf.Qwen3Config, tf.Qwen3ForCausalLM), "mistral": (tf.MistralConfig, tf.MistralForCausalLM),
            "phi3": (tf.Phi3Config, tf.Phi3ForCausalLM), "gemma2": (tf.Gemma2Config, tf.Gemma2ForCausalLM),
            "granite": (tf.GraniteConfig, tf.GraniteForCausalLM)}
    C, M = cfgs[arch]
    extra = {"head_dim": 16} if arch in ("qwen3", "gemma2") else {}
    if arch == "phi3":
        extra = {"pad_token_id": 0}
    return M(C(**SMALL, **extra))


def _loss_grads(model, layout, batch):
    gt.apply(model, *layout)
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(**batch)
    out.loss.backward()
    return float(out.loss), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _batch():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(3, 250, (2, 48), generator=g)
    lab = ids.clone(); lab[:, :12] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": lab}


ARCHS = ["llama", "qwen2", "qwen3", "mistral", "phi3", "gemma2", "granite", "falcon_h1"]


@pytest.mark.parametrize("arch", ARCHS)
def test_selective_equals_no_checkpointing(arch):
    m = _build(arch)
    b = _batch()
    l_off, g_off = _loss_grads(m, ("off", 1), b)
    l_sel, g_sel = _loss_grads(m, ("selective", 1), b)
    assert l_off == l_sel
    assert g_off.keys() == g_sel.keys()
    bad = [n for n in g_off if not torch.equal(g_off[n], g_sel[n])]
    assert not bad, f"{arch}: {len(bad)} grads differ, e.g. {bad[:3]}"


def test_policy_saves_matmuls_only():
    from torch.utils.checkpoint import CheckpointPolicy
    aten = torch.ops.aten
    assert gt._sac_policy(None, aten.mm.default) == CheckpointPolicy.MUST_SAVE
    assert gt._sac_policy(None, aten.addmm.default) == CheckpointPolicy.MUST_SAVE
    assert gt._sac_policy(None, aten.silu.default) == CheckpointPolicy.PREFER_RECOMPUTE
    assert gt._sac_policy(None, aten.mul.Tensor) == CheckpointPolicy.PREFER_RECOMPUTE
    assert gt._sac_policy(None, aten.rsqrt.default) == CheckpointPolicy.PREFER_RECOMPUTE


def test_selfcheck_accepts_on_cpu_model():
    import row_weighted_loss as rwl
    m = _build("llama")
    r = gt.sac_selfcheck(m, vocab=256, pad_id=0, loss_fn=rwl.make_probe_loss_fn(0.5, 30.0), with_position_ids=False)
    assert r["ok"] and r["reason"] == "match", r


def test_reapply_and_stepdown_know_selective():
    m = _build("llama")
    gt.MODE.update(mode="selective", keep_every=1, reason="t")
    gt.reapply(m)
    assert all(l.gradient_checkpointing for l in gt._layers(m))
    assert gt.next_lighter("selective", 1, 4) == ("partial", 4)
    assert gt.next_lighter("selective", 1, 2) == ("full", 1)
    gt.MODE.update(mode="full", keep_every=1, reason="reset")
