"""L6: the chunked hidden-state loss must equal the full-logits loss exactly on a muP model."""
import os, sys
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import row_weighted_loss as rwl  # noqa: E402


def _tiny_falcon(dtype):
    from transformers import FalconH1Config, FalconH1ForCausalLM
    cfg = FalconH1Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, mamba_d_ssm=128,
                         mamba_n_heads=8, mamba_d_head=16, mamba_d_state=16, mamba_n_groups=1,
                         mamba_chunk_size=16, mamba_d_conv=4, mamba_expand=2, tie_word_embeddings=False,
                         lm_head_multiplier=0.0390625, max_position_embeddings=256)
    torch.manual_seed(0)
    m = FalconH1ForCausalLM(cfg)
    with torch.no_grad():
        m.lm_head.weight.mul_(200.0)        # large logits, so precision and the multiplier really matter
    return m.to(dtype)


def _batch():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(3, 500, (3, 40), generator=g)
    labels = ids.clone()
    labels[0, :10] = -100
    labels[1, :25] = -100
    labels[2, :5] = -100
    labels[2, 30:] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def _loss_and_grads(model, batch, mode):
    model.zero_grad(set_to_none=True)
    terms, _ = rwl.compute_row_terms(model, batch, mode, rwl.DEFAULT_CAP)
    loss = 0.5 * terms.tok_sum / terms.n_tok + 0.5 * terms.row_mean_sum / terms.row_w_sum
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), terms, grads


def test_head_scale_detected():
    m = _tiny_falcon(torch.float32)
    assert rwl._head_scale_of(m) == pytest.approx(0.0390625)


def test_probe_now_accepts_hidden_mode():
    m = _tiny_falcon(torch.float32)
    mode, diag = rwl.resolve_mode(m, _batch())
    assert mode == rwl.MODE_HIDDEN and diag["reason"] == "probe_match" and diag["head_scale"] == pytest.approx(0.0390625)


def test_probe_still_rejects_without_scale(monkeypatch):
    monkeypatch.setattr(rwl, "_head_scale_of", lambda model: None)       # the king's original behaviour
    m = _tiny_falcon(torch.float32)
    mode, diag = rwl.resolve_mode(m, _batch())
    assert mode == rwl.MODE_LOGITS and diag["reason"] == "probe_mismatch"


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.bfloat16, 1e-6)])
def test_hidden_equals_logits(dtype, tol):
    m = _tiny_falcon(dtype)
    m.train()
    b = _batch()
    l_log, t_log, g_log = _loss_and_grads(m, b, rwl.MODE_LOGITS)
    l_hid, t_hid, g_hid = _loss_and_grads(m, b, rwl.MODE_HIDDEN)
    assert torch.equal(t_log.n_tok, t_hid.n_tok)
    assert float((l_log - l_hid).abs()) <= tol * max(1.0, float(l_log.abs()))
    assert float((t_log.tok_sum - t_hid.tok_sum).abs()) <= tol * float(t_log.tok_sum.abs())
    assert float((t_log.row_mean_sum - t_hid.row_mean_sum).abs()) <= tol * float(t_log.row_mean_sum.abs())
    assert g_log.keys() == g_hid.keys()
    for n in g_log:
        a, c = g_log[n].float(), g_hid[n].float()
        assert torch.allclose(a, c, rtol=1e-3 if dtype == torch.bfloat16 else 1e-5,
                              atol=1e-6 * max(1.0, float(a.abs().max()))), n


def test_test_is_sensitive():
    """Sanity: logits are far from uniform, and bf16 really differs from fp32, so equality above is meaningful."""
    b = _batch()
    l32, _, _ = _loss_and_grads(_tiny_falcon(torch.float32).train(), b, rwl.MODE_LOGITS)
    l16, _, _ = _loss_and_grads(_tiny_falcon(torch.bfloat16).train(), b, rwl.MODE_LOGITS)
    assert abs(float(l32) - 6.238) > 0.3          # uniform logits would give log(512) = 6.238
    assert float(l32) != float(l16)
