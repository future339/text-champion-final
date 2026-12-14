"""CPU checks for the Affine GRPO path (affine_data, affine_weights, affine_pipeline, lr pin scope).

Run: python tests/test_affine.py   (or pytest tests/test_affine.py). Needs torch + safetensors; math_verify optional.
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import affine_data as ad  # noqa: E402
import affine_pipeline as ap  # noqa: E402

MATH_REWARD = r'''
def math_boxed_answer_reward(completions, extra_data=None, **kwargs):
    import json
    from math_verify import parse
    from math_verify import verify
    def final_answer(text):
        _, close, after = text.rpartition("</think>")
        return after if close else text
    def last_boxed(text):
        i = text.rfind("\\boxed{")
        if i < 0:
            return None
        depth, j = 1, i + 7
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[i:j + 1]
            j += 1
        return None
    scores = []
    for c, e in zip(completions, extra_data or [{}] * len(completions)):
        e = json.loads(e) if isinstance(e, str) else e
        b = last_boxed(final_answer(c))
        scores.append(1.0 if b and verify(parse("\\boxed{" + str(e["answer"]) + "}"), parse(b)) else 0.0)
    return scores
'''


class FakeTok:
    """Duck-typed tokenizer: MiMo-like template (generation prompt without <think>) or Qwen3-like (with it)."""

    def __init__(self, opens_think: bool):
        self.opens = opens_think
        self.chat_template = "x"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages)
        return s + "<|im_start|>assistant\n" + ("<think>\n" if self.opens else "")

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_detection():
    assert ad.is_affine_task({"field_prompt": "prompt", "field_rollouts": "rollouts"})
    assert ad.is_affine_task({"field_sft": "sft"})
    assert not ad.is_affine_task({"field_prompt": "prompt", "reward_functions": []})
    assert not ad.is_affine_task(None)


def test_answer_text_and_boxes():
    assert ad.final_answer_text("<think>a \\boxed{1}</think> so \\boxed{2}") == " so \\boxed{2}"
    assert ad.final_answer_text("no close \\boxed{3}") == "no close \\boxed{3}"
    assert ad.last_boxed("x \\boxed{\\frac{1}{2}} y") == "\\frac{1}{2}"
    assert ad.last_boxed("\\boxed{1} then \\boxed{2") == "1"
    assert ad.Grader.fallback("<think>..</think>\\boxed{ 4 }", "4") == 1.0
    assert ad.Grader.fallback("<think>\\boxed{4}</think>none", "4") == 0.0
    assert ad.Grader.fallback("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}") == 1.0


def test_render_matches_evaluator_and_normalize():
    for opens in (False, True):
        tok = FakeTok(opens)
        text, ids = ad.render_prompt(tok, "What is 2+2?", "SYS")
        assert text.startswith("<|im_start|>system\nSYS") and ids == tok.encode(text)
        out = ad.normalize_output(text, "<think>2+2=4</think>\\boxed{4}")
        if opens:
            assert out == "2+2=4</think>\\boxed{4}"  # the prompt already opened the block
        else:
            assert out == "<think>2+2=4</think>\\boxed{4}"
        bare = ad.normalize_output(text, "2+2=4</think>\\boxed{4}")
        assert bare == ("2+2=4</think>\\boxed{4}" if opens else "<think>2+2=4</think>\\boxed{4}")
    text, _ = ad.render_prompt(FakeTok(False), "q", None)
    assert "system" not in text


def _rows():
    rows = []
    for i in range(120):
        ans = str(i + 10)
        kind = i % 3

        def out(v, pad=1):
            return "<think>" + "step " * pad + f"</think>The answer is \\boxed{{{v}}}."
        rolls = [{"output": out(ans if (kind == 0 or (kind == 1 and j % 2 == 0)) else "0", pad=j + 1),
                  "reward": 1.0 if (kind == 0 or (kind == 1 and j % 2 == 0)) else 0.0} for j in range(4)]
        sft = [{"output": out(ans)}] if kind == 2 else [{"output": out("999")}]
        rows.append({"prompt": f"q{i}", "extra_data": json.dumps({"answer": ans}), "rollouts": rolls, "sft": sft})
    rows.append({"prompt": "no answer", "extra_data": "{}", "rollouts": [], "sft": []})
    return rows


DT = {"field_prompt": "prompt", "extra_column": "extra_data", "field_rollouts": "rollouts", "field_sft": "sft"}


def test_selection():
    grader = ad.Grader(None, log=lambda m: None)
    groups = ad.build_groups(_rows(), DT, grader, log=lambda m: None)
    cats = {g.prompt: g.category for g in groups}
    assert cats["q0"] == "solved" and cats["q1"] == "mixed" and cats["q2"] == "unsolved"
    train, dev, guard = ad.split_and_select(groups, log=lambda m: None)
    assert guard and dev and train
    dev_prompts = {g["prompt"] for g in guard}
    assert not dev_prompts & {t["prompt"] for t in train}, "dev prompts leak into train"
    for t in train:  # every kept trace is correct
        assert ad.Grader.fallback(t["output"], t["answer"]) == 1.0
    unsolved = [t for t in train if t["category"] == "unsolved"]
    assert unsolved and all(t["source"] == "sft" for t in unsolved)
    mixed = [t for t in train if t["category"] == "mixed"]
    by_prompt = {}
    for t in mixed:
        by_prompt.setdefault(t["prompt"], []).append(len(t["output"]))
    assert all(len(v) <= 2 for v in by_prompt.values())
    solved = [t for t in train if t["category"] == "solved"]
    core = len(train) - len(solved)
    assert len(solved) <= int(core * 0.30 / 0.70) + 1


def test_native_grader_when_math_verify_present():
    try:
        import math_verify  # noqa: F401
    except ImportError:
        return
    g = ad.Grader([{"reward_func": MATH_REWARD, "reward_weight": 1.0}], log=lambda m: None)
    assert g.native_ok
    assert g.grade(["<think>x</think>\\boxed{0.5}", "\\boxed{2}"], "\\frac{1}{2}") == [1.0, 0.0]


def test_guard_verdict():
    base = {"acc": 0.5, "capped_rate": 0.05, "per_prompt": [0.5] * 64}
    same = {"acc": 0.5, "capped_rate": 0.05, "per_prompt": [0.5] * 64}
    worse = {"acc": 0.3, "capped_rate": 0.05, "per_prompt": [0.3] * 64}
    capped = {"acc": 0.5, "capped_rate": 0.30, "per_prompt": [0.5] * 64}
    assert ap.guard_verdict(base, same)[0]
    assert not ap.guard_verdict(base, worse)[0]
    assert not ap.guard_verdict(base, capped)[0]
    assert ap.guard_verdict(None, same)[0]  # no result for the original: nothing to compare, the candidate ships
    slightly = {"acc": 0.48, "capped_rate": 0.05, "per_prompt": [0.48] * 64}
    assert not ap.guard_verdict(base, slightly)[0]  # measured worse, even inside the noise: the original ships
    tie = {"acc": 0.497, "capped_rate": 0.05, "per_prompt": [0.497] * 64}
    assert ap.guard_verdict(base, tie)[0]
    assert not ap.guard_verdict(base, None)[0]  # the candidate broke in the guard while the original ran
    assert ap.guard_verdict(None, None)[0]  # the guard itself broke: the candidate is kept


def test_given_rewards_kept_unclosed_and_unknown():
    grader = ad.Grader(None, log=lambda m: None)  # boxed equality: would call "0.5" wrong for "1/2"
    rows = [
        # The build says 1.0 for an answer boxed-equality cannot match: the build's reward is kept.
        {"prompt": "a", "extra_data": json.dumps({"answer": "1/2"}),
         "rollouts": [{"output": "<think>x</think>\\boxed{0.5}", "reward": 1.0},
                      {"output": "<think>x</think>\\boxed{3}", "reward": 0.0}], "sft": []},
        # Correct but cut off (reasoning never closed): never trained on.
        {"prompt": "b", "extra_data": json.dumps({"answer": "7"}),
         "rollouts": [{"output": "<think>so \\boxed{7} and then", "reward": 1.0},
                      {"output": "<think>x</think>\\boxed{1}", "reward": 0.0}], "sft": []},
        # No rollouts, a verified reference trace: unknown difficulty, not unsolved.
        {"prompt": "c", "extra_data": json.dumps({"answer": "5"}), "rollouts": [],
         "sft": [{"output": "<think>y</think>\\boxed{5}"}, {"output": "<think>z</think>\\boxed{5}"}]},
    ]
    groups = {g.prompt: g for g in ad.build_groups(rows, DT, grader, log=lambda m: None)}
    assert groups["a"].category == "mixed" and groups["a"].n_rollouts_correct == 1
    assert groups["c"].category == "unknown"
    assert [t.text for t in ad.pick_traces(groups["a"], 10_000)] == ["<think>x</think>\\boxed{0.5}"]
    assert ad.pick_traces(groups["b"], 10_000) == []
    assert len(ad.pick_traces(groups["c"], 10_000)) == 1


def test_end_tokens_stripped():
    text, _ = ad.render_prompt(FakeTok(False), "q", None)
    assert ad.normalize_output(text, "<think>a</think>\\boxed{1}<|im_end|>") == "<think>a</think>\\boxed{1}"
    assert ad.normalize_output(text, "<think>a</think>\\boxed{1}<|im_end|>\n<|endoftext|>") == \
        "<think>a</think>\\boxed{1}"


def test_grade_pool_matches_in_process():
    try:
        import math_verify  # noqa: F401
    except ImportError:
        return
    rfs = [{"reward_func": MATH_REWARD, "reward_weight": 1.0}]
    g = ad.Grader(rfs, log=lambda m: None)
    pairs = [("<think>x</think>\\boxed{0.5}", "\\frac{1}{2}"), ("\\boxed{2}", "3"), ("\\boxed{3}", "3")] * 7
    pool = ad.GradePool(g, rfs, processes=2, log=lambda m: None)
    try:
        assert pool.grade(pairs) == [g.grade([t], a)[0] for t, a in pairs]
    finally:
        pool.close()


def test_request_and_command_contract():
    sys.modules.setdefault("quiet_mode", type(sys)("quiet_mode"))
    ti = {"task_id": "t", "model_name": "m", "model_path": "/p", "dataset": "/d.json", "end_time": "2030-01-01 00:00:00",
          "hours_to_complete": 2.5, "dataset_type": {**DT, "system_prompt": "S"}}
    req = ap.build_request(ti, "datasets", "/out")["train_request"]
    assert req["system_prompt"] == "S" and req["max_length"] > 2048  # run_training's OOM retry halves max_length
    cmd = ap.train_command("datasets/r.json", "/out", 2, 5e-5)
    import re
    for arg, val in (("request_path", "datasets/r.json"), ("output_dir", "/out"), ("per_device_train_batch_size", "1")):
        m = re.search(rf"--{arg}(\s+)([^\s]+)(\s+|$)", cmd)  # text_trainer.extract_value_from_cmd's rule
        assert m and m.group(2) == val, (arg, cmd)
    assert "--nproc_per_node=2" in cmd


def test_weights_roundtrip():
    import torch
    from safetensors.torch import save_file
    import affine_weights as aw

    tmp = tempfile.mkdtemp()
    try:
        src, dst = os.path.join(tmp, "orig"), os.path.join(tmp, "out")
        os.makedirs(src)
        w1 = {"model.language_model.layers.0.mlp.up_proj.weight": torch.randn(8, 4).to(torch.bfloat16),
              "model.visual.blocks.0.attn.qkv.weight": torch.randn(6, 6).to(torch.bfloat16)}
        w2 = {"model.language_model.embed_tokens.weight": torch.randn(16, 4).to(torch.bfloat16),
              "lm_head.weight": torch.randn(16, 4).to(torch.bfloat16)}
        save_file(w1, os.path.join(src, "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
        save_file(w2, os.path.join(src, "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
        wm = {k: "model-00001-of-00002.safetensors" for k in w1} | {k: "model-00002-of-00002.safetensors" for k in w2}
        json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(src, aw.INDEX_FILE), "w"))
        json.dump({"architectures": ["Qwen3_5ForConditionalGeneration"]}, open(os.path.join(src, "config.json"), "w"))
        specs = aw.checkpoint_specs(src)
        assert aw.resolve_key("model.layers.0.mlp.up_proj.weight", (8, 4), specs) == \
            "model.language_model.layers.0.mlp.up_proj.weight"
        assert aw.resolve_key("model.layers.0.mlp.up_proj.weight", (4, 8), specs) is None
        A, B = torch.randn(2, 4), torch.randn(8, 2)
        adapter = os.path.join(tmp, "a.safetensors")
        aw.save_adapter(adapter, {"model.layers.0.mlp.up_proj": (A, B, 2.0)})
        aw.merge(src, adapter, dst)
        assert sorted(os.listdir(dst)) == sorted(os.listdir(src))
        assert open(os.path.join(dst, "config.json")).read() == open(os.path.join(src, "config.json")).read()
        from safetensors import safe_open
        with safe_open(os.path.join(dst, "model-00001-of-00002.safetensors"), "pt") as f:
            up = f.get_tensor("model.language_model.layers.0.mlp.up_proj.weight")
            assert up.dtype == torch.bfloat16
            want = (w1["model.language_model.layers.0.mlp.up_proj.weight"].float() + 2.0 * B @ A).to(torch.bfloat16)
            assert torch.equal(up, want)
            assert torch.equal(f.get_tensor("model.visual.blocks.0.attn.qkv.weight"),
                               w1["model.visual.blocks.0.attn.qkv.weight"])
        aw.fallback(src, dst)
        with safe_open(os.path.join(dst, "model-00002-of-00002.safetensors"), "pt") as f:
            emb = f.get_tensor("model.language_model.embed_tokens.weight").float()
            assert torch.equal(f.get_tensor("lm_head.weight"), w2["lm_head.weight"])
        orig = w2["model.language_model.embed_tokens.weight"].float()
        assert (emb - orig).abs().max() <= 0.05 * orig.abs().max()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_lr_pin_scope():
    try:
        import precise_update as pu
    except Exception:  # needs the training stack (transformers etc.)
        return
    os.environ.pop(pu.ENV_LR_PIN_MULT, None)
    assert pu.apply_lr_pin(1e-4, 1)[1] == pu.DEFAULT_LR_PIN
    assert pu.apply_lr_pin(1e-4, 2)[1] == pu.DEFAULT_LR_PIN_MULTI_GPU
    os.environ[pu.ENV_LR_PIN_MULT] = "1.2"
    try:
        assert pu.apply_lr_pin(1e-4, 2)[1] == 1.2
    finally:
        os.environ.pop(pu.ENV_LR_PIN_MULT, None)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")


def test_guard_serves_text_only_qwen35_as_conditional_generation(tmp_path):
    """vLLM 0.26 has no Qwen3_5ForCausalLM: the guard serves it through a wrapped config (weights symlinked)."""
    import json
    import affine_guard
    src = tmp_path / "m"
    src.mkdir()
    text = {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "hidden_size": 64,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "intermediate_size": 128, "vocab_size": 256, "tie_word_embeddings": False}
    (src / "config.json").write_text(json.dumps(text))
    (src / "model.safetensors").write_bytes(b"x")
    (src / "tokenizer.json").write_text("{}")
    out, kwargs = affine_guard.servable_dir(str(src), str(tmp_path))
    assert kwargs == {"language_model_only": True}
    cfg = json.loads((tmp_path / out / "config.json").read_text())
    assert cfg["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert cfg["text_config"]["hidden_size"] == 64 and cfg["text_config"]["num_hidden_layers"] == 4
    import os
    assert os.path.realpath(os.path.join(out, "model.safetensors")) == str(src / "model.safetensors")
    (src / "config.json").write_text(json.dumps({**text, "architectures": ["Qwen3ForCausalLM"]}))
    assert affine_guard.servable_dir(str(src), str(tmp_path)) == (str(src), {})


def test_trainer_loop_rule_matches_guard():
    import importlib
    os.environ.setdefault("SN56_AFFINE_FLA", "0")
    ta = importlib.import_module("train_affine")
    import affine_guard
    import random as _r
    rng = _r.Random(0)
    cases = [list(range(48)) * 10, list(range(48)) * 9 + list(range(100, 148)), [rng.randrange(50) for _ in range(3000)],
             [rng.randrange(5000) for _ in range(3000)], [7] * 600]
    for ids in cases:
        assert ta.has_loop(ids) == affine_guard.loops(ids)


def test_affine_default_ships_original_without_training(monkeypatch, tmp_path):
    import affine_pipeline as ap
    calls = []
    monkeypatch.delenv("SN56_AFFINE_TRAIN", raising=False)
    monkeypatch.setattr(ap, "_run", lambda cmd, *a, **k: calls.append(cmd) or True)
    monkeypatch.setattr(ap, "build_request", lambda *a, **k: {"train_request": {"affine": {"learning_rate": 5e-5}}})
    trained = []
    info = {"task_id": "t", "model_path": str(tmp_path / "m"), "model_name": "m",
            "end_time": "2099-01-01 00:00:00"}
    shipped = ap.run(info, str(tmp_path), str(tmp_path / "o"), str(tmp_path / "s"), 2, 1, "repo",
                     lambda *a, **k: trained.append(a))
    assert shipped is False and not trained
    assert [c[1] for c in calls] == ["affine_weights.py"] and calls[0][2] == "fallback"
