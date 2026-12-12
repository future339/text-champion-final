"""Generation guard for the Affine GRPO task: sample held-out prompts with vLLM the way the evaluator does and grade them.

Runs in the GRPO venv (/workspace/grpo_py, which has vLLM), one process per model, so the pipeline can compare the
original model and the candidate on the same prompts and seeds (paired) before shipping the candidate. The evaluator's
settings (G.O.D validator/evaluation/constants.py, GRPO_EVAL_*): temperature 1.0, top_p 0.95, top_k 20, thinking on,
special tokens kept, per-request seed int(sha256(f"{key}:{row}:{sample}")[:12], 16), prompts rendered with the ORIGINAL
model's tokenizer, no prefix caching, and the loop rule (a sample in which one 48-token sequence appears 10 times scores 0).
The evaluator allows 32768 new tokens; the guard defaults to 16384 (SN56_AFFINE_GUARD_MAX_TOKENS) to fit its time reserve,
so its capped rate over-counts the evaluator's.

  python affine_guard.py --model DIR --tokenizer ORIGINAL_DIR --request REQUEST.json --out OUT.json
"""
import quiet_mode  # noqa: F401  (first: quiet by default, SN56_VERBOSE=1 for logs)
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from affine_data import Grader  # noqa: E402
from affine_data import render_prompt  # noqa: E402


def servable_dir(model_dir: str, work_dir: str) -> tuple:
    """(dir to serve, extra LLM kwargs). A text-only Qwen3_5ForCausalLM checkpoint (the Affine task's model) is not in
    vLLM 0.26's registry, which routes it to the multimodal Qwen3.5 class and fails on its text config. Its weights already
    have that class's layout (model.language_model.*, lm_head), so it is served through a directory of symlinks whose
    config.json wraps the text config as Qwen3_5ForConditionalGeneration, with language_model_only (no vision tower).
    The validator's vLLM 0.31 serves the checkpoint as it is; nothing here changes the shipped files."""
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return model_dir, {}
    if cfg.get("architectures") != ["Qwen3_5ForCausalLM"]:
        return model_dir, {}
    try:
        from vllm import ModelRegistry
        if "Qwen3_5ForCausalLM" in set(ModelRegistry.get_supported_archs()):
            return model_dir, {}
    except Exception:
        pass
    from transformers import Qwen3_5Config
    text = {k: v for k, v in cfg.items() if k not in ("architectures", "transformers_version")}
    text["model_type"] = "qwen3_5_text"
    wrapped = Qwen3_5Config(text_config=text, tie_word_embeddings=cfg.get("tie_word_embeddings", False)).to_dict()
    wrapped["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    out = os.path.join(work_dir, "vllm_view_" + hashlib.sha256(os.path.abspath(model_dir).encode()).hexdigest()[:10])
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(model_dir):
        if name == "config.json":
            continue
        dst = os.path.join(out, name)
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(model_dir, name)), dst)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(wrapped, f, indent=2)
    print(f"[sn56][affine-guard] serving {model_dir} as Qwen3_5ForConditionalGeneration (language model only)", flush=True)
    return out, {"language_model_only": True}


def stop_token_ids(model_dir: str, tokenizer) -> list:
    ids = []
    try:
        with open(os.path.join(model_dir, "generation_config.json")) as f:
            eos = json.load(f).get("eos_token_id")
        ids = list(eos) if isinstance(eos, list) else ([eos] if eos is not None else [])
    except (OSError, ValueError):
        pass
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    return [int(i) for i in ids]


LOOP_NGRAM_TOKENS = 48
LOOP_REPEATS = 10


def loops(token_ids, n: int = LOOP_NGRAM_TOKENS, repeats: int = LOOP_REPEATS) -> bool:
    """The evaluator's loop rule (GRPO_EVAL_LOOP_*): some n-token sequence appears `repeats` times in the output."""
    ids = list(token_ids or ())
    if len(ids) < n * repeats:
        return False
    counts = {}
    for i in range(len(ids) - n + 1):
        key = tuple(ids[i:i + n])
        c = counts.get(key, 0) + 1
        if c >= repeats:
            return True
        counts[key] = c
    return False


def seed_for(key: str, row: int, sample: int) -> int:
    return int(hashlib.sha256(f"{key}:{row}:{sample}".encode()).hexdigest()[:12], 16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=int(os.environ.get("SN56_AFFINE_GUARD_SAMPLES", "4")))
    ap.add_argument("--max_tokens", type=int, default=int(os.environ.get("SN56_AFFINE_GUARD_MAX_TOKENS", "16384")))
    ap.add_argument("--seed_key", default="sn56-affine-guard")
    args = ap.parse_args()
    t0 = time.time()
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    with open(args.request) as f:
        req = json.load(f)["train_request"]
    with open(req["affine_guard_path"]) as f:
        rows = json.load(f)
    if not rows:
        raise SystemExit("no guard prompts")

    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm import SamplingParams

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    prompts = [render_prompt(tok, r["prompt"], req.get("system_prompt"))[1] for r in rows]
    max_len = max(len(p) for p in prompts) + args.max_tokens + 16
    serve_dir, serve_kwargs = servable_dir(args.model, os.path.dirname(os.path.abspath(args.out)))
    kwargs = dict(model=serve_dir, tokenizer=args.tokenizer, **serve_kwargs, dtype="bfloat16", max_model_len=max_len,
                  gpu_memory_utilization=float(os.environ.get("SN56_AFFINE_GUARD_GPU_UTIL", "0.88")),
                  trust_remote_code=False, enable_prefix_caching=False, seed=0)
    try:
        llm = LLM(**kwargs, limit_mm_per_prompt={"image": 0, "video": 0})
    except Exception as exc:  # older/newer engines may refuse the multimodal limit
        print(f"[sn56][affine-guard] retry without limit_mm_per_prompt: {type(exc).__name__}: {exc}", flush=True)
        llm = LLM(**kwargs)
    stops = stop_token_ids(args.tokenizer, tok)
    reqs, params = [], []
    for i, ids in enumerate(prompts):
        for j in range(args.samples):
            reqs.append({"prompt_token_ids": ids})
            params.append(SamplingParams(n=1, temperature=1.0, top_p=0.95, top_k=20, max_tokens=args.max_tokens,
                                         seed=seed_for(args.seed_key, i, j), skip_special_tokens=False,
                                         stop_token_ids=stops))
    t_gen = time.time()
    outs = llm.generate(reqs, params, use_tqdm=False)  # vLLM 0.26: the progress bar can divide by a zero elapsed time
    gen_secs = time.time() - t_gen
    grader = Grader(req["dataset_type"].get("reward_functions"), budget_seconds=600.0)
    per_prompt, capped, looped, k = [], 0, 0, 0
    for i, row in enumerate(rows):
        texts = []
        for _ in range(args.samples):
            o = outs[k].outputs[0]
            is_loop = loops(getattr(o, "token_ids", None))
            looped += int(is_loop)
            texts.append(None if is_loop else o.text)
            capped += int(getattr(o, "finish_reason", "") == "length")
            k += 1
        graded = grader.grade([t for t in texts if t is not None], row.get("answer")) if any(t is not None for t in texts) else []
        it = iter(graded)
        scores = [0.0 if t is None else next(it) for t in texts]
        per_prompt.append(sum(scores) / len(scores))
    n = len(per_prompt) * args.samples
    result = {"model": args.model, "acc": sum(per_prompt) / len(per_prompt), "capped_rate": capped / max(1, n), "loop_rate": looped / max(1, n), "max_tokens": args.max_tokens,
              "n_prompts": len(per_prompt), "samples": args.samples, "per_prompt": per_prompt,
              "grader": "task" if grader.native_ok else "boxed-equality", "gen_secs": round(gen_secs, 1),
              "secs": round(time.time() - t0, 1)}
    with open(args.out, "w") as f:
        json.dump(result, f)
    print(f"[sn56][affine-guard] {json.dumps({k: v for k, v in result.items() if k != 'per_prompt'})}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
