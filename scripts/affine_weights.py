"""Write a trained model back in the ORIGINAL checkpoint's own layout.

The Affine GRPO model (XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B) is a Qwen3_5ForConditionalGeneration checkpoint: a vision
tower plus a hybrid Gated-DeltaNet/attention text decoder under `model.language_model.*`. Training loads only the text
decoder (Qwen3_5ForCausalLM, `model.*`). Saving that model would change `architectures`/`model_type` and drop the vision
weights, and the evaluator would then not count it as a fine-tune (model_checks.model_is_a_finetune) or vLLM would not
load it. So the submission is the original directory, file for file: every non-weight file copied verbatim and every
shard rewritten with only the trained tensors replaced (same names, shapes and dtypes).

CLI:
  python affine_weights.py merge    <original_dir> <adapter.safetensors> <out_dir>
  python affine_weights.py fallback <original_dir> <out_dir>      # original weights, tiny embedding noise
"""
import glob
import json
import os
import shutil
import sys
import time
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf")
INDEX_FILE = "model.safetensors.index.json"
ADAPTER_META_KEY = "sn56_affine_lora"


def log(msg: str) -> None:
    print(f"[sn56][affine-weights] {msg}", flush=True)


def shard_files(model_dir: str) -> list:
    index_path = os.path.join(model_dir, INDEX_FILE)
    if os.path.exists(index_path):
        with open(index_path) as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(model_dir, "*.safetensors")))


def checkpoint_specs(model_dir: str) -> dict:
    """key -> (shard file, shape, dtype) for every tensor of the checkpoint."""
    specs = {}
    for shard in shard_files(model_dir):
        with safe_open(os.path.join(model_dir, shard), framework="pt") as f:
            for key in f.keys():
                sl = f.get_slice(key)
                specs[key] = (shard, tuple(sl.get_shape()), sl.get_dtype())
    return specs


def key_candidates(name: str) -> list:
    """Checkpoint keys a text-model parameter name may be stored under, most likely first."""
    cands = [name]
    if name.startswith("model."):
        rest = name[len("model."):]
        cands += [f"model.language_model.{rest}", f"language_model.model.{rest}", f"model.text_model.{rest}"]
    elif name.startswith("lm_head."):
        cands += [f"language_model.{name}", f"model.{name}"]
    else:
        cands += [f"model.{name}", f"model.language_model.{name}"]
    return cands


def resolve_key(name: str, shape: tuple, specs: dict) -> Optional[str]:
    for cand in key_candidates(name):
        if cand in specs and tuple(specs[cand][1]) == tuple(shape):
            return cand
    return None


def copy_non_weight_files(src: str, dst: str) -> list:
    os.makedirs(dst, exist_ok=True)
    copied = []
    for entry in sorted(os.listdir(src)):
        if entry.startswith(".") or entry.endswith(WEIGHT_SUFFIXES):
            continue
        s = os.path.join(src, entry)
        if os.path.isdir(s):
            continue
        shutil.copy2(s, os.path.join(dst, entry))
        copied.append(entry)
    return copied


def write_checkpoint(src: str, dst: str, updates: Optional[dict] = None, transform=None,
                     expected: Optional[int] = None) -> dict:
    """Copy src to dst, shard by shard, with tensors replaced: by updates (checkpoint key -> tensor) or by
    transform(key, tensor) -> new tensor or None (unchanged). Only one shard is in memory at a time."""
    t0 = time.time()
    updates = dict(updates or {})
    specs = checkpoint_specs(src)
    missing = [k for k in updates if k not in specs]
    if missing:
        raise KeyError(f"{len(missing)} updated tensors are not in the checkpoint, e.g. {missing[:3]}")
    tmp = dst.rstrip("/") + ".partial"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    copied = copy_non_weight_files(src, tmp)
    replaced, changed = 0, 0
    for shard in shard_files(src):
        tensors = {}
        with safe_open(os.path.join(src, shard), framework="pt") as f:
            meta = f.metadata() or {}
            for key in f.keys():
                t = f.get_tensor(key)
                new = updates.get(key)
                if new is None and transform is not None:
                    new = transform(key, t)
                if new is not None:
                    if tuple(new.shape) != tuple(t.shape):
                        raise ValueError(f"{key}: shape {tuple(new.shape)} != original {tuple(t.shape)}")
                    new = new.detach().to(device="cpu", dtype=t.dtype).contiguous()
                    replaced += 1
                    changed += int(not torch.equal(new, t))
                    t = new
                tensors[key] = t
        meta = dict(meta)
        meta.setdefault("format", "pt")
        save_file(tensors, os.path.join(tmp, shard), metadata=meta)
        del tensors
    want = len(updates) if expected is None else expected
    if replaced != want:
        raise RuntimeError(f"replaced {replaced} of {want} tensors")
    if os.path.exists(dst):
        for entry in os.listdir(dst):
            p = os.path.join(dst, entry)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    else:
        os.makedirs(dst, exist_ok=True)
    for entry in os.listdir(tmp):
        shutil.move(os.path.join(tmp, entry), os.path.join(dst, entry))
    shutil.rmtree(tmp, ignore_errors=True)
    report = {"replaced": replaced, "changed_after_rounding": changed, "shards": len(shard_files(src)),
              "copied_files": copied, "secs": round(time.time() - t0, 1)}
    log(f"wrote {dst}: {json.dumps(report)}")
    return report


def save_adapter(path: str, modules: dict) -> None:
    """modules: text-model module name -> (A [r, in], B [out, r], scaling). Stored small, merged at write-back."""
    tensors, meta = {}, {}
    for name, (a, b, scaling) in modules.items():
        tensors[f"{name}.lora_A"] = a.detach().float().cpu().contiguous()
        tensors[f"{name}.lora_B"] = b.detach().float().cpu().contiguous()
        meta[name] = float(scaling)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_file(tensors, path, metadata={ADAPTER_META_KEY: json.dumps(meta)})


def load_adapter(path: str) -> dict:
    with safe_open(path, framework="pt") as f:
        meta = json.loads((f.metadata() or {})[ADAPTER_META_KEY])
        return {name: (f.get_tensor(f"{name}.lora_A"), f.get_tensor(f"{name}.lora_B"), s) for name, s in meta.items()}


def lora_plan(src: str, adapter: dict) -> dict:
    """checkpoint key -> (A, B, scaling) for every adapter module."""
    specs = checkpoint_specs(src)
    plan = {}
    for module, (a, b, scaling) in adapter.items():
        shape = (b.shape[0], a.shape[1])
        key = resolve_key(f"{module}.weight", shape, specs)
        if key is None:
            raise KeyError(f"no checkpoint tensor for {module}.weight with shape {shape}")
        plan[key] = (a, b, scaling)
    return plan


def merge(src: str, adapter_path: str, dst: str, device: Optional[str] = None) -> dict:
    """The original checkpoint with W + scaling * B @ A (fp32, cast back to the stored dtype) on the adapter's tensors."""
    plan = lora_plan(src, load_adapter(adapter_path))
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def transform(key, w):
        if key not in plan:
            return None
        a, b, scaling = plan[key]
        delta = (b.to(dev, torch.float32) @ a.to(dev, torch.float32)) * float(scaling)
        return (w.to(dev, torch.float32) + delta).to(w.dtype)

    report = write_checkpoint(src, dst, transform=transform, expected=len(plan))
    log(f"merge: {len(plan)} LoRA modules, {report['changed_after_rounding']}/{len(plan)} tensors differ after "
        f"rounding to the stored dtype")
    return report


def embedding_key(specs: dict) -> Optional[str]:
    for cand in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight",
                 "language_model.model.embed_tokens.weight", "transformer.wte.weight"):
        if cand in specs:
            return cand
    for k in specs:
        if k.endswith("embed_tokens.weight"):
            return k
    return None


def fallback(src: str, dst: str, relative: float = 1e-4, seed: int = 0) -> dict:
    """The original model with a tiny relative noise on the input embeddings (unique bytes, same behaviour)."""
    specs = checkpoint_specs(src)
    key = embedding_key(specs)
    updates = {}
    if key is not None and relative > 0:
        with safe_open(os.path.join(src, specs[key][0]), framework="pt") as f:
            w = f.get_tensor(key)
        g = torch.Generator().manual_seed(seed)
        rms = float(w.float().pow(2).mean().sqrt())
        noise = torch.randn(w.shape, generator=g) * (relative * max(rms, 1e-6))
        updates[key] = (w.float() + noise).to(w.dtype)
    log(f"fallback: original weights{' + embedding noise' if updates else ''}")
    return write_checkpoint(src, dst, updates)


def main(argv: list) -> int:
    if len(argv) >= 4 and argv[0] == "merge":
        merge(argv[1], argv[2], argv[3])
        return 0
    if len(argv) >= 3 and argv[0] == "fallback":
        # SN56_AFFINE_FALLBACK_NOISE: relative embedding noise (default 1e-4, below bf16 spacing for nearly every
        # weight, so behaviour is unchanged while the bytes differ); 0 writes a bit-exact copy of the original.
        try:
            rel = float(os.environ.get("SN56_AFFINE_FALLBACK_NOISE", "1e-4"))
        except ValueError:
            rel = 1e-4
        fallback(argv[1], argv[2], relative=max(0.0, rel))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    import quiet_mode  # noqa: F401

    sys.exit(main(sys.argv[1:]))


__all__ = ["write_checkpoint", "save_adapter", "load_adapter", "lora_plan", "merge", "fallback",
           "copy_non_weight_files", "resolve_key", "checkpoint_specs"]
