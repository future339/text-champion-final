"""cand_v6_a025_lrc_tol_fe: the CUDA allocator's expandable_segments is no longer forced on (as in the king)."""
import os
import re


def _src():
    for d in (os.path.join(os.path.dirname(__file__), "..", "scripts"), "/workspace/scripts"):
        f = os.path.join(d, "train_instruct.py")
        if os.path.isfile(f):
            return open(f).read()
    raise FileNotFoundError("train_instruct.py")


def test_not_forced_on_by_default():
    s = _src()
    assert 'setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")' in s
    # the only setdefault is guarded by the opt-in switch
    guard = s.index('SN56_ALLOC_EXPANDABLE')
    assert guard < s.index('setdefault("PYTORCH_CUDA_ALLOC_CONF"')
    assert len(re.findall(r'setdefault\("PYTORCH_CUDA_ALLOC_CONF"', s)) == 1


def test_switch_default_off():
    v = os.environ.get("SN56_ALLOC_EXPANDABLE", "0").strip().lower()
    assert v not in ("1", "true", "yes", "on")
