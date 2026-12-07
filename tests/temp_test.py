"""Temperature-calibration test: fit ONE temperature T on dev (per-answer mean loss, the test metric), apply it, score test.

Logits / T is baked into the weights by scaling the final norm weight by 1/T (lm_head(norm(h) * w / T) = logits / T for a
bias-free head), so a plain forward (= score.py) sees the calibrated model. T is chosen on dev only; the test-optimal T is
printed for reference and never used.

  soup    : the final weight soup BEFORE the dev pass (probe dir final_soup.pt) -> T fitted on dev is unbiased
  shipped : the submitted model (after the dev pass, which trained on dev) -> gets the soup's T

usage: temp_test.py ENS_DIR BASE_DIR TASK_DIR SHIPPED_DIR SHIPPED_SCORE_JSON KING_SCORE_JSON OUT_DIR
"""
import glob, json, math, os, random, re, shutil, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ens_probe import split_rows  # noqa: E402

GRID = [round(0.70 + 0.02 * i, 2) for i in range(41)]           # 0.70 .. 1.50
I1 = GRID.index(1.0)
dev = os.environ.get("TT_DEVICE", "cuda")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def test_rows(task, tok, mp):   # exactly score.py
    rows = json.load(open(f"{task}/test.json")); dt = json.load(open(f"{task}/dataset_type.json"))
    seq = math.ceil(mp / 2) if mp and mp < 8192 else 4096
    out = []
    for r in rows:
        ins, inp = r.get("instruct") or "", (r.get("input") or "") if dt.get("field_input") else ""
        prompt = ((dt.get("format") or "{instruction} {input}").format(instruction=ins, input=inp) if inp
                  else (dt.get("no_input_format") or "{instruction}").format(instruction=ins))
        p = tok(prompt, add_special_tokens=True)["input_ids"]; c = tok(r["output"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        out.append(None if (len(p) + len(c) > seq or not c) else (p, c))
    return out


def grid_losses(model, examples):
    """examples: list of (ids, mask over next-token targets) or None -> per example [len(GRID)] losses (or None)."""
    out = []
    with torch.no_grad():
        for e in examples:
            if e is None:
                out.append(None); continue
            ids, m = e
            x = torch.tensor([ids], device=dev)
            lg = model(input_ids=x).logits[0, :-1].float()[m]                 # [n, V]
            y = x[0, 1:][m]
            l = torch.stack([-torch.log_softmax(lg / t, -1).gather(1, y.view(-1, 1)).squeeze(1).mean() for t in GRID])
            out.append(l.cpu())
    return out


def mean_at(L, j, idx=None):
    v = [L[i][j].item() for i in (idx if idx is not None else range(len(L))) if L[i] is not None]
    return sum(v) / len(v) if v else float("nan")


def paired(L, j, k):
    d = [L[i][k].item() - L[i][j].item() for i in range(len(L)) if L[i] is not None]   # loss(T_k) - loss(T_j)
    m = sum(d) / len(d); sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
    return m, sd / math.sqrt(len(d))


def crown(boss, ch, B=2000):
    k = [i for i in range(min(len(boss), len(ch))) if boss[i] is not None and ch[i] is not None]
    d = [boss[i] - ch[i] for i in k]; n = len(d); bm = sum(boss[i] for i in k) / n; R = random.Random(20260808)
    def stat(x):
        w = sum(v > 0.01 for v in x); l = sum(v < -0.01 for v in x); return (w / (w + l) if w + l else 0.0), sum(x) / n
    wr, mg = stat(d); ws, ms = [], []
    for _ in range(B):
        s = [d[R.randrange(n)] for _ in range(n)]; a, b = stat(s); ws.append(a); ms.append(b)
    ws.sort(); ms.sort(); wl, ml = ws[int(.01 * B)], ms[int(.01 * B)]
    return f"win {wr:.0%} LB {wl:.0%}, gap {mg:+.4f} LB {ml:+.4f} -> {'CROWN' if wl >= .55 and ml >= max(.01, .01 * bm) else 'no crown'}"


def final_norm(model):
    inner = getattr(model, "model", None) or getattr(model, "transformer", None)
    n = (getattr(inner, "norm", None) or getattr(inner, "ln_f", None)) if inner is not None else None
    if n is None or not hasattr(n, "weight"):
        raise SystemExit("no final norm found")
    return n


def main():
    ens, base, task, shipped, ship_score, king_score, out = sys.argv[1:8]
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base)
    dv = split_rows(torch.load(os.path.join(ens, "dev_rows.pt")))
    dev_ex = []
    for e in dv:
        lab = torch.tensor(e["labels"][1:]); m = lab != -100
        dev_ex.append((e["input_ids"], m.to(dev)) if bool(m.any()) else None)
    soup_f = [f for f in glob.glob(os.path.join(ens, "*.pt")) if re.sub(r"^\d+_", "", os.path.basename(f)[:-3]) == "final_soup"][0]
    res = {"grid": GRID}

    def load(path_or_state):
        mdl = AutoModelForCausalLM.from_pretrained(path_or_state if isinstance(path_or_state, str) else base, dtype=torch.bfloat16).to(dev).eval()
        if not isinstance(path_or_state, str):
            names = dict(mdl.named_parameters())
            with torch.no_grad():
                for k, v in torch.load(path_or_state[0], map_location="cpu").items():
                    if k in names: names[k].data.copy_(v.to(names[k].dtype))
        return mdl

    mp = None
    only_soup = shipped == "none"   # shipped weights deleted after scoring: soup only, crown on the calibrated soup
    for label, src in (("soup", (soup_f,)),) + ((() if only_soup else (("shipped", shipped),))):
        mdl = load(src); mp = getattr(mdl.config, "max_position_embeddings", None)
        te = test_rows(task, tok, mp)
        te_ex = [None if pc is None else (pc[0] + pc[1], torch.tensor([j >= len(pc[0]) - 1 for j in range(len(pc[0]) + len(pc[1]) - 1)], device=dev)) for pc in te]
        log(f"{label}: {len([e for e in dev_ex if e])} dev answers, {len([e for e in te_ex if e])} test answers")
        Ld, Lt = grid_losses(mdl, dev_ex), grid_losses(mdl, te_ex)
        res[label] = {"dev": [mean_at(Ld, j) for j in range(len(GRID))], "test": [mean_at(Lt, j) for j in range(len(GRID))],
                      "Lt": Lt, "ntok": [None if pc is None else len(pc[1]) for pc in te]}
        res[label]["Ld"] = Ld
        del mdl; torch.cuda.empty_cache()

    s = res["soup"]; h = s if only_soup else res["shipped"]
    js = min(range(len(GRID)), key=lambda j: s["dev"][j]); Tstar = GRID[js]
    dgain, dse = paired(s["Ld"], I1, js)
    jh = min(range(len(GRID)), key=lambda j: h["dev"][j])
    gate = (-dgain) > 2 * dse
    king = json.load(open(king_score))["per_example"]; sj = json.load(open(ship_score))
    ship1 = [None if x is None else x[I1].item() for x in h["Lt"]]
    chk = max(abs(a - b) for a, b in zip(ship1, sj["per_example"]) if a is not None and b is not None)
    if only_soup:
        print(f"\n(soup only: shipped model {sj['test_loss']:.5f} from score.json; the rows named 'shipped' below are the soup)")
    print(f"\nreproduces score.json at T=1: max |diff| {chk:.2e} (mean {sum(x for x in ship1 if x is not None) / len([x for x in ship1 if x is not None]):.5f} vs {sj['test_loss']:.5f})")
    print(f"T fitted on the soup's dev: T* = {Tstar}  (dev {s['dev'][I1]:.5f} -> {s['dev'][js]:.5f}, gain {dgain:+.5f}, paired SE {dse:.5f}, "
          f"gate 2xSE {'PASS' if gate else 'fail'});  test-optimal T (reference only): soup {GRID[min(range(len(GRID)), key=lambda j: s['test'][j])]}, "
          f"shipped {GRID[min(range(len(GRID)), key=lambda j: h['test'][j])]};  shipped's own dev-optimal T {GRID[jh]} (biased: dev pass trained on dev)")
    print("\n| model | T | test loss | vs T=1 | 1-token answers | 2-20 tokens | 21+ tokens |")
    print("|---|---|---|---|---|---|---|")
    for lab, R in (("soup (pre dev pass)", s),) + ((() if only_soup else (("shipped", h),))):
        for j in (I1, js):
            def bk(lo, hi):
                idx = [i for i, n in enumerate(R["ntok"]) if n is not None and lo <= n - 1 <= hi]   # answer tokens excl. EOS
                return f"{mean_at(R['Lt'], j, idx):.4f} (n={len(idx)})"
            print(f"| {lab} | {GRID[j]} | {R['test'][j]:.5f} | {(R['test'][j] / R['test'][I1] - 1) * 100:+.2f}% | {bk(1, 1)} | {bk(2, 20)} | {bk(21, 10 ** 9)} |")
    shipT = [None if x is None else x[js].item() for x in h["Lt"]]
    print(f"\nvs king ({sum(x for x in king if x is not None) / len([x for x in king if x is not None]):.5f}): shipped T=1: {crown(king, ship1)}")
    print(f"vs king: shipped T={Tstar}: {crown(king, shipT)}")
    # bake T into the shipped weights and re-score with score.py's exact path
    if Tstar != 1.0 and not only_soup:
        mdl = AutoModelForCausalLM.from_pretrained(shipped, dtype=torch.bfloat16)
        with torch.no_grad():
            final_norm(mdl).weight.div_(Tstar)
        d = os.path.join(out, f"shipped_T{Tstar}"); mdl.save_pretrained(d, safe_serialization=True)
        for fn in os.listdir(shipped):   # tokenizer, chat template, generation config, ...: everything but weights/config
            p = os.path.join(shipped, fn)
            if os.path.isfile(p) and not fn.endswith(".safetensors") and fn not in ("config.json", "model.safetensors.index.json"):
                shutil.copy(p, d)
        print(f"baked model saved: {d} (score it with score.py)")
    json.dump({k: v for k, v in {"Tstar": Tstar, "dev_gain": dgain, "dev_se": dse, "gate": gate, "soup_dev": s["dev"], "soup_test": s["test"],
               "shipped_dev": h["dev"], "shipped_test": h["test"], "shipped_T_per_example": shipT}.items()}, open(os.path.join(out, "temp_result.json"), "w"))


if __name__ == "__main__":
    main()
