"""Probe N0: is a PROBABILITY ensemble of the members better than the WEIGHT soup on dev?

Input: a directory written by a run with SN56_SAVE_MEMBERS (dev_rows.pt + NN_<name>.pt states, bf16), and the base
model path. For every state, the per-token log-probability of the true answer token is computed on every dev row
(prompt tokens masked by labels = -100, as in training/scoring). Then, per answer (= dev row):

    loss(single model)  = mean over answer tokens of  -log p_m(token)
    loss(ensemble S)    = mean over answer tokens of  -log( mean_{m in S} p_m(token) )

averaged over answers (the test metric is the same per-answer mean). Compared against the final weight soup, also
answer by answer with the crown dead zone (0.01).

Usage: python ens_probe.py ENS_DIR BASE_MODEL_DIR [--device cuda]
"""
import argparse
import glob
import json
import math
import os
import re

import torch
from transformers import AutoModelForCausalLM

DZ = 0.01


def split_rows(rows):
    """v2: the saved dev rows are PADDED (left or right) and PACKED (several prompt+answer examples per row). The test
    scorer scores one example per forward, so: strip the pad run at either end, then cut after every answer span
    (labels != -100 -> -100 transition). Each piece is one example: its prompt and its answer."""
    out = []
    for r in rows:
        ids, lab = list(r["input_ids"]), list(r["labels"])
        n = len(ids)
        a, b = 0, n
        if n > 8 and ids[0] == ids[1] == ids[2]:
            t = ids[0]
            while a < n and ids[a] == t and lab[a] == -100:
                a += 1
        if n > 8 and ids[-1] == ids[-2] == ids[-3]:
            t = ids[-1]
            while b > a and ids[b - 1] == t and lab[b - 1] == -100:
                b -= 1
        start = a
        for j in range(a, b):
            end_of_answer = lab[j] != -100 and (j + 1 == b or lab[j + 1] == -100)
            if end_of_answer:
                out.append({"input_ids": ids[start:j + 1], "labels": lab[start:j + 1]})
                start = j + 1
    return out


def per_token_logp(model, rows, device):
    out = []
    model.eval()
    with torch.no_grad():
        for r in rows:
            ids = torch.tensor([r["input_ids"]], device=device)
            lab = torch.tensor(r["labels"], device=device)
            lg = model(input_ids=ids).logits[0, :-1].float()
            tgt = lab[1:]
            m = tgt != -100
            if not bool(m.any()):
                out.append(None)
                continue
            lp = torch.log_softmax(lg[m], dim=-1).gather(1, tgt[m].unsqueeze(1)).squeeze(1)
            out.append(lp.cpu())
    return out


def answer_losses(lps):
    return [None if x is None else float(-x.mean()) for x in lps]


def ens_losses(list_of_lps):
    n = len(list_of_lps[0])
    res = []
    for i in range(n):
        xs = [l[i] for l in list_of_lps]
        if any(x is None for x in xs):
            res.append(None)
            continue
        st = torch.stack(xs)                                   # [M, T]
        lme = torch.logsumexp(st, dim=0) - math.log(st.shape[0])
        res.append(float(-lme.mean()))
    return res


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def vs(base, cand):
    k = [i for i in range(len(base)) if base[i] is not None and cand[i] is not None]
    g = [base[i] - cand[i] for i in k]
    w = sum(x > DZ for x in g)
    l_ = sum(x < -DZ for x in g)
    return {"gap": sum(g) / len(g), "wins": w, "losses": l_, "ties": len(g) - w - l_,
            "win_rate": w / max(1, w + l_), "rel": (mean([cand[i] for i in k]) / mean([base[i] for i in k]) - 1) * 100}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ens_dir")
    ap.add_argument("base")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    packed = torch.load(os.path.join(a.ens_dir, "dev_rows.pt"))
    rows = split_rows(packed)
    print(f"dev rows {len(packed)} (padded+packed) -> {len(rows)} single examples; answer tokens median "
          f"{sorted(sum(1 for x in r['labels'] if x != -100) for r in rows)[len(rows) // 2]}", flush=True)
    files = sorted(f for f in glob.glob(os.path.join(a.ens_dir, "*.pt")) if not f.endswith("dev_rows.pt"))
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, trust_remote_code=True).to(a.device)
    names = dict(model.named_parameters())
    lps, info = {}, {}
    for f in files:
        name = re.sub(r"^\d+_", "", os.path.basename(f)[:-3])
        st = torch.load(f, map_location="cpu")
        hit = 0
        with torch.no_grad():
            for k, v in st.items():
                kk = k if k in names else (k[len("module."):] if k.startswith("module.") else k)
                if kk in names:
                    names[kk].data.copy_(v.to(names[kk].dtype))
                    hit += 1
        lps[name] = per_token_logp(model, rows, a.device)
        info[name] = {"tensors_loaded": hit, "of": len(names), "dev": mean(answer_losses(lps[name]))}
        print(f"{name:45s} loaded {hit}/{len(names)}  dev(per answer) {info[name]['dev']:.5f}", flush=True)
        del st
    ntok = [0 if r is None else len(r) for r in next(iter(lps.values()))]
    soup = answer_losses(lps["final_soup"])
    mem = [n for n in lps if n not in ("final_soup", "a0soup")]
    acc = [n for n in mem if re.search(r"_A_", n)]
    full = [n for n in mem if not n.startswith("t_branch")]
    sets = {"final weight soup": ["final_soup"],
            "prob-ens: accepted members (same set as the soup)": ["a0soup"] + acc,
            "prob-ens: all members (accepted + rejected)": ["a0soup"] + mem,
            "prob-ens: full members only (no branches)": full,
            "prob-ens: soup + all members": ["final_soup", "a0soup"] + mem,
            "prob-ens: soup + rejected members": ["final_soup"] + [n for n in mem if n not in acc]}
    res = {}
    print(f"\ndev answers: {sum(1 for x in soup if x is not None)}; members {len(mem)} (accepted {len(acc)})")
    print("| ensemble | K | dev loss | vs soup | wins | losses | ties | win rate | 1-token gap | 2-20 gap | 21+ gap |  (answer tokens + EOS)")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, S in sets.items():
        S = [s for s in S if s in lps]
        if not S:
            continue
        e = ens_losses([lps[s] for s in S]) if len(S) > 1 else answer_losses(lps[S[0]])
        v = vs(soup, e)

        def bucket(lo, hi):
            k = [i for i in range(len(soup)) if soup[i] is not None and e[i] is not None and lo <= ntok[i] <= hi]
            return f"{sum(soup[i] - e[i] for i in k) / len(k):+.4f} (n={len(k)})" if k else "-"
        print(f"| {lab} | {len(S)} | {mean(e):.5f} | {v['rel']:+.2f}% | {v['wins']} | {v['losses']} | {v['ties']} | "
              f"{v['win_rate']:.0%} | {bucket(1, 2)} | {bucket(3, 21)} | {bucket(22, 10**9)} |")
        res[lab] = {"K": len(S), "dev": mean(e), **v}
    json.dump({"info": info, "sets": res}, open(os.path.join(a.ens_dir, "probe_result_v2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
