"""Distillation test step 2: distill the weight soup toward the members' probability ensemble on TRAINING rows,
then apply the distillation dev pass (the best recipe of step 1). Control: the same with plain labels on the
training rows. Everything fixed in advance; each saved model is scored on test once (by score.py, outside).

    (A) train-distill (N_TRAIN rows, 1 epoch)  -> A_train ; + dev-pass distill -> A_full
    (B) train-labels  (same rows, same steps)  -> B_train ; + dev-pass distill -> B_full

usage: distill_train.py ENS_DIR BASE_DIR TRAIN_TOKENIZED.json DEV_TOKENIZED.json OUT_DIR
"""
import glob
import json
import math
import os
import random
import re
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM

N_TRAIN = int(os.environ.get("DT_NTRAIN", "4000"))
LR, BATCH, ALPHA, TOPK, SEED = 5.59e-6, 56, 0.8, 64, 20261128
FULL = re.compile(r"^(t_div_lr|t_div_batch|t_perturb|t_seed|t_layers)_")
LIMIT = int(os.environ.get("DT_LIMIT", "0"))
dev = "cuda"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_state(model, path):
    st = torch.load(path, map_location="cpu")
    names = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in st.items():
            if k in names:
                names[k].data.copy_(v.to(names[k].dtype))


def ex_of(rows):
    return [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows
            if any(x != -100 for x in r["labels"][1:])]


def teacher_targets(T, exs):
    out = []
    with torch.no_grad():
        for e in exs:
            ids = torch.tensor([e["input_ids"]], device=dev)
            lab = torch.tensor(e["labels"][1:], device=dev)
            mask = lab != -100
            pr = None
            for m in T:
                p = torch.softmax(m(input_ids=ids).logits[0, :-1][mask].float(), -1)
                pr = p if pr is None else pr + p
            pr /= len(T)
            v, i = pr.topk(TOPK, -1)
            out.append((v.half().cpu(), i.int().cpu()))
    return out


def train(m, exs, tg, mode, epochs, tag):
    order = []
    rng = random.Random(SEED)
    for _ in range(epochs):
        o = list(range(len(exs)))
        rng.shuffle(o)
        order += o
    n_steps = math.ceil(len(order) / BATCH)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    m.train()
    t0 = time.time()
    for s in range(n_steps):
        idx = order[s * BATCH:(s + 1) * BATCH]
        tot = 0.0
        for j in idx:
            e = exs[j]
            ids = torch.tensor([e["input_ids"]], device=dev)
            lab = torch.tensor(e["labels"][1:], device=dev)
            mask = lab != -100
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = m(input_ids=ids).logits[0, :-1][mask].float()
            lq = torch.log_softmax(lg, -1)
            hard = -lq.gather(1, lab[mask].unsqueeze(1)).squeeze(1).mean()
            if mode == "distill":
                v, i = tg[j]
                v, i = v.to(dev).float(), i.to(dev).long()
                lqk = lq.gather(1, i)
                rem_p = (1.0 - v.sum(-1)).clamp_min(0.0)
                rem_q = torch.log1p(-lqk.exp().sum(-1).clamp(max=1 - 1e-6))
                soft = (-(v * lqk).sum(-1) - rem_p * rem_q).mean()
                loss = ALPHA * soft + (1 - ALPHA) * hard
            else:
                loss = hard
            (loss / len(idx)).backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if s % 20 == 0 or s == n_steps - 1:
            log(f"{tag} step {s + 1}/{n_steps} loss {tot / len(idx):.4f}")
    log(f"{tag} trained in {time.time() - t0:.0f}s ({n_steps} steps)")
    del opt
    m.eval()


def main():
    ens, base, trn_f, dev_f, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    trn = ex_of(json.load(open(trn_f)))
    dv = ex_of(json.load(open(dev_f)))
    trn = random.Random(SEED).sample(trn, min(N_TRAIN, len(trn)))
    if LIMIT:
        trn, dv = trn[:LIMIT], dv[:LIMIT]
    files = sorted(f for f in glob.glob(os.path.join(ens, "*.pt")) if not f.endswith("dev_rows.pt"))
    nm = {f: re.sub(r"^\d+_", "", os.path.basename(f)[:-3]) for f in files}
    teach = [f for f in files if FULL.match(nm[f])]
    soup_f = [f for f in files if nm[f] == "final_soup"][0]
    log(f"train rows {len(trn)}, dev rows {len(dv)}; teacher {len(teach)} members")
    T = []
    for f in teach:
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).to(dev).eval()
        load_state(m, f)
        T.append(m)
    tg_trn = teacher_targets(T, trn)
    tg_dev = teacher_targets(T, dv)
    # how far from the labels is the teacher on train vs dev? (top-1 mass on the true token)
    def mass(exs, tg):
        hit, n = 0.0, 0
        for e, (v, i) in zip(exs, tg):
            lab = torch.tensor(e["labels"][1:])
            y = lab[lab != -100]
            hit += float((v.float() * (i.long() == y.unsqueeze(1))).sum())
            n += len(y)
        return hit / max(1, n)
    log(f"teacher prob on the true token: train {mass(trn, tg_trn):.3f}, dev {mass(dv, tg_dev):.3f}")
    del T
    torch.cuda.empty_cache()

    def save(m, name):
        d = os.path.join(out, name)
        sd = {k: v.detach().to(torch.bfloat16) for k, v in m.state_dict().items()}
        m2 = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
        m2.load_state_dict(sd, strict=False)
        m2.save_pretrained(d, safe_serialization=True)
        for fn in os.listdir(base):
            if fn.startswith(("tokenizer", "special_tokens", "chat_template", "generation_config")):
                shutil.copy(os.path.join(base, fn), d)
        del m2
        log(f"saved {d}")

    for label, mode in (("A", "distill"), ("B", "ce")):
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(dev)
        load_state(m, soup_f)
        train(m, trn, tg_trn, mode, 1, f"{label}_train[{mode}]")
        save(m, f"{label}_train")
        train(m, dv, tg_dev, "distill", 1, f"{label}_devpass[distill]")
        save(m, f"{label}_full")
        del m
        torch.cuda.empty_cache()
    log("DONE")


if __name__ == "__main__":
    main()
