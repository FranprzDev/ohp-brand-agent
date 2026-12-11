import argparse, json, sys, os
import numpy as np

MODEL_ID = os.environ.get("OHP_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
DTYPE = os.environ.get("OHP_DTYPE", "float32")
QUESTION = ('SaaS landing page tagline: "{t}"\nIs this a high-quality tagline: clear, '
            'differentiated, memorable, and about value rather than just a product category? '
            'Answer Yes or No.')
REGS = [10, 100, 1000, 10000]
ART = os.path.join(os.path.dirname(__file__), "artifacts")


def load_model(model_id=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(model_id or MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(model_id or MODEL_ID, dtype=getattr(torch, DTYPE)).eval()
    return tok, model


def features(tok, model, taglines):
    import torch
    Y = tok.encode("Yes", add_special_tokens=False)[0]
    N = tok.encode("No", add_special_tokens=False)[0]
    H, Z = [], []
    for t in taglines:
        m = [{"role": "user", "content": QUESTION.format(t=t)}]
        p = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        b = tok(p, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            o = model.model(**b, output_hidden_states=True)
        h = o.hidden_states[-1][0, -1].float().numpy()
        wY = model.lm_head.weight[Y].float()
        wN = model.lm_head.weight[N].float()
        z = float(h @ (wY - wN).detach().numpy())
        H.append(h); Z.append(z)
    return np.stack(H), np.array(Z), Y, N


def ridge(H, y, reg):
    mu = H.mean(0); sd = H.std(0) + 1e-6
    C = (H - mu) / sd
    yc = y - y.mean()
    w = np.linalg.solve(C.T @ C + reg * np.eye(H.shape[1]), C.T @ yc)
    return w / sd  # edit vector v: score = h@v (+ constant), exact two-row edit


def inner_pick(H, y):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    best, sk = None, StratifiedKFold(4, shuffle=True, random_state=0)
    for reg in REGS:
        s = np.zeros(len(y))
        for a, b in sk.split(H, y):
            s[b] = H[b] @ ridge(H[a], y[a], reg)  # v already folds standardization
        auc = roc_auc_score(y, s)
        if best is None or auc > best[0]:
            best = (auc, reg)
    return best[1]


def cmd_fit(args):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    d = pd.read_json(args.data, lines=True)
    d = d[d.quality != 3].reset_index(drop=True)
    y = (d.quality >= 4).astype(int).values
    tok, model = load_model()
    H, Z, Y, N = features(tok, model, list(d.tagline))
    rk = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=1)
    base, pat = [], []
    for tr, te in rk.split(H, y):
        base.append(roc_auc_score(y[te], Z[te]))
        reg = inner_pick(H[tr], y[tr])
        pat.append(roc_auc_score(y[te], Z[te] + H[te] @ ridge(H[tr], y[tr], reg)))
    reg = inner_pick(H, y)
    w = ridge(H, y, reg)  # edit vector v
    # mechanical check: edit the two output rows, model score must equal z + h@w
    import torch
    with torch.no_grad():
        if model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
            model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
        model.lm_head.weight[Y] += torch.tensor(w / 2, dtype=getattr(torch, DTYPE))
        model.lm_head.weight[N] -= torch.tensor(w / 2, dtype=getattr(torch, DTYPE))
    _, Z2, _, _ = features(tok, model, list(d.tagline))
    ident = float(np.max(np.abs(Z2 - (Z + H @ w))))
    os.makedirs(ART, exist_ok=True)
    np.savez(os.path.join(ART, "patch.npz"), w=w, reg=reg, Y=Y, N=N, model=MODEL_ID)
    zp = Z + H @ w
    d_out = d.assign(z_base=Z, z_patched=zp)
    rb = pd.Series(Z).rank(ascending=False).values
    rp = pd.Series(zp).rank(ascending=False).values
    d_out["rank_base"], d_out["rank_patched"] = rb, rp
    good = d_out[d_out.quality >= 4].assign(moved=lambda x: x.rank_base - x.rank_patched)
    top = [{"tagline": r.tagline, "company": getattr(r, "company", ""),
            "rank_base": int(r.rank_base), "rank_patched": int(r.rank_patched)}
            for r in good.sort_values("moved", ascending=False).itertuples()][:5]
    ctx_stats = {
        "median_z_base_good": round(float(d_out[d_out.quality >= 4].z_base.median()), 2),
        "median_z_base_bad": round(float(d_out[d_out.quality <= 2].z_base.median()), 2),
        "median_z_patched_good": round(float(d_out[d_out.quality >= 4].z_patched.median()), 2),
        "median_z_patched_bad": round(float(d_out[d_out.quality <= 2].z_patched.median()), 2),
    }
    with open(os.path.join(ART, "meta.json"), "w") as fh:
        json.dump({
            "model": MODEL_ID,
            "n": int(len(y)),
            "reg": reg,
            "rows_patched": int(2 * len(w)),
            "base_auc": round(float(np.mean(base)), 3),
            "base_auc_sd": round(float(np.std(base)), 3),
            "patched_auc": round(float(np.mean(pat)), 3),
            "patched_auc_sd": round(float(np.std(pat)), 3),
            "eval": "5-fold x 4 repeats, RepeatedStratifiedKFold(5,4,random_state=1), reg by inner 4-fold CV over [10,100,1000,10000]",
            "note": "base = model Yes/No logit difference z; patched = z + h@v, the score of the edited model",
            "score_context": ctx_stats,
        }, fh, indent=1)
    out = {
        "model": MODEL_ID, "n": int(len(y)), "good": int(y.sum()), "bad": int((1 - y).sum()),
        "cv": {"base_auc": [round(float(np.mean(base)), 3), round(float(np.std(base)), 3)],
               "patched_auc": [round(float(np.mean(pat)), 3), round(float(np.std(pat)), 3)],
               "protocol": "5-fold x 4 repeats, ridge on final-layer hidden state, raw features, reg picked by inner 4-fold CV; base = model logit z, patched = z + h@v (the edited model)"},
        "final_patch": {"reg": reg, "parameters_changed": int(2 * len(w)),
                        "identity_max_error": ident,
                        "note": "two lm_head rows edited (Yes/No); patched model z matches z + h@w"},
        "good_taglines_moved_up_most": top,
        "score_context": ctx_stats,
    }
    print(json.dumps(out))


def cmd_judge(args):
    p = np.load(os.path.join(ART, "patch.npz"))
    w = p["w"]
    model_id = str(p["model"])  # a patch only means something on the model it was fitted for
    tok, model = load_model(model_id)
    H, Z, _, _ = features(tok, model, list(args.taglines))
    meta = {}
    mp = os.path.join(ART, "meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    res = [{"tagline": t, "z_base": round(float(z), 2), "z_patched": round(float(z + h @ w), 2)}
           for t, z, h in zip(args.taglines, Z, H)]
    ranked_base = sorted(res, key=lambda r: -r["z_base"])
    ranked_patched = sorted(res, key=lambda r: -r["z_patched"])
    print(json.dumps({"model": model_id, "results": res, "score_context": meta,
                      "ranking_base": [r["tagline"] for r in ranked_base],
                      "ranking_patched": [r["tagline"] for r in ranked_patched]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--data", required=True)
    j = sub.add_parser("judge"); j.add_argument("taglines", nargs="+")
    a = ap.parse_args()
    {"fit": cmd_fit, "judge": cmd_judge}[a.cmd](a)
