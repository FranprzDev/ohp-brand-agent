import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ohp_worker as W

REASON_RULES = {
    "hype": ["hype", "revolutionary", "unbelievable", "increible", "game changer", "best ever", "insane"],
    "generic": ["generic", "category", "says nothing", "could be anyone", "buzzword", "platform", "solution"],
    "jargon": ["jargon", "acronym", "ai-native", "agentic", "llm", "mlops"],
    "vague": ["vague", "unclear", "no benefit", "empty", "corporate"],
}
HUMAN_WEIGHT = 30.0
REG_GRID = (1, 10, 100, 1000)


def ridge_weighted(H, y, reg, sw):
    mu = (H * sw[:, None]).sum(0) / sw.sum()
    C = H - mu
    sd = np.sqrt((sw[:, None] * C ** 2).sum(0) / sw.sum()) + 1e-6
    Cn = C / sd
    ybar = float((y * sw).sum() / sw.sum())
    A = Cn.T @ (Cn * sw[:, None]) + reg * np.eye(H.shape[1])
    v = np.linalg.solve(A, Cn.T @ ((y - ybar) * sw))
    return v / sd


def reason_rule(reason, tagline):
    r = (reason or "").strip().lower()
    if not r:
        return "no_reason"
    for rule, words in REASON_RULES.items():
        if any(w in r for w in words):
            return rule
    return "long" if len(tagline.split()) > 10 else "other"


def labels_from_feedback(feedback, candidates):
    by_text = {c["tagline"]: c for c in candidates}
    labels, issues = [], []
    for fb in feedback:
        t = (fb.get("tagline") or "").strip()
        verdict = (fb.get("verdict") or "").strip().lower()
        if t not in by_text:
            issues.append({"issue": "unknown_tagline", "tagline": t})
            continue
        if verdict not in ("reject", "accept"):
            issues.append({"issue": "no_verdict", "tagline": t})
            continue
        rule = reason_rule(fb.get("reason"), t)
        if verdict == "reject" and rule == "no_reason":
            issues.append({"issue": "rejected_without_reason", "tagline": t,
                           "question": "What is wrong with it: hype, a generic category label, jargon, or no clear benefit?"})
        labels.append({"tagline": t, "y": 0 if verdict == "reject" else 1, "rule": rule,
                       "reason": (fb.get("reason") or "").strip()})
    if labels and all(l["y"] == 0 for l in labels):
        kept = [c for c in candidates if c["tagline"] not in {l["tagline"] for l in labels}]
        if kept:
            best = max(kept, key=lambda c: c["z_patched"])
            labels.append({"tagline": best["tagline"], "y": 1, "rule": "contrastive",
                           "reason": "kept, ranked highest of the ones not rejected"})
    return labels, issues


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(sum(1 for a in pos for b in neg if a > b) + 0.5 * sum(1 for a in pos for b in neg if a == b)) / (len(pos) * len(neg))


def pick_reg(H, y, sw, human_idx):
    best = None
    for reg in REG_GRID:
        loo = []
        for i in human_idx:
            m = np.ones(len(y), bool)
            m[i] = False
            loo.append(float(H[i] @ ridge_weighted(H[m], y[m], reg, sw[m])))
        a = auc([y[i] for i in human_idx], np.array(loo))
        if a is not None and (best is None or a > best[0]):
            best = (a, reg)
    return (best[1] if best else 100), (best[0] if best else None)


def base_cv(Hb, yb):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    sk = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = np.zeros(len(yb))
    for tr, te in sk.split(Hb, yb):
        reg = W.inner_pick(Hb[tr], yb[tr])
        scores[te] = Hb[te] @ ridge_weighted(Hb[tr], yb[tr], reg, np.ones(len(tr)))
    return round(float(roc_auc_score(yb, scores)), 3)


def decide(n_reject, n_accept, gain):
    if n_reject + n_accept < 2:
        return {"action": "ask", "question": "Reject at least two candidates, or reject one and keep one, so I have both sides."}
    if n_accept == 0 or n_reject == 0:
        return {"action": "ask", "question": "I only have one side. Which of the rest is acceptable to you?"}
    if gain is None or gain <= 0.01:
        return {"action": "stop", "reason": "the human labels are already ordered correctly, or the refit moved nothing"}
    return {"action": "continue", "next": "show the new order and ask for the next round"}


def score_pool(tok, model, taglines, w=None):
    H, Z, Y, N = W.features(tok, model, taglines)
    z = Z + (H @ w if w is not None else 0.0)
    return H, Z, z, Y, N


def load_state(path):
    with open(path) as fh:
        return json.load(fh)


def save_state(path, state):
    with open(path, "w") as fh:
        json.dump(state, fh)


def cmd_start(args):
    patch = np.load(args.patch)
    model_id = str(patch["model"])  # a patch only means something on the model it was fitted for
    tok, model = W.load_model(model_id)
    carry = load_state(args.carry) if args.carry else None
    rows = [json.loads(l) for l in open(args.data)]
    seen = set(args.exclude or [])
    pool = [r["tagline"].strip() for r in rows
            if r.get("quality") in (1, 2, 4, 5) and r["tagline"].strip() and r["tagline"].strip() not in seen]
    pool = pool[: args.n]
    H, Z, zp, Y, N = score_pool(tok, model, pool, None)
    w0 = np.array(carry["w"], dtype=np.float64) if carry else patch["w"].astype(np.float64)
    zp0 = Z + H @ w0
    cands = [{"tagline": t, "z_base": round(float(a), 3), "z_patched": round(float(b), 3)}
             for t, a, b in zip(pool, Z, zp0)]
    cands.sort(key=lambda c: -c["z_patched"])
    state = {"model": model_id, "data": args.data, "patch": args.patch, "w": w0.tolist(),
             "Y": int(Y), "N": int(N), "pool": pool, "candidates": cands,
             "rounds": carry["rounds"] if carry else [], "human": carry["human"] if carry else [],
             "rules": carry["rules"] if carry else {}}
    save_state(args.state, state)
    print(json.dumps({"round": 1, "candidates": cands,
                      "ask": "Which of these are wrong, and why? Reject the ones you would not ship, keep the ones you would."}))


def cmd_feedback(args):
    state = load_state(args.state)
    fb = json.load(open(args.json))
    labels, issues = labels_from_feedback(fb, state["candidates"])
    if not labels:
        print(json.dumps({"error": "no usable labels", "issues": issues}))
        return
    model_id = state.get("model") or W.MODEL_ID
    tok, model = W.load_model(model_id)
    rows = [json.loads(l) for l in open(state["data"])]
    d = [r for r in rows if r.get("quality") in (1, 2, 4, 5)]
    base_texts = [r["tagline"].strip() for r in d]
    base_y = np.array([1 if r["quality"] >= 4 else 0 for r in d], dtype=float)
    Hb, _, _, Y, N = score_pool(tok, model, base_texts)
    state["human"].extend(labels)
    all_human = state["human"]
    Hh = score_pool(tok, model, [l["tagline"] for l in all_human])[0]
    hy = np.array([l["y"] for l in all_human], dtype=float)
    H = np.vstack([Hb, Hh])
    y = np.concatenate([base_y, hy])
    sw = np.concatenate([np.ones(len(base_y)), np.full(len(hy), HUMAN_WEIGHT)])
    human_idx = list(range(len(base_y), len(y)))
    reg, loo_human = pick_reg(H, y, sw, human_idx)
    w_prev = np.array(state["w"], dtype=np.float64)
    w_new = ridge_weighted(H, y, reg, sw)
    for l in labels:
        state["rules"][l["rule"]] = state["rules"].get(l["rule"], 0) + 1
    pool = state["pool"]
    Hp, Zp = score_pool(tok, model, pool)[:2]
    z_old = Zp + Hp @ w_prev
    z_new = Zp + Hp @ w_new
    in_pool = {c["tagline"] for c in state["candidates"]}
    rejected = {l["tagline"] for l in all_human if l["y"] == 0 and l["tagline"] in in_pool}
    accepted = {l["tagline"] for l in all_human if l["y"] == 1 and l["tagline"] in in_pool}
    order_old = sorted(pool, key=lambda t: -float(z_old[pool.index(t)]))
    order_new = sorted(pool, key=lambda t: -float(z_new[pool.index(t)]))
    a_old, a_new = auc(hy, Hh @ w_prev), auc(hy, Hh @ w_new)
    base_cv_auc = base_cv(Hb, base_y)
    gain = None if (a_old is None or a_new is None) else round(a_new - a_old, 3)
    note = None
    if base_cv_auc < 0.65:
        note = ("the human labels now outweigh the bundled dataset: the patch follows the user's taste and the "
                "dataset CV drops to %s, which has to be reported with the result" % base_cv_auc)
    worst_rejected = max(rejected, key=lambda t: float(z_new[pool.index(t)])) if rejected else None
    best_accepted = min(accepted, key=lambda t: float(z_new[pool.index(t)])) if accepted else None
    separation = None
    if worst_rejected and best_accepted:
        separation = round(float(z_new[pool.index(best_accepted)] - z_new[pool.index(worst_rejected)]), 3)
    state["w"] = w_new.tolist()
    state["rounds"].append({"n_labels": len(labels), "human_total": len(all_human), "auc_human_before": a_old,
                            "auc_human_after": a_new, "gain": gain,
                            "separation_kept_minus_rejected": separation,
                            "rules": state["rules"]})
    save_state(args.state, state)
    np.savez(args.out, w=w_new, reg=reg, Y=Y, N=N, model=model_id)
    cands = [{"tagline": t, "z_patched": round(float(z_new[pool.index(t)]), 3),
              "was_rejected": t in rejected, "was_kept": t in accepted} for t in order_new]
    print(json.dumps({
        "round": len(state["rounds"]) + 1,
        "labels_this_round": labels, "issues": issues,
        "auc_human_before": a_old, "auc_human_after": a_new, "human_auc_loo": loo_human,
        "base_cv_auc_after": base_cv_auc, "note": note, "gain": gain,
        "kept_above_rejected_by": separation,
        "rules_learned": state["rules"],
        "order_changed": order_old != order_new,
        "candidates": cands,
        "decision": decide(sum(1 for l in state["human"] if l["y"] == 0),
                           sum(1 for l in state["human"] if l["y"] == 1), gain),
        "patch_out": args.out,
    }))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--data", default="data/taglines.jsonl")
    s.add_argument("--patch", default="worker/artifacts/patch.npz")
    s.add_argument("--state", required=True)
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--exclude", nargs="*", default=[])
    s.add_argument("--carry")
    f = sub.add_parser("feedback")
    f.add_argument("--state", required=True)
    f.add_argument("--json", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"start": cmd_start, "feedback": cmd_feedback}[a.cmd](a)
