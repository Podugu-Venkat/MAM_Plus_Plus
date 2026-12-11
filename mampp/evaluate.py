"""Ablation runner E1..E4: val -> reliability weights, calibrator, tau; test -> metrics. Same question ids for all configs."""
import json, os, hashlib
from dataclasses import replace
from .config import preset
from .consensus import estimate_reliability, Calibrator, ece
from .pipeline import MAMPP, decide
from .retrieval import Retriever


def load(path):
    items = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for it in items:
        if "split" not in it:
            h = int(hashlib.md5(str(it["id"]).encode()).hexdigest(), 16) % 10
            it["split"] = "dev" if h < 2 else "val" if h < 4 else "test"   # 20/20/60
    return items


def run_split(system, items, path):
    done = {}
    if os.path.exists(path):
        done = {json.loads(l)["id"]: json.loads(l) for l in open(path)}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        for n, it in enumerate(items):
            if it["id"] not in done:
                r = system.answer(it)
                r["gold"] = it["answer"]
                f.write(json.dumps(r) + "\n"); f.flush(); done[it["id"]] = r
            if n % 20 == 0: print(f"  {path}: {n+1}/{len(items)}", flush=True)
    return [done[it["id"]] for it in items]


def metrics(recs, cfg, calib, tau):
    d = [(r, *decide(r, cfg, calib, tau)) for r in recs]
    ans = [(r, a, c) for r, a, c in d if a is not None]
    corr = [int(a == r["gold"]) for r, a, c in ans]
    rec = [r["recall"] for r in recs if r["recall"] is not None]
    m = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {"n": len(recs), "accuracy_answered": m(corr), "coverage": len(ans) / len(recs),
            "abstention": 1 - len(ans) / len(recs), "accuracy_overall": sum(corr) / len(recs),
            "ECE": ece([c for _, _, c in ans], corr), "recall@k": m(rec),
            "mean_rounds": m([r["rounds"] for r in recs]), "mean_calls": m([r["calls"] for r in recs]),
            "mean_latency_s": m([r["latency"] for r in recs])}


def tune_tau(recs, cfg, calib):
    best = (0.0, -1)
    for t in [i / 20 for i in range(20)]:
        m = metrics(recs, cfg, calib, t)
        if m["coverage"] >= cfg.min_coverage and m["accuracy_answered"] > best[1] + 1e-9:
            best = (t, m["accuracy_answered"])
    return best[0]


def run_eval(data, configs, out="runs", model=None, limit=None, corpus=None):
    items = load(data)
    val = [i for i in items if i["split"] == "val"][:limit]
    test = [i for i in items if i["split"] == "test"][:limit]
    cfgs = {n: preset(n) for n in configs}
    if model:
        cfgs = {n: replace(c, models={k: model for k in c.models}) for n, c in cfgs.items()}
    if corpus:
        cfgs = {n: replace(c, corpus=corpus) for n, c in cfgs.items()}
    any_c = next(iter(cfgs.values()))
    dense = any(c.hybrid for c in cfgs.values())
    ret = Retriever(any_c.corpus, any_c.dense_model if dense else None, any_c.rerank_model if dense else None) \
        if os.path.exists(any_c.corpus) else None
    e1 = preset("E1"); e1 = replace(e1, models=any_c.models, corpus=any_c.corpus)
    base_val = run_split(MAMPP(e1, ret), val, f"{out}/E1_val.jsonl")        # reliability from the baseline run
    rel = estimate_reliability(base_val)
    os.makedirs("artifacts", exist_ok=True); json.dump(rel, open("artifacts/reliability.json", "w"), indent=1)
    print("reliability:", rel)
    table = {}
    for name, cfg in cfgs.items():
        sys_ = MAMPP(cfg, ret, rel)
        vr = base_val if name == "E1" else run_split(sys_, val, f"{out}/{name}_val.jsonl")
        calib = Calibrator().fit([r["raw_conf"] for r in vr], [int(r["pred"] == r["gold"]) for r in vr]) if cfg.weighted else None
        tau = tune_tau(vr, cfg, calib) if cfg.adaptive else 0.0
        json.dump({"calib": calib.to_dict() if calib else None, "tau": tau}, open(f"artifacts/{name}_decision.json", "w"))
        tr = run_split(sys_, test, f"{out}/{name}_test.jsonl")
        table[name] = metrics(tr, cfg, calib, tau)
    json.dump(table, open(f"{out}/results.json", "w"), indent=1)
    cols = ["accuracy_answered", "coverage", "abstention", "ECE", "recall@k", "mean_rounds", "mean_calls", "mean_latency_s"]
    lines = ["| Config | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for n, m in table.items():
        lines.append(f"| {n} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    open(f"{out}/results.md", "w").write("\n".join(lines)); print("\n".join(lines))
    return table
