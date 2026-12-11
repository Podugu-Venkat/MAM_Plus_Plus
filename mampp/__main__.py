import argparse, json
from dataclasses import replace
from .config import preset


def main():
    ap = argparse.ArgumentParser(prog="mampp")
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("ask");  a.add_argument("--question", required=True); a.add_argument("--options", required=True, help='JSON, e.g. {"A":"..","B":".."}')
    a.add_argument("--config", default="E4")
    e = sp.add_parser("eval"); e.add_argument("--data", default="data/qa.jsonl"); e.add_argument("--configs", nargs="+", default=["E1", "E2", "E3", "E4"])
    e.add_argument("--out", default="runs"); e.add_argument("--limit", type=int); e.add_argument("--corpus")
    p = sp.add_parser("prepare"); p.add_argument("--out", default="data"); p.add_argument("--n_medqa", type=int, default=300)
    p.add_argument("--n_pubmed", type=int, default=300); p.add_argument("--textbooks", action="store_true")
    for s in (a, e): s.add_argument("--model", help='override ALL roles, e.g. "mock" or "openai:gpt-4o-mini" (default: per-role models in config.py)')
    g = ap.parse_args()
    if g.cmd == "prepare":
        from .data import prepare; prepare(g.out, g.n_medqa, g.n_pubmed, g.textbooks)
    elif g.cmd == "eval":
        from .evaluate import run_eval; run_eval(g.data, g.configs, g.out, g.model, g.limit, g.corpus)
    else:
        import os
        from .pipeline import MAMPP
        from .retrieval import Retriever
        cfg = preset(g.config)
        if g.model: cfg = replace(cfg, models={k: g.model for k in cfg.models})
        ret = Retriever(cfg.corpus, cfg.dense_model if cfg.hybrid else None, cfg.rerank_model if cfg.hybrid else None) if os.path.exists(cfg.corpus) else None
        rel = json.load(open("artifacts/reliability.json")) if os.path.exists("artifacts/reliability.json") else {}
        dec = json.load(open(f"artifacts/{g.config}_decision.json")) if os.path.exists(f"artifacts/{g.config}_decision.json") else {}
        from .consensus import Calibrator
        cal = Calibrator.from_dict(dec["calib"]) if dec.get("calib") else None
        r = MAMPP(cfg, ret, rel, cal, dec.get("tau", 0.0)).answer({"id": "q", "question": g.question, "options": json.loads(g.options)})
        print(json.dumps({k: r[k] for k in ("final", "conf", "abstain", "reason", "rounds", "report", "evidence", "verifier")}, indent=1))


main() if __name__ == "__main__" else None
