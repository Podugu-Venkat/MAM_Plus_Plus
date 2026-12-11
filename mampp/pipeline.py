"""MAM++ controller: retrieve -> specialists -> Director report -> specialist endorsement vote -> verify & decide."""
import re, time
from .llm import get_llm, STATS
from .consensus import parse_json, norm_answer, support, entropy, endorsement
from .retrieval import recall_at_k
from .verifier import verify

SLOTS = [("specialist", "{t} specialist"), ("internist", "Internal medicine physician"),
         ("pharm", "Clinical pharmacologist and evidence reviewer")]


def fmt_opts(o): return "\n".join(f"{k}. {v}" for k, v in o.items())
def fmt_ev(ps): return "\n".join(f"[{p['id']}] {p['text'][:600]}" for p in ps) or "(none)"


def decide(res, cfg, calibrator=None, tau=0.0):
    """Final answer/abstain decision. Calibration applies from E2; abstention only when cfg.adaptive."""
    conf = calibrator(res["raw_conf"]) if (cfg.weighted and calibrator) else res["raw_conf"]
    if cfg.adaptive and (not res["gate_ok"] or conf < tau or res["pred"] is None):
        return None, conf
    return res["pred"], conf


class MAMPP:
    def __init__(self, cfg, retriever=None, reliability=None, calibrator=None, tau=0.0):
        self.cfg, self.ret, self.w = cfg, retriever, reliability or {}
        self.calib, self.tau = calibrator, tau

    def llm(self, role, i=0):
        m = self.cfg.models[role]
        return get_llm(m[i % len(m)] if isinstance(m, list) else m)

    # ---------------- agents ----------------
    def classify(self, item):  # General Practitioner: triage
        out = self.llm("gp")(f"[[task:classify]]\nName the single medical specialty best suited to answer this question "
                             f"(one or two words only).\n{item['question']}", max_new_tokens=12)
        return re.sub(r"[^A-Za-z &]", "", out).strip() or "Medicine"

    def opinion(self, i, slot, name, item, ps, prev):
        extra = (f"\nDirector's previous report (challenge it if wrong, keep your answer if justified):\n{prev}\n" if prev else "")
        p = (f"[[task:opinion]]\nYou are a {name}. Answer the question; use the evidence only if relevant.\n"
             f"Question: {item['question']}\n{fmt_opts(item['options'])}\nEvidence:\n{fmt_ev(ps)}\n{extra}"
             'Reply ONLY with JSON: {"answer":"<option key>","confidence":<0-1, your honest probability of being right>,'
             '"rationale":"<=50 words, cite evidence ids"}')
        j = parse_json(self.llm("specialist", i)(p, max_new_tokens=250))
        try: c = min(1.0, max(0.0, float(j.get("confidence", 0.5))))
        except Exception: c = 0.5
        return {"role": slot, "name": name, "answer": norm_answer(j.get("answer"), item["options"]),
                "conf": c, "rationale": str(j.get("rationale", ""))[:300]}

    def report(self, item, ops, ps):
        lines = "\n".join(f"- {o['name']}: answer={o['answer']} conf={o['conf']:.2f} :: {o['rationale']}" for o in ops)
        p = (f"[[task:report]]\nYou are the Director. Synthesize the specialists' opinions and the evidence into a short report "
             f"and pick the best-supported option.\nQuestion: {item['question']}\n{fmt_opts(item['options'])}\n"
             f"Opinions:\n{lines}\nEvidence:\n{fmt_ev(ps)}\n"
             'Reply ONLY with JSON: {"answer":"<option key>","summary":"<=120 words: agreements, disagreements, evidence ids"}')
        j = parse_json(self.llm("director")(p, max_new_tokens=350))
        return norm_answer(j.get("answer"), item["options"]), str(j.get("summary", ""))

    def endorse(self, i, name, item, summary, d_ans):
        p = (f"[[task:endorse]]\nYou are a {name}. Question: {item['question']}\n{fmt_opts(item['options'])}\n"
             f"Director's report (proposed answer: {d_ans}):\n{summary}\nDo you endorse this report and answer? Reply with exactly one word: yes or no.")
        m = re.search(r"\b(yes|no)\b", self.llm("specialist", i)(p, max_new_tokens=5).lower())
        return bool(m and m.group(1) == "yes")      # unparsable => not endorsed (fixes substring 'no' bug of original)

    # ---------------- main loop ----------------
    def answer(self, item):
        cfg, t0, c0 = self.cfg, time.time(), STATS["calls"]
        spec = self.classify(item)
        ps = (self.ret.search(item["question"] + " " + " ".join(map(str, item["options"].values())), cfg.top_k, cfg.hybrid)
              if self.ret else [])
        roles = [(k, n.format(t=spec)) for k, n in SLOTS]
        prev_leader, prev_sum, trace, round1, ok = None, None, [], None, False
        for r in range(1, cfg.max_rounds + 1):
            ops = [self.opinion(i, k, n, item, ps, prev_sum) for i, (k, n) in enumerate(roles)]
            round1 = round1 or ops
            sup = support(ops, self.w, cfg.weighted)
            leader = max(sup, key=sup.get) if sup else None
            d_ans, summary = self.report(item, ops, ps)
            d_ans = d_ans or leader
            votes = [self.endorse(i, n, item, summary, d_ans) for i, (k, n) in enumerate(roles)]
            E = endorsement(votes, [k for k, _ in roles], self.w, cfg.weighted)
            if cfg.weighted:   # supermajority on weighted endorsement + weighted support + Director agrees with leader
                ok = E >= cfg.tau_endorse and sup.get(d_ans, 0) >= cfg.tau_support and d_ans == leader
            else:              # original MAM: every specialist must endorse (V == n)
                ok = all(votes)
            stable = leader is not None and leader == prev_leader
            trace.append({"round": r, "leader": leader, "director": d_ans, "support": sup, "E": E, "ok": ok,
                          "stable": stable, "disagreement": entropy(ops)})
            if ok and (not cfg.adaptive or stable or (r == 1 and entropy(ops) == 0)):
                break          # adaptive: stop only when the leading opinion is stable
            prev_leader, prev_sum = leader, summary
        pred = leader if cfg.weighted else (d_ans or leader)
        score = (sup.get(pred, 0.0) if cfg.weighted else sum(o["answer"] == pred for o in ops) / len(ops))
        gate, ver, reason = (ok if cfg.adaptive else True), None, ("" if ok else "no_consensus")
        if cfg.verify and pred is not None:
            text = summary + " " + " ".join(o["rationale"] for o in ops if o["answer"] == pred)
            ver = verify(self.llm("verifier"), text, ps)
            score *= max(0.0, 1 - ver["contradicted"] - 0.3 * ver["not_found"])
            if ver["contradicted"] > cfg.max_contra:
                gate, reason = False, "evidence_conflict"
        res = {"id": item.get("id"), "pred": pred, "raw_conf": round(score, 4), "gate_ok": gate, "reason": reason,
               "rounds": len(trace), "round1": [{"role": o["role"], "answer": o["answer"], "conf": o["conf"]} for o in round1],
               "specialty": spec, "evidence": [p["id"] for p in ps], "recall": recall_at_k(ps, item.get("gold_evidence_ids")),
               "verifier": ver, "trace": trace, "calls": STATS["calls"] - c0, "latency": round(time.time() - t0, 2), "report": summary}
        a, conf = decide(res, cfg, self.calib, self.tau)
        res.update(final=a, conf=conf, abstain=a is None)
        return res
