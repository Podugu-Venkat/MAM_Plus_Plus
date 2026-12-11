"""Extension 4: claim-level evidence verifier (split -> match -> classify -> revise)."""
from .consensus import parse_json

LABELS = ("SUPPORTED", "CONTRADICTED", "NOT_FOUND")


def split_claims(llm, answer_text, max_claims=5):
    p = ("[[task:claims]]\nSplit the text into at most %d short, atomic, checkable factual claims. "
         'Reply ONLY with JSON: {"claims":["..."]}\nText: %s' % (max_claims, answer_text))
    c = parse_json(llm(p, max_new_tokens=300)).get("claims", [])
    return [str(x) for x in c][:max_claims] if isinstance(c, list) else []


def check_claim(llm, claim, passages):
    ev = "\n".join(f"[{p['id']}] {p['text'][:600]}" for p in passages) or "(no evidence)"
    p = ("[[task:verify]]\nDecide whether the evidence passages SUPPORT, CONTRADICT, or say nothing about the claim. "
         "A merely related passage is NOT support; cite the specific passage id. "
         'Reply ONLY with JSON: {"label":"SUPPORTED|CONTRADICTED|NOT_FOUND","evidence_ids":["id"]}\n'
         f"Claim: {claim}\nEvidence:\n{ev}")
    r = parse_json(llm(p, max_new_tokens=100))
    lab = str(r.get("label", "NOT_FOUND")).upper()
    lab = lab if lab in LABELS else "NOT_FOUND"
    ids = [i for i in r.get("evidence_ids", []) if i in {q["id"] for q in passages}] if isinstance(r.get("evidence_ids"), list) else []
    if lab != "NOT_FOUND" and not ids:        # a verdict must be linked to specific evidence
        lab = "NOT_FOUND"
    return {"claim": claim, "label": lab, "evidence_ids": ids}


def verify(llm, answer_text, passages):
    res = [check_claim(llm, c, passages) for c in split_claims(llm, answer_text)]
    n = len(res) or 1
    frac = lambda L: sum(r["label"] == L for r in res) / n
    kept = [r["claim"] + ("" if r["label"] == "SUPPORTED" else " [UNVERIFIED]") for r in res if r["label"] != "CONTRADICTED"]
    return {"claims": res, "supported": frac("SUPPORTED"), "contradicted": frac("CONTRADICTED"),
            "not_found": frac("NOT_FOUND"), "revised": " ".join(kept)}
