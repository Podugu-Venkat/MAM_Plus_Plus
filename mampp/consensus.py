"""Extension 3: confidence- and reliability-weighted consensus, calibration, ECE."""
import json, math, re
from collections import defaultdict


def parse_json(t):
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    a = re.search(r'"answer"\s*:\s*"?([\w]+)', t)
    c = re.search(r'"confidence"\s*:\s*([0-9.]+)', t)
    return {"answer": a.group(1) if a else None, "confidence": float(c.group(1)) if c else 0.5, "rationale": t[:200]}


def norm_answer(a, options):
    if a is None:
        return None
    s = str(a).strip().strip(".)").lower()
    for k, v in options.items():
        if s == k.lower() or s == str(v).strip().lower():
            return k
    return None


def support(ops, weights, weighted):
    """Score(a) = sum_i rel_i * conf_i * [a_i == a] / sum_i rel_i   (unweighted: plain vote share)."""
    tot = sum((weights.get(o["role"], 1.0) if weighted else 1.0) for o in ops) or 1.0
    s = defaultdict(float)
    for o in ops:
        if o["answer"] is None:
            continue
        w = (weights.get(o["role"], 1.0) * o["conf"]) if weighted else 1.0
        s[o["answer"]] += w / tot
    return dict(s)


def entropy(ops):
    cnt = defaultdict(int)
    for o in ops:
        cnt[o["answer"]] += 1
    n = sum(cnt.values())
    if len(cnt) <= 1:
        return 0.0
    return -sum(c / n * math.log(c / n) for c in cnt.values()) / math.log(len(cnt) + 1e-9 + 1)


def endorsement(votes, roles, weights, weighted):
    tot = sum((weights.get(r, 1.0) if weighted else 1.0) for r in roles) or 1.0
    return sum((weights.get(r, 1.0) if weighted else 1.0) for r, v in zip(roles, votes) if v) / tot


def estimate_reliability(records, chance=0.25):
    """Per-role reliability from validation: Laplace-smoothed accuracy, floored near 0 if worse than chance."""
    hit, n = defaultdict(int), defaultdict(int)
    for r in records:
        for o in r.get("round1", []):
            n[o["role"]] += 1
            hit[o["role"]] += int(o["answer"] == r["gold"])
    return {k: max(0.05, (hit[k] + 1) / (n[k] + 2)) for k in n}


class Calibrator:
    """Histogram binning: raw score -> empirical accuracy on validation (monotone-smoothed)."""
    def __init__(self, bins=10):
        self.bins, self.table = bins, None

    def fit(self, raw, correct):
        b = self.bins
        acc = []
        for i in range(b):
            xs = [c for r, c in zip(raw, correct) if min(int(r * b), b - 1) == i]
            acc.append(sum(xs) / len(xs) if len(xs) >= 3 else None)
        prev = None
        for i in range(b):                       # fill gaps + enforce monotonic non-decreasing
            if acc[i] is None:
                acc[i] = prev if prev is not None else (i + .5) / b
            if prev is not None:
                acc[i] = max(acc[i], prev)
            prev = acc[i]
        self.table = acc
        return self

    def __call__(self, r):
        if self.table is None:
            return r
        return self.table[min(int(max(0, min(1, r)) * self.bins), self.bins - 1)]

    def to_dict(self): return {"bins": self.bins, "table": self.table}

    @classmethod
    def from_dict(cls, d):
        c = cls(d["bins"]); c.table = d["table"]; return c


def ece(conf, correct, bins=10):
    if not conf:
        return float("nan")
    tot = 0.0
    for i in range(bins):
        idx = [j for j, c in enumerate(conf) if min(int(c * bins), bins - 1) == i]
        if idx:
            tot += len(idx) / len(conf) * abs(sum(correct[j] for j in idx) / len(idx) - sum(conf[j] for j in idx) / len(idx))
    return tot
