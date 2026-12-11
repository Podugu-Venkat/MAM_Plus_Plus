"""Extension 2: hybrid retrieval = normalize -> BM25 + dense -> merge/dedup (RRF) -> cross-encoder rerank -> top-k."""
import json, math, os, re, hashlib, warnings
from collections import Counter, defaultdict

_TOK = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of and or in on to for with is are was were be by at as it its this that from which what "
            "following most likely patient presents which".split())
ABBR = {"mi": "myocardial infarction", "htn": "hypertension", "dm": "diabetes mellitus", "copd": "chronic obstructive pulmonary disease",
        "ckd": "chronic kidney disease", "chf": "congestive heart failure", "uti": "urinary tract infection",
        "ards": "acute respiratory distress syndrome", "dvt": "deep vein thrombosis", "pe": "pulmonary embolism",
        "gerd": "gastroesophageal reflux disease", "cbc": "complete blood count"}  # extend freely


def normalize(text):
    toks = _TOK.findall(text.lower())
    out = []
    for t in toks:
        out += _TOK.findall(ABBR[t]) if t in ABBR else [t]
    return [t for t in out if t not in _STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(normalize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(1, len(docs))
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}
        self.inv = defaultdict(list)
        for i, c in enumerate(self.tf):
            for t in c:
                self.inv[t].append(i)

    def search(self, query, n):
        sc = defaultdict(float)
        for t in set(normalize(query)):
            for i in self.inv.get(t, ()):
                f = self.tf[i][t]
                sc[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return sorted(sc.items(), key=lambda x: -x[1])[:n]


class Retriever:
    def __init__(self, corpus_path, dense_model=None, rerank_model=None, cache_dir="artifacts"):
        with open(corpus_path, encoding="utf-8") as f:
            self.docs = [json.loads(l) for l in f if l.strip()]   # {"id","text","source"}
        texts = [d["text"] for d in self.docs]
        self.bm25 = BM25(texts)
        self.dense = self.rerank = self.emb = None
        if dense_model:
            try:
                import numpy as np
                from sentence_transformers import SentenceTransformer
                self.dense = SentenceTransformer(dense_model)
                os.makedirs(cache_dir, exist_ok=True)
                key = hashlib.md5((dense_model + corpus_path + str(len(texts))).encode()).hexdigest()[:10]
                fp = os.path.join(cache_dir, f"dense_{key}.npy")
                if os.path.exists(fp):
                    self.emb = np.load(fp)
                else:
                    self.emb = self.dense.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
                    np.save(fp, self.emb)
            except Exception as e:
                warnings.warn(f"dense retrieval disabled ({e})")
        if rerank_model:
            try:
                from sentence_transformers import CrossEncoder
                self.rerank = CrossEncoder(rerank_model)
            except Exception as e:
                warnings.warn(f"reranker disabled ({e})")

    def _lexical(self, q, k):
        return [self.docs[i] for i, _ in self.bm25.search(q, k)]

    def search(self, query, k=5, hybrid=True, pool=50):
        """Returns list of {"id","text","source","score"}. hybrid=False -> BM25 only (baseline)."""
        if not hybrid:
            return [dict(d, score=s) for (i, s), d in
                    ((x, self.docs[x[0]]) for x in self.bm25.search(query, k))]
        ranks = defaultdict(float)                              # Reciprocal Rank Fusion
        for r, (i, _) in enumerate(self.bm25.search(" ".join(normalize(query)), pool)):
            ranks[i] += 1 / (60 + r)
        if self.dense is not None:
            import numpy as np
            qv = self.dense.encode([query], normalize_embeddings=True)[0]
            for r, i in enumerate(np.argsort(-(self.emb @ qv))[:pool]):
                ranks[int(i)] += 1 / (60 + r)
        cand = [i for i, _ in sorted(ranks.items(), key=lambda x: -x[1])[:30]]   # dict keys => deduplicated
        seen, uniq = set(), []
        for i in cand:                                           # dedupe duplicate passage ids/text
            key = self.docs[i]["id"]
            if key not in seen:
                seen.add(key); uniq.append(i)
        if self.rerank is not None and uniq:
            sc = self.rerank.predict([(query, self.docs[i]["text"]) for i in uniq])
            uniq = [i for i, _ in sorted(zip(uniq, sc), key=lambda x: -x[1])]
            scores = sorted(sc, reverse=True)
        else:
            scores = [ranks[i] for i in uniq]
        return [dict(self.docs[i], score=float(s)) for i, s in zip(uniq[:k], scores[:k])]


def recall_at_k(passages, gold_ids):
    return float(bool(gold_ids) and any(p["id"] in set(gold_ids) for p in passages)) if gold_ids else None
