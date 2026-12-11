"""Build data/qa.jsonl + data/corpus.jsonl from public HF datasets (needs `datasets`, internet)."""
import json, os, random


def prepare(out="data", n_medqa=300, n_pubmed=300, textbooks=False, seed=0):
    from datasets import load_dataset
    os.makedirs(out, exist_ok=True); rnd = random.Random(seed)
    qa, corpus = [], []
    d = load_dataset("GBaker/MedQA-USMLE-4-options", split="test").shuffle(seed=seed).select(range(n_medqa))
    for i, r in enumerate(d):
        qa.append({"id": f"medqa_{i}", "dataset": "medqa", "question": r["question"], "options": dict(r["options"]), "answer": r["answer_idx"]})
    pm = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")   # 1000 expert-labelled
    for r in pm:                                                           # pooled abstracts = evidence corpus
        corpus.append({"id": f"pm{r['pubid']}", "text": " ".join(r["context"]["contexts"]), "source": "pubmed"})
    for r in pm.shuffle(seed=seed).select(range(n_pubmed)):
        qa.append({"id": f"pubmedqa_{r['pubid']}", "dataset": "pubmedqa", "question": r["question"],
                   "options": {"yes": "yes", "no": "no", "maybe": "maybe"}, "answer": r["final_decision"],
                   "gold_evidence_ids": [f"pm{r['pubid']}"]})
    if textbooks:   # MedQA evidence: 18 USMLE textbooks (MedRAG), ~125k passages
        for r in load_dataset("MedRAG/textbooks", split="train"):
            corpus.append({"id": r["id"], "text": r["content"], "source": "textbooks"})
    rnd.shuffle(qa)
    with open(f"{out}/qa.jsonl", "w") as f: f.writelines(json.dumps(x) + "\n" for x in qa)
    with open(f"{out}/corpus.jsonl", "w") as f: f.writelines(json.dumps(x) + "\n" for x in corpus)
    print(f"{len(qa)} questions, {len(corpus)} passages -> {out}/")
