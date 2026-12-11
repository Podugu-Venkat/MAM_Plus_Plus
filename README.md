# MAM++ (text-QA extension of MAM)

Confidence-aware, evidence-grounded multi-agent medical QA. Adds 4 extensions to the original MAM code (left untouched):
heterogeneous backbones, hybrid retrieval, weighted consensus, claim verifier, plus adaptive debate and abstention.
Research prototype only, not a clinical decision system. Text QA only (no image/audio/video).

## 1. Install
Place `mampp/` and `requirements-mampp.txt` in the `MAM-main/` root, then:
```
pip install -r requirements-mampp.txt
```
Python 3.10+. A GPU is needed for `hf:` models; none for `openai:` or `mock`.
Gated models (e.g. Llama) need `huggingface-cli login`.

## 2. Choose models (`mampp/config.py`)
`Config.models` maps each role to a backend spec:

| Role | Default | Used for |
|---|---|---|
| `gp` | `hf:Qwen/Qwen2.5-7B-Instruct` | triage / specialty |
| `specialist` | list of 3 `hf:` models, round-robin | independent opinions + votes |
| `verifier` | `hf:meta-llama/Llama-3.1-8B-Instruct` | claim checking |
| `director` | `hf:Qwen/Qwen2.5-14B-Instruct` | synthesis report |

Specs: `hf:<repo>`, `openai:<model>` (any OpenAI-compatible server; set `OPENAI_API_KEY`, and `OPENAI_BASE_URL` for vLLM etc.), or `mock` (fake outputs, plumbing test only).
Low on GPU memory: put one smaller model in every role, or use `--model` (below).

## 3. Prepare data
```
python -m mampp prepare                 # 300 MedQA + 300 PubMedQA -> data/qa.jsonl, data/corpus.jsonl
python -m mampp prepare --textbooks     # also add ~125k MedRAG textbook passages (needed for MedQA evidence; slow to embed)
```
Options: `--out DIR`, `--n_medqa N`, `--n_pubmed N`. Needs internet and `datasets`.
Own data: `qa.jsonl` lines `{"id","question","options":{"A":".."},"answer":"A","gold_evidence_ids":[..]}` (last key optional, enables recall@k);
`corpus.jsonl` lines `{"id","text","source"}`. An optional `"split"` (`dev`/`val`/`test`) overrides the default 20/20/60 id-hash split.

## 4. Run
**Ablation (main experiment):**
```
python -m mampp eval --configs E1 E2 E3 E4 --out runs
python -m mampp eval --model openai:gpt-4o-mini --limit 50     # cheap trial: one model for all roles, 50 questions per split
python -m mampp eval --model mock --limit 12                   # pipeline smoke test
```
Output: `runs/results.md` and `results.json` (table), per-question logs `runs/<cfg>_<split>.jsonl`, and `artifacts/` (role reliability weights, calibrator and abstention threshold per config). Runs resume: existing log lines are reused, so delete `runs/` to rerun from scratch.

**Single question** (uses the saved `artifacts/` if present):
```
python -m mampp ask --config E4 --question "..." --options '{"A":"..","B":"..","C":"..","D":".."}'
```
Prints final answer (`null` = abstained), calibrated confidence, abstention reason, rounds, Director report, evidence ids and verifier claim labels.

## 5. Configurations
| ID | Adds |
|---|---|
| E1 | MAM-style baseline: BM25 retrieval, unweighted votes, all specialists must endorse |
| E2 | reliability x confidence weighted consensus, supermajority endorsement, calibration |
| E3 | adaptive stopping (stop when leader stable) + abstention |
| E4 | hybrid retrieval (BM25 + dense + RRF + rerank) + claim verifier |

Evaluation order: E1 on validation gives role reliability weights; each config then fits its calibrator and abstention threshold on validation only, and is scored once on test.

## 6. Metrics (in `results.md`)
`accuracy_answered`, `coverage`, `abstention`, `ECE` (10 bins, answered questions), `recall@k` (needs `gold_evidence_ids`), `mean_rounds`, `mean_calls` (LLM calls/question), `mean_latency_s`.

## 7. Key settings (`Config`)
| Field | Default | Meaning |
|---|---|---|
| `max_rounds` | 3 | debate cap |
| `top_k` | 5 | passages given to agents |
| `tau_endorse` | 0.67 | weighted endorsement needed |
| `tau_support` | 0.45 | weighted support of leading answer |
| `max_contra` | 0.34 | contradicted-claim fraction that forces abstention |
| `min_coverage` | 0.85 | coverage floor when tuning the abstention threshold |
| `dense_model` / `rerank_model` | bge-small-en-v1.5 / bge-reranker-base | retrieval models (BM25 only if `sentence-transformers` is missing) |

## 8. Files
`config.py` settings and presets · `llm.py` role-model registry (hf/openai/mock) · `retrieval.py` BM25, dense, RRF, rerank · `consensus.py` weighted score, reliability, calibration, ECE · `verifier.py` claim checking · `pipeline.py` agent loop and decision · `evaluate.py` ablation runner · `data.py` dataset builder · `__main__.py` CLI.

## 9. Pipeline per question
GP classifies specialty -> retrieve evidence -> 3 specialists answer with confidence -> Director writes report -> specialists vote -> (E2+) weighted consensus check, repeat up to 3 rounds -> (E4) verifier audits claims -> answer or abstain.

## 10. Troubleshooting
- CUDA out of memory: use smaller or fewer distinct models, or `--model openai:...`.
- `dense retrieval disabled` warning: install `sentence-transformers`; BM25 still works.
- PubMedQA retrieval is optimistic: the pooled corpus contains each question's own abstract.
- `mock` accuracy is meaningless; never report it.
- Numbers in the project PPT/report were simulated; report only what `eval` produces.
