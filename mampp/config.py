from dataclasses import dataclass, field, replace

@dataclass
class Config:
    # ---- ablation switches (slide 17: E1..E4) ----
    weighted: bool = False   # E2: reliability x confidence weighted consensus
    adaptive: bool = False   # E3: adaptive stopping + abstention
    hybrid: bool = False     # E4: BM25 + dense + rerank retrieval
    verify: bool = False     # E4: claim-level evidence verifier
    # ---- control ----
    max_rounds: int = 3
    top_k: int = 5
    tau_endorse: float = 0.67   # weighted endorsement needed (supermajority, not V==n)
    tau_support: float = 0.45   # weighted support for the leading answer
    max_contra: float = 0.34    # >this fraction of contradicted claims => abstain
    min_coverage: float = 0.85  # used when tuning tau_final on validation
    # ---- heterogeneous backbones (slide 10). spec = "hf:<repo>" | "openai:<model>" | "mock"
    # "specialist" may be a list -> assigned round-robin to specialist slots.
    models: dict = field(default_factory=lambda: {
        "gp":         "hf:Qwen/Qwen2.5-7B-Instruct",
        "specialist": ["hf:sethuiyer/Medichat-Llama3-8B", "hf:Qwen/Qwen2.5-7B-Instruct", "hf:meta-llama/Llama-3.1-8B-Instruct"],
        "verifier":   "hf:meta-llama/Llama-3.1-8B-Instruct",
        "director":   "hf:Qwen/Qwen2.5-14B-Instruct",
    })
    # ---- retrieval ----
    corpus: str = "data/corpus.jsonl"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"

PRESETS = {
    "E1": Config(),
    "E2": Config(weighted=True),
    "E3": Config(weighted=True, adaptive=True),
    "E4": Config(weighted=True, adaptive=True, hybrid=True, verify=True),
}

def preset(name, **over):
    return replace(PRESETS[name], **over)
