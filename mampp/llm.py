"""Role-based model registry: one cached LLM per spec, so each agent role can use a different backbone."""
import os, re, hashlib

STATS = {"calls": 0}
_CACHE = {}
_TAG = re.compile(r"^\[\[task:(\w+)\]\]\n")


class LLM:
    def __init__(self, spec):
        self.spec = spec
        self.kind, _, self.name = spec.partition(":")
        if self.kind == "hf":
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.tok = AutoTokenizer.from_pretrained(self.name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.name, torch_dtype=torch.bfloat16, device_map="auto")
        elif self.kind == "openai":  # any OpenAI-compatible server (set OPENAI_BASE_URL / OPENAI_API_KEY)
            from openai import OpenAI
            self.client = OpenAI()
        elif self.kind != "mock":
            raise ValueError(f"bad model spec: {spec}")

    def __call__(self, prompt, system="You are a careful, concise medical expert.",
                 max_new_tokens=400, temperature=0.0):
        STATS["calls"] += 1
        m = _TAG.match(prompt)
        task, prompt = (m.group(1), prompt[m.end():]) if m else ("", prompt)
        if self.kind == "mock":
            return _mock(task, prompt)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        if self.kind == "openai":
            r = self.client.chat.completions.create(
                model=self.name, messages=msgs, max_tokens=max_new_tokens, temperature=temperature)
            return r.choices[0].message.content.strip()
        import torch
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                      temperature=temperature or None, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def get_llm(spec):
    if spec not in _CACHE:
        _CACHE[spec] = LLM(spec)
    return _CACHE[spec]


def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def _mock(task, p):
    """Deterministic fake outputs: ONLY for smoke-testing the plumbing (accuracy numbers are meaningless)."""
    keys = re.findall(r"^([A-Za-z]+)\. ", p, re.M) or ["yes", "no", "maybe"]
    if task == "classify":
        return "Medicine"
    if task == "opinion":
        k = keys[_h(p) % len(keys)]
        return '{"answer":"%s","confidence":%.2f,"rationale":"mock [d1]"}' % (k, 0.5 + (_h(p[::-1]) % 50) / 100)
    if task == "report":
        votes = re.findall(r'answer=(\w+)', p)
        k = max(set(votes), key=votes.count) if votes else keys[0]
        return '{"answer":"%s","summary":"Specialists mostly favour %s. It matches the evidence. Dosing is standard."}' % (k, k)
    if task == "endorse":
        return "yes" if _h(p) % 4 else "no"
    if task == "claims":
        return '{"claims":["Specialists favour the chosen option.","The option matches the evidence.","Dosing is standard."]}'
    if task == "verify":
        return '{"label":"%s","evidence_ids":["d1"]}' % ["SUPPORTED", "SUPPORTED", "NOT_FOUND", "CONTRADICTED"][_h(p) % 4]
    return "ok"
