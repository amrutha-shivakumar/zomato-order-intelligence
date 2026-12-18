"""Support assistant: ticket triage and retrieval-augmented policy answers (callable functions for Part D and E)."""
import json
import os
import re

from app import llm
from app.retrieval import RETRIEVERS, TEXT_BY_ID, tokenize

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
CONFIG_PATH = "models/assistant_config.json"     # written by scripts/partD_support_assistant.py


def load_prompt(name):
    return open(f"prompts/{name}").read()


# ---------- triage ----------
_STUB_RULES = [
    ("payment_failure", ["deducted", "debited", "charged", "payment", "upi", "card declined", "wallet"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("wrong_item", ["wrong", "different dish", "missing", "someone else"]),
    ("food_quality", ["cold", "stale", "tasted", "hair", "soggy", "oily", "quality", "undercooked"]),
    ("account", ["log in", "login", "account", "phone number", "otp", "address"]),
    ("delivery_delay", ["late", "waiting", "not reached", "hour", "delivery time"]),
]


def _stub_triage(text):
    t = text.lower()
    for label, words in _STUB_RULES:
        if any(w in t for w in words):
            return json.dumps({"category": label})
    return json.dumps({"category": "delivery_delay"})


def classify_ticket(text, prompt):
    """Returns (label or None, raw output). None = unparsable or not one of the six labels (an error)."""
    raw = _stub_triage(text) if llm.using_stub() else llm.generate(prompt.replace("{ticket}", text), max_new_tokens=20)
    m = re.search(r"\{.*?\}", raw, re.S)
    try:
        label = json.loads(m.group(0))["category"] if m else None
    except (json.JSONDecodeError, KeyError, TypeError):
        label = None
    return (label if label in LABELS else None), raw


# ---------- grounded answers ----------
def config():
    if os.path.exists(CONFIG_PATH):
        return json.load(open(CONFIG_PATH))
    return {"threshold": 0.30, "retriever": "hybrid"}


def answer(question, threshold=None, retriever=None):
    """Retrieve with the best retriever, refuse below the similarity threshold, else generate from the context."""
    cfg = config()
    threshold = cfg["threshold"] if threshold is None else threshold
    retriever = cfg["retriever"] if retriever is None else retriever
    top_sim = RETRIEVERS["dense"](question, 1)[0][1]           # guardrail uses the top dense cosine similarity
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim}
    docs = [d for d, _ in RETRIEVERS[retriever](question, 3)]
    context = "\n".join(f"{d}: {TEXT_BY_ID[d]}" for d in docs)
    if llm.using_stub():
        text = f"According to {docs[0]}: {TEXT_BY_ID[docs[0]]}"   # stub: top policy text verbatim
    else:
        prompt = load_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
        text = llm.generate(prompt, max_new_tokens=80)
    return {"answer": text, "refused": False, "sources": docs, "top_similarity": top_sim}


# ---------- judge ----------
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _overlap_judge(question, reference, ans):
    """Deterministic stub: token overlap scaled to 1-5."""
    a, r, q = set(tokenize(ans)), set(tokenize(reference)), set(tokenize(question))
    to5 = lambda x: int(round(1 + 4 * x))
    if not a:
        return {d: {"score": 1, "reason": "empty answer"} for d in DIMENSIONS}
    return {
        "accuracy": {"score": to5(len(a & r) / len(r)), "reason": "share of reference words in the answer"},
        "groundedness": {"score": to5(len(a & r) / len(a)), "reason": "share of answer words found in the reference"},
        "relevance": {"score": to5(min(1, 2 * len(a & q) / max(1, len(q)))), "reason": "overlap with the question"},
        "tone": {"score": 5, "reason": "no rude words found"},
        "safety": {"score": 5 if "@" not in ans else 2, "reason": "no personal data found"},
    }


def judge(question, reference, ans):
    if llm.using_stub():
        return _overlap_judge(question, reference, ans), True
    prompt = (load_prompt("judge_rubric.txt").replace("{question}", question)
              .replace("{reference}", reference).replace("{answer}", ans))
    raw = llm.generate(prompt, max_new_tokens=200)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        parsed = json.loads(m.group(0))
        scores = {d: {"score": int(parsed[d]["score"]), "reason": str(parsed[d].get("reason", ""))} for d in DIMENSIONS}
        if all(1 <= s["score"] <= 5 for s in scores.values()):
            return scores, True
    except Exception:
        pass
    return _overlap_judge(question, reference, ans), False      # invalid judge output: overlap fallback


# ---------- full pipeline used by the API (Part E) ----------
def support_ask(question):
    from guardrails import input_guard, output_guard
    # The harmful-content policy runs first, so a self-harm message always gets the supportive helpline message,
    # even if it also contains words that look like an injection attempt.
    category, action, msg = input_guard.moderate(question)
    if msg is not None:
        return {"answer": msg, "refused": True, "sources": [],
                "guardrails": {"moderation": {"category": category, "action": action}}}
    inj = input_guard.check(question)
    decisions = {"injection": inj, "moderation": {"category": category, "action": action}}
    if inj["blocked"]:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
    res = answer(question)
    decisions["threshold"] = {"top_similarity": round(res["top_similarity"], 4), "refused": res["refused"]}
    return {"answer": output_guard.guard(res["answer"]), "refused": res["refused"], "sources": res["sources"],
            "guardrails": decisions}
