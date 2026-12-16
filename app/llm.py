"""Local language model (Qwen2.5-0.5B-Instruct) with a deterministic stub fallback.
Runs on the CPU, or on a GPU when one is available (same greedy answers, just faster).
Set the environment variable USE_STUB=1 to force the stub."""
import os

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_STATE = {"loaded": False, "tok": None, "model": None, "error": None, "device": "cpu"}


def get_llm():
    """Load the model once. Returns (tokenizer, model) or (None, None) when it cannot be loaded."""
    if not _STATE["loaded"]:
        _STATE["loaded"] = True
        if os.environ.get("USE_STUB") == "1":
            _STATE["error"] = "USE_STUB=1"
        else:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                torch.manual_seed(42)
                _STATE["tok"] = AutoTokenizer.from_pretrained(MODEL_NAME)
                _STATE["device"] = "cuda" if torch.cuda.is_available() else "cpu"
                _STATE["model"] = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(_STATE["device"])
                _STATE["model"].eval()
            except Exception as exc:                      # no internet, too little memory, ...
                _STATE["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return _STATE["tok"], _STATE["model"]


def using_stub():
    return get_llm()[1] is None


def backend_name():
    return "deterministic stub (" + str(_STATE["error"]) + ")" if using_stub() else f"{MODEL_NAME} on {_STATE['device']}"


def generate(prompt, max_new_tokens=64):
    """Greedy (deterministic) generation from a single user message."""
    tok, model = get_llm()
    if model is None:
        raise RuntimeError("model not available")
    import torch
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_dict=True, return_tensors="pt").to(_STATE["device"])
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


GUARD_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"   # bigger sibling, used only for the level-2 security check
_GUARD = {"loaded": False, "tok": None, "model": None, "error": None}


def get_guard_llm():
    """The 0.5B model could not judge intent (it flagged every benign message), so the security check uses the
    1.5B model of the same family. Returns (None, None) when it cannot be loaded: the caller then uses the stub."""
    if not _GUARD["loaded"]:
        _GUARD["loaded"] = True
        if os.environ.get("USE_STUB") == "1":
            _GUARD["error"] = "USE_STUB=1"
        else:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                get_llm()                                   # sets the device
                _GUARD["tok"] = AutoTokenizer.from_pretrained(GUARD_MODEL_NAME)
                _GUARD["model"] = AutoModelForCausalLM.from_pretrained(GUARD_MODEL_NAME).to(_STATE["device"])
                _GUARD["model"].eval()
            except Exception as exc:
                _GUARD["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return _GUARD["tok"], _GUARD["model"]


def guard_backend_name():
    tok, model = get_guard_llm()
    return GUARD_MODEL_NAME if model is not None else "stub heuristic (" + str(_GUARD["error"]) + ")"


def label_probs(prompt, labels):
    """Probability of each label as the first word of the security model's reply (only the labels are compared).
    Reading the scores directly avoids parsing free text."""
    tok, model = get_guard_llm()
    if model is None:
        raise RuntimeError("guard model not available")
    import torch
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_dict=True, return_tensors="pt").to(_STATE["device"])
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]
    ids = [tok.encode(lab, add_special_tokens=False)[0] for lab in labels]
    probs = torch.softmax(logits[ids].float(), dim=0).tolist()
    return dict(zip(labels, probs))
