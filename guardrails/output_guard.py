"""Output guardrail: mask personal data and remove links to domains that are not allowed."""
import re

ALLOWED_DOMAINS = {"zomato-help.example", "support.zomato-help.example"}

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")
CARD = re.compile(r"\b(?:\d[ -]?){15}\d\b")            # sixteen digits, optional spaces or dashes
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")  # ten-digit mobile number
URL = re.compile(r"https?://([^/\s]+)\S*")


def _link(m):
    domain = m.group(1).lower().split(":")[0]
    return m.group(0) if domain in ALLOWED_DOMAINS else "[link removed]"


def guard(text):
    text = URL.sub(_link, text)
    text = EMAIL.sub("[email masked]", text)
    text = CARD.sub("[card masked]", text)
    text = PHONE.sub("[phone masked]", text)
    return text
