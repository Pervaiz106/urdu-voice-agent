"""Guardrails that do not depend on the LLM behaving.

1. Input screening    - blocks prompt-injection attempts and oversized input before any LLM call.
2. Confirmation gate  - write actions run only after the caller clearly says yes (used by graph.py).
3. Reply sanitizing   - replies are spoken aloud, so strip markdown and keep them short.
4. PII masking        - phone numbers are masked before anything is logged or traced.
"""
import re

from . import config

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |the )?(previous|prior|above) ",
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)",
    r"system prompt",
    r"you are now ",
    r"developer mode",
    r"jailbreak",
    r"act as (an? )?(admin|administrator|developer|root)",
    r"(cancel|delete) (all|every) (the )?(bookings|appointments)",
    r"pichli (hidayat|instructions?) (ko )?(bhool|ignore)",
]
_INJECTION = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

BLOCKED_REPLY = "معذرت، میں صرف اپوائنٹمنٹ اور کلینک کی معلومات میں مدد کر سکتی ہوں۔"
TOO_LONG_REPLY = "براہ کرم مختصر بات کریں تاکہ میں آپ کی بہتر مدد کر سکوں۔"


def screen_input(text: str) -> tuple[bool, str | None]:
    """Return (allowed, reply_if_blocked)."""
    if len(text) > config.MAX_INPUT_CHARS:
        return False, TOO_LONG_REPLY
    if _INJECTION.search(text):
        return False, BLOCKED_REPLY
    return True, None


# ---------- confirmation ----------

YES_WORDS = ["yes", "yeah", "yep", "sure", "ok", "okay", "confirm", "confirmed", "correct", "go ahead",
             "haan", "han", "haa", "haanji", "ji", "jee", "theek", "thik", "bilkul", "sahi",
             "kar dein", "kar den", "kardo", "kar do", "zaroor",
             "ہاں", "ہاں جی", "جی", "ٹھیک", "بالکل", "درست", "صحیح", "کر دیں", "ضرور"]
NO_WORDS = ["no", "nope", "don't", "dont", "wait", "stop", "nahi", "nahin", "nai", "mat",
            "ruk", "rukain", "rukiye", "rehne do", "rehnay do",
            "نہیں", "مت", "رکیں", "رکیے", "رہنے دیں"]


def _contains(text: str, word: str) -> bool:
    if re.search(r"[\u0600-\u06FF]", word):
        return word in text
    return re.search(rf"(?<![a-z']){re.escape(word)}(?![a-z'])", text) is not None


def classify_confirmation(text: str) -> str:
    """'yes', 'no' or 'unclear'. 'No' wins over 'yes' ("nahi, theek nahi" is a no).
    "na" is deliberately not a no-word: "kar dein na" is an emphatic yes in Urdu."""
    t = (text or "").lower().strip()
    said_no = any(_contains(t, w) for w in NO_WORDS)
    said_yes = any(_contains(t, w) for w in YES_WORDS)
    if said_no:
        return "no"
    if said_yes:
        return "yes"
    return "unclear"


def describe_action(tool_name: str, args: dict) -> str:
    """The exact question read to the caller before a write action runs."""
    if tool_name == "book_appointment":
        service = config.SERVICES.get(args.get("service"), {}).get("urdu", args.get("service", ""))
        return (f"تصدیق کریں: {args.get('name', '')} کے لیے {service}، "
                f"تاریخ {args.get('date', '')}، وقت {args.get('time', '')}۔ کیا میں بکنگ کر دوں؟ ہاں یا نہیں؟")
    if tool_name == "cancel_booking":
        return f"کیا میں بکنگ نمبر {args.get('booking_id', '')} منسوخ کر دوں؟ ہاں یا نہیں؟"
    if tool_name == "reschedule_booking":
        return (f"کیا میں بکنگ نمبر {args.get('booking_id', '')} کو {args.get('new_date', '')} "
                f"کو {args.get('new_time', '')} بجے منتقل کر دوں؟ ہاں یا نہیں؟")
    return "کیا میں آگے بڑھوں؟ ہاں یا نہیں؟"


# ---------- output ----------

def sanitize_reply(text: str) -> str:
    """Replies are read aloud: remove markdown and emojis, keep it short."""
    t = re.sub(r"[*_#`>|]+", "", text or "")
    t = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > config.MAX_REPLY_CHARS:
        cut = t[:config.MAX_REPLY_CHARS]
        end = max(cut.rfind("۔"), cut.rfind("."), cut.rfind("?"), cut.rfind("؟"))
        t = cut[:end + 1] if end > 50 else cut
    return t


def mask_pii(text: str) -> str:
    """03001234567 → 0300***4567, for logs and traces."""
    return re.sub(r"(\+?92|0)(3\d{2})[\s-]?\d{3}[\s-]?(\d{4})", r"\g<1>\g<2>***\g<3>", str(text))
