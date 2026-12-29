import re
from cs329z_hw1.types import Email, LMCallable

# Keep this system prompt identical across calls so provider prompt caching applies.
SYSTEM_PROMPT = """You are an email priority classifier. Classify the email from the point of view of the person it is addressed to, at the time it was sent.

A working day is Monday to Friday, counted from the email's date.

Categories:
- urgent: Asks the recipient to do something, or reports a live problem the recipient is responsible for, and the action is needed the same day, the next working day, or by a stated deadline at most two working days away.
- normal: Mail written for this recipient or a small working group, with no deadline in the next two working days: status updates, questions, documents for review, scheduling, and personal notes from people the recipient knows.
- ignore: Mail the recipient can leave unread: advertising, newsletters, announcements to large employee lists, and automated notifications that ask nothing of the recipient.

Important rules:
- Wording alone does not decide the label. A mass mailing that says "act now" is ignore.
- An email with "URGENT" in the subject that asks nothing of the recipient is not urgent.
- An automated notice that asks this recipient to act is normal, or urgent if its deadline is within two working days.

Respond in exactly this two-line format:
CATEGORY: <urgent|normal|ignore>
REASON: <one concise sentence explaining why>"""

_VALID_LABELS = ("urgent", "normal", "ignore")
_LABEL_RE = re.compile(r"\b(urgent|normal|ignore)\b", re.IGNORECASE)
_CATEGORY_LINE_RE = re.compile(
    r"^\s*CATEGORY\s*:\s*(urgent|normal|ignore)\b",
    re.IGNORECASE | re.MULTILINE,
)
_REASON_LINE_RE = re.compile(
    r"^\s*REASON\s*:\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)


def _format_email(email: Email) -> str:
    """Safely format an Email dict without modifying it."""
    sender = email.get("from") or "(unknown)"
    to_list = email.get("to") or []
    recipients = ", ".join(to_list) if isinstance(to_list, list) else str(to_list)
    if not recipients:
        recipients = "(none)"
    date = email.get("date") or "(unknown)"
    subject = email.get("subject") or "(no subject)"
    body = email.get("body") or ""

    return (
        f"Date: {date}\n"
        f"From: {sender}\n"
        f"To: {recipients}\n"
        f"Subject: {subject}\n\n"
        f"{body}"
    )


def _parse_reply(reply: str) -> dict[str, str]:
    """Defensively parse any LM reply into {category, reason}."""
    text = (reply or "").strip()
    if not text:
        return {"category": "unknown", "reason": "Model returned an empty response."}

    # 1. Prefer the structured CATEGORY: line if present
    cat_match = _CATEGORY_LINE_RE.search(text)
    if cat_match:
        category = cat_match.group(1).lower()
    else:
        # 2. Fallback for scripted/unstructured replies: find any valid label word
        label_match = _LABEL_RE.search(text)
        category = label_match.group(1).lower() if label_match else "unknown"

    # Extract reason line if present, otherwise use the cleaned reply text
    reason_match = _REASON_LINE_RE.search(text)
    if reason_match and reason_match.group(1).strip():
        reason = reason_match.group(1).strip()
    else:
        reason = " ".join(text.split()) or "No reason provided."

    if category not in _VALID_LABELS:
        category = "unknown"

    return {"category": category, "reason": reason}


def classify_priority(email: Email, lm: LMCallable) -> dict[str, str]:
    """Classify one email for its recipient using a single LM call."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _format_email(email)},
    ]
    try:
        reply = lm(messages)
    except Exception as exc:
        return {
            "category": "unknown",
            "reason": f"Model call failed: {type(exc).__name__}: {exc}",
        }

    return _parse_reply(reply)