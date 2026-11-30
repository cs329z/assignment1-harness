import json
import re  # Added missing regex import

# Removed invalid 'from types import dict' import

from cs329z_hw1.types import Email, LMCallable, Message

PROMPT = (
    "You classify one email for its recipient into exactly one category:\n"
    "- urgent: requires immediate attention or time-sensitive action\n"
    "- normal: relevant work/personal email that is not time-critical\n"
    "- ignore: spam, marketing, automated newsletters, or irrelevant noise\n"
    'Respond in JSON with exactly two keys: {"category": "...", "reason": "..."}.\n'
    'The "category" must be one of "urgent", "normal", or "ignore", and '
    '"reason" must be a brief one-sentence explanation.'
)

VALID_CATEGORIES = {"urgent", "normal", "ignore"}
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)

def run_priority(email: Email, lm: LMCallable) -> dict:

    messages = [
        {
            "role": "system",
            "content": PROMPT,
        },
        {
            "role": "user",
            "content": f"Here is the email:\n{email}",
        },
    ]
    raw_reply = lm(messages)
    text = (raw_reply or "").strip()
    cleaned = _FENCE_RE.sub("", text).strip()
    try:
        reply = json.loads(cleaned)
        if (
            isinstance(reply, dict)
            and isinstance(reply.get("category"), str)
            and isinstance(reply.get("reason"), str)
        ):
            category = reply["category"].strip().lower()
            reason = reply["reason"].strip()
            if category in VALID_CATEGORIES:
                return {
                    "category": category,
                    "reason": reason,
                }
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    return {
        "category": "unknown",
        "reason": text or "The model response could not be parsed into a valid classification.",
    }
