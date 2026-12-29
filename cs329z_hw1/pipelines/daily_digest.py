"""Daily email digest pipeline built on top of priority classification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

from cs329z_hw1.pipelines.priority import classify_priority
from cs329z_hw1.types import Email, LMCallable

# Bound total in-flight LLM calls across concurrent daily_digest invocations
# (the live test suite runs 5 days in parallel).
_API_SEMAPHORE = threading.Semaphore(6)
_MAX_WORKERS = 6

_PRIORITY_RANK = {"urgent": 2, "normal": 1, "ignore": 0}

_URGENT_BODY_CHARS = 600
_NORMAL_BODY_CHARS = 200

DIGEST_SYSTEM_PROMPT = """You write concise morning email digests for a busy employee.

Requirements:
- Keep the entire digest between 120 and 240 words. NEVER exceed 260 words.
- Start with an "Urgent" section covering every urgent item. For each urgent item, state what action or issue it is and include the exact name of every company, project, site, or key system mentioned in that item.
- Follow with a brief "Normal" section (if any normal items are provided). Compress normal items aggressively—one short bullet or grouped sentence is enough—so you never run out of space or omit urgent names.
- Use only the information provided below. Do not invent facts or add filler greetings/sign-offs."""


def _clean_snippet(text: str, limit: int) -> str:
    """Collapse whitespace and trim a body snippet to ``limit`` characters."""
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rsplit(" ", 1)[0] + "..."


def _classify_one(email: Email, lm: LMCallable) -> tuple[Email, str, str]:
    with _API_SEMAPHORE:
        result = classify_priority(email, lm)
    category = result.get("category", "unknown")
    if category == "unknown":
        category = "normal"
    reason = result.get("reason", "")
    return email, category, reason


def _classify_all(emails: list[Email], lm: LMCallable) -> list[tuple[Email, str, str]]:
    if len(emails) <= 1:
        return [_classify_one(e, lm) for e in emails]
    workers = min(_MAX_WORKERS, len(emails))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda e: _classify_one(e, lm), emails))


def _aggregate_threads(
    classified: list[tuple[Email, str, str]],
) -> list[dict]:
    """Drop ignored emails, keep one item per thread (highest urgency), and sort."""
    threads: dict[str, dict] = {}
    for idx, (email, category, reason) in enumerate(classified):
        if category == "ignore":
            continue
        rank = _PRIORITY_RANK.get(category, 1)
        thread_key = str(email.get("thread_id") or email.get("id") or f"idx-{idx}")
        date_str = str(email.get("date") or "")

        existing = threads.get(thread_key)
        if existing is None:
            threads[thread_key] = {
                "email": email,
                "category": category,
                "reason": reason,
                "rank": rank,
                "date": date_str,
                "count": 1,
            }
        else:
            existing["count"] += 1
            # Promote the thread if this message has higher urgency,
            # or is newer at the same urgency level.
            if (rank, date_str) > (existing["rank"], existing["date"]):
                existing["email"] = email
                existing["category"] = category
                existing["reason"] = reason
                existing["rank"] = rank
                existing["date"] = date_str

    items = list(threads.values())
    items.sort(key=lambda item: (item["rank"], item["date"]), reverse=True)
    return items


def _format_items(items: list[dict]) -> str:
    """Render aggregated thread items for the final synthesis LLM call."""
    urgent = [it for it in items if it["category"] == "urgent"]
    normal = [it for it in items if it["category"] != "urgent"]

    lines: list[str] = []
    if urgent:
        lines.append(f"URGENT ITEMS ({len(urgent)}):")
        for i, it in enumerate(urgent, 1):
            lines.append(_format_single(i, it, _URGENT_BODY_CHARS))
        lines.append("")
    if normal:
        lines.append(f"NORMAL ITEMS ({len(normal)}):")
        for i, it in enumerate(normal, 1):
            lines.append(_format_single(i, it, _NORMAL_BODY_CHARS))
    return "\n".join(lines).strip()


def _format_single(index: int, item: dict, body_limit: int) -> str:
    email = item["email"]
    subject = (email.get("subject") or "").strip() or "(no subject)"
    sender = (email.get("from") or "").strip() or "(unknown)"
    count_note = f" [{item['count']} messages in thread]" if item["count"] > 1 else ""
    reason = (item["reason"] or "").strip()
    snippet = _clean_snippet(email.get("body") or "", body_limit)

    parts = [f"{index}. Subject: {subject}{count_note} | From: {sender}"]
    if reason:
        parts.append(f"   Priority reason: {reason}")
    if snippet:
        parts.append(f"   Excerpt: {snippet}")
    return "\n".join(parts)


def build_daily_digest(emails: list[Email], lm: LMCallable) -> str:
    """Build a concise morning digest from one calendar day's emails."""
    if not emails:
        return "No emails received today."

    classified = _classify_all(list(emails), lm)
    items = _aggregate_threads(classified)
    if not items:
        return "No urgent or normal emails require attention today."

    user_content = _format_items(items)
    messages = [
        {"role": "system", "content": DIGEST_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    with _API_SEMAPHORE:
        reply = lm(messages)

    return (reply or "").strip()
