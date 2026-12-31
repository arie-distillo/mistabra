"""One plain sentence for a report: did every check pass, and if not, which ones."""
from __future__ import annotations


def verdict(text: str) -> str:
    rows = [r for r in text.splitlines() if r.startswith("|")]
    failed = [r.split("|")[1].strip() for r in rows if "**not passed**" in r]
    n = len(failed) + sum(r.rstrip(" |").endswith("| passed") for r in rows)
    if "**Not complete" in text:
        return "RESULT: not complete, some questions failed. Run it again before reading the checks."
    if failed:
        return f"RESULT: {len(failed)} of {n} checks FAILED: {'; '.join(failed)}."
    return f"RESULT: all {n} checks passed." + (" One part is for you to judge, see below." if "for you to judge" in text else "")


def with_verdict(text: str) -> str:
    """The report with its verdict right under the title."""
    title, rest = text.split("\n", 1)
    return f"{title}\n\n**{verdict(text)}**\n{rest}"
