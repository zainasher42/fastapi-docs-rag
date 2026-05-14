"""Run the golden-set evals against an indexed corpus.

Requires:
  * Postgres up and migrated (`make migrate`)
  * Ingestion run at least once (`make ingest`)
  * OPENAI_API_KEY set

Usage:
  uv run python -m evals.run_evals

Writes a Markdown report to evals/last_run.md and exits non-zero if any
question fails.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from openai import AsyncOpenAI

from rag.config import get_settings
from rag.db import session_scope
from rag.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.retrieval.hybrid import hybrid_search
from rag.retrieval.types import RetrievedChunk

GOLDEN_PATH = Path(__file__).parent / "golden_set.json"
REPORT_PATH = Path(__file__).parent / "last_run.md"


RUBRIC_PROMPT = """\
You are grading whether a documentation answer satisfies a rubric. Reply ONLY
with a JSON object: {{"pass": true|false, "reason": "<one short sentence>"}}.

Rubric:
{rubric}

Question:
{question}

Answer to grade:
{answer}
"""


@dataclass
class Result:
    qid: str
    category: str
    question: str
    passed: bool
    answer: str
    citations: list[RetrievedChunk] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


async def _generate(client: AsyncOpenAI, model: str, question: str, chunks: list[RetrievedChunk]) -> str:
    user_prompt = build_user_prompt(question, chunks)
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


async def _judge_rubric(client: AsyncOpenAI, model: str, rubric: str, question: str, answer: str) -> tuple[bool, str]:
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": RUBRIC_PROMPT.format(
                    rubric=rubric, question=question, answer=answer
                ),
            }
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return False, f"judge returned invalid JSON: {raw[:80]}"
    return bool(data.get("pass", False)), str(data.get("reason", ""))


def _check_substrings(answer: str, must_contain: list[str]) -> tuple[bool, list[str]]:
    missing = [s for s in must_contain if s.lower() not in answer.lower()]
    return (not missing, [f"missing substring: {s!r}" for s in missing])


def _check_section_keywords(
    citations: list[RetrievedChunk], keywords: list[str]
) -> tuple[bool, list[str]]:
    if not citations:
        return False, ["no citations returned"]
    seen = " ".join(c.section_path for c in citations).lower()
    matched = any(kw.lower() in seen for kw in keywords)
    if matched:
        return True, []
    return False, [
        f"no citation section matched any of {keywords}; saw {[c.section_path for c in citations]}"
    ]


async def run_one(client: AsyncOpenAI, settings, q: dict) -> Result:
    async with session_scope() as session:
        chunks = await hybrid_search(session, client, q["question"])
    answer = await _generate(client, settings.generation_model, q["question"], chunks)

    reasons: list[str] = []
    passed = True

    if q.get("must_contain"):
        ok, msgs = _check_substrings(answer, q["must_contain"])
        passed &= ok
        reasons.extend(msgs)

    if q.get("expected_section_keywords"):
        ok, msgs = _check_section_keywords(chunks, q["expected_section_keywords"])
        passed &= ok
        reasons.extend(msgs)

    if q.get("rubric"):
        ok, reason = await _judge_rubric(
            client, settings.generation_model, q["rubric"], q["question"], answer
        )
        passed &= ok
        if not ok:
            reasons.append(f"rubric: {reason}")

    if q.get("must_not_invent_citations") and "don't have that" not in answer.lower():
        # On a negative test, refusing is mandatory.
        passed = False
        reasons.append("expected a refusal; system answered instead")

    return Result(
        qid=q["id"],
        category=q["category"],
        question=q["question"],
        passed=passed,
        answer=answer,
        citations=chunks,
        reasons=reasons,
    )


def _write_report(results: list[Result]) -> None:
    by_cat: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    lines = ["# Eval run", ""]
    lines.append("| Category | Pass | Total | Rate |")
    lines.append("| --- | --- | --- | --- |")
    for cat, rs in sorted(by_cat.items()):
        passed = sum(1 for r in rs if r.passed)
        rate = f"{passed / len(rs):.0%}"
        lines.append(f"| {cat} | {passed} | {len(rs)} | {rate} |")
    overall_pass = sum(1 for r in results if r.passed)
    lines.append(
        f"| **overall** | **{overall_pass}** | **{len(results)}** | "
        f"**{overall_pass / len(results):.0%}** |"
    )
    lines.append("")

    failures = [r for r in results if not r.passed]
    if failures:
        lines.append("## Failures")
        for r in failures:
            lines.append(f"### {r.qid} ({r.category})")
            lines.append(f"**Q:** {r.question}")
            lines.append("")
            for reason in r.reasons:
                lines.append(f"- {reason}")
            lines.append("")
            lines.append("**Answer (truncated):**")
            lines.append("")
            lines.append("```")
            lines.append(r.answer[:600])
            lines.append("```")
            lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


async def main() -> int:
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    questions = data["questions"]

    results: list[Result] = []
    for q in questions:
        print(f"running {q['id']}...", flush=True)
        results.append(await run_one(client, settings, q))

    _write_report(results)

    print("\n=== Summary ===")
    by_cat: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)
    for cat, rs in sorted(by_cat.items()):
        passed = sum(1 for r in rs if r.passed)
        print(f"  {cat:>12}: {passed}/{len(rs)}")

    overall_pass = sum(1 for r in results if r.passed)
    print(f"  {'overall':>12}: {overall_pass}/{len(results)}")
    print(f"\nReport: {REPORT_PATH}")

    return 0 if overall_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
