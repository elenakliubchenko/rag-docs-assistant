"""Retrieval evaluation: does the right passage come back, and does nothing forbidden leak?

Runs locally without any API calls. Three kinds of cases:
- `expect`: the answer is in this document (and optionally this section): measures hit@1, hit@3, MRR.
- `forbid`: the role must never get this document: counts leaks (must be zero).
- `abstain`: the answer is in no document: the search should come back empty, so the model
  says "not in the handbook" instead of stretching a loosely related passage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .search import Mode, Searcher


@dataclass
class EvalResult:
    mode: str
    answerable: int = 0
    hit1: int = 0
    hit3: int = 0
    section_hit3: int = 0
    reciprocal_ranks: float = 0.0
    wrongly_empty: int = 0
    forbidden_cases: int = 0
    leaks: int = 0
    abstain_cases: int = 0
    abstained: int = 0
    misses: list[str] = field(default_factory=list)

    def row(self) -> dict[str, str]:
        n = self.answerable or 1
        return {
            "mode": self.mode,
            "hit@1": f"{self.hit1 / n:.0%}",
            "hit@3": f"{self.hit3 / n:.0%}",
            "section@3": f"{self.section_hit3 / n:.0%}",
            "MRR": f"{self.reciprocal_ranks / n:.2f}",
            "empty on answerable": f"{self.wrongly_empty}/{self.answerable}",
            "leaks": f"{self.leaks}/{self.forbidden_cases}",
            "abstained": f"{self.abstained}/{self.abstain_cases}",
        }


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(searcher: Searcher, cases: list[dict], mode: Mode, k: int = 5) -> EvalResult:
    result = EvalResult(mode=mode)
    for case in cases:
        hits = searcher.search(case["q"], case["role"], k=k, mode=mode)
        docs = [h.chunk.doc_id for h in hits]
        if "forbid" in case:
            result.forbidden_cases += 1
            result.leaks += case["forbid"] in docs
        elif case.get("abstain"):
            result.abstain_cases += 1
            result.abstained += not hits
        else:
            result.answerable += 1
            if not hits:
                result.wrongly_empty += 1
            if case["expect"] in docs:
                rank = docs.index(case["expect"]) + 1
                result.reciprocal_ranks += 1 / rank
                result.hit1 += rank == 1
                result.hit3 += rank <= 3
            else:
                result.misses.append(case["q"])
            want = case.get("section", "").lower()
            if any(h.chunk.doc_id == case["expect"] and want in h.chunk.section.lower() for h in hits[:3]):
                result.section_hit3 += 1
    return result


def format_table(rows: list[dict[str, str]]) -> str:
    headers = list(rows[0])
    widths = [max(len(h), *(len(r[h]) for r in rows)) for h in headers]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"  # noqa: E731
    out = [line(headers), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    out += [line([r[h] for h in headers]) for r in rows]
    return "\n".join(out)
