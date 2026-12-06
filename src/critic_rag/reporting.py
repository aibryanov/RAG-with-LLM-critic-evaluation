"""Paired summaries: failed questions are counted, never filled with fake answers."""

from typing import Any, Iterable

from .models import RunResult


def summarize(results: Iterable[RunResult]) -> dict[str, Any]:
    results = list(results)
    successful = [result for result in results if result.status == "ok"]
    variants = {}
    for branch in ("A", "B", "C"):
        n = len(successful)
        variants[branch] = {
            "n": n,
            "mean_em": sum(row.metrics[branch].em for row in successful) / n if n else None,
            "mean_f1": sum(row.metrics[branch].f1 for row in successful) / n if n else None,
            "incorrect_to_correct": sum(
                row.metrics["A"].em == 0 and row.metrics[branch].em == 1 for row in successful
            ),
            "correct_to_incorrect": sum(
                row.metrics["A"].em == 1 and row.metrics[branch].em == 0 for row in successful
            ),
        }
    return {
        "attempted": len(results),
        "successful": len(successful),
        "errors": len(results) - len(successful),
        "variants": variants,
        "mean_f1_C_minus_B": (
            variants["C"]["mean_f1"] - variants["B"]["mean_f1"] if successful else None
        ),
        "metric_scale": "0..1",
        "aggregation": "complete A/B/C pairs only; any error makes the run unsuccessful",
    }
