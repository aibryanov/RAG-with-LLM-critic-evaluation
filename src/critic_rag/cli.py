"""Offline demo entry point, with incremental JSONL and explicit failure status."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional, TextIO

from .data import load_examples, prepare_examples
from .demo import DemoGenerator, DemoJudge
from .models import GenerationSettings, RunResult
from .pipeline import Experiment
from .prompts import PROMPT_VERSION
from .reporting import summarize


def _write_line(sink: TextIO, record: dict) -> None:
    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    sink.flush()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DEMONSTRATION ONLY: offline RAG A/B/C")
    parser.add_argument("--data", type=Path, default=Path("data/demo.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/demo.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tuning-size", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    judge_path = args.output.with_suffix(".judges.jsonl")
    summary_path = args.output.with_suffix(".summary.json")
    paths = [path.resolve() for path in (args.data, args.output, judge_path, summary_path)]
    if len(set(paths)) != len(paths):
        parser.error("Input, results, judge journal and summary must have distinct paths")
    try:
        examples = load_examples(args.data)
        prepared = prepare_examples(examples, args.tuning_size, args.seed)
        evaluation = prepared.evaluation[:args.limit]
        settings = GenerationSettings(seed=args.seed)
        generator, judge = DemoGenerator(), DemoJudge()
        experiment = Experiment(generator, judge, settings, settings)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results = []
        with args.output.open("w", encoding="utf-8") as sink, judge_path.open(
            "w", encoding="utf-8"
        ) as journal:

            def checkpoint(row: RunResult) -> None:
                _write_line(journal, {
                    "event": "judge_result",
                    "demonstration": True,
                    "id": row.id,
                    "draft": row.draft,
                    "verdict": row.verdict,
                    "explanation": row.explanation,
                    "judge_raw": row.judge_raw,
                })

            for example in evaluation:
                row = experiment.run_example(example, demonstration=True, checkpoint=checkpoint)
                results.append(row)
                _write_line(sink, row.to_dict())
        summary = summarize(results)
        summary.update({
            "demonstration": True,
            "prompt_version": PROMPT_VERSION,
            "generator": type(generator).__name__,
            "judge": type(judge).__name__,
            "generation_settings": asdict(settings),
            "judge_settings": asdict(settings),
            "data": str(args.data),
            "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "split": {
                "seed": prepared.seed,
                "tuning_ids": [example.id for example in prepared.tuning],
                "evaluation_ids": [example.id for example in evaluation],
                "eligible_evaluation_total": len(prepared.evaluation),
                "excluded_missing_support_ids": list(prepared.excluded_ids),
            },
            "files": {"results": str(args.output), "judges": str(judge_path)},
        })
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("ДЕМОНСТРАЦИОННЫЙ ПРОГОН: сценарные заглушки, не проверка гипотезы.")
        print(f"Вопросов: {summary['attempted']}; успешных: {summary['successful']}; ошибок: {summary['errors']}")
        print("Вариант   Mean EM   Mean F1   неверный→верный   верный→неверный")
        for variant, values in summary["variants"].items():
            em, f1 = values["mean_em"], values["mean_f1"]
            em_text = "N/A" if em is None else f"{em:.4f}"
            f1_text = "N/A" if f1 is None else f"{f1:.4f}"
            print(f"{variant:7}   {em_text:>7}   {f1_text:>7}   "
                  f"{values['incorrect_to_correct']:>15}   {values['correct_to_incorrect']:>15}")
        delta = summary["mean_f1_C_minus_B"]
        print("Средний F1 C − B: " + ("N/A" if delta is None else f"{delta:+.4f}"))
        print(f"JSONL: {args.output}\nСудья: {judge_path}\nСводка и ID разбиения: {summary_path}")
        if summary["errors"]:
            print("Прогон завершён с ошибками; см. записи status=error в JSONL.", file=sys.stderr)
            return 1
        return 0
    except (OSError, ValueError) as error:
        print(f"Ошибка прогона: {error}", file=sys.stderr)
        return 1
