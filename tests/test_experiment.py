import json
import unittest
from dataclasses import replace
from pathlib import Path

from critic_rag.data import load_examples
from critic_rag.demo import DemoGenerator, DemoJudge
from critic_rag.models import GenerationSettings
from critic_rag.pipeline import Experiment, JudgeOutputError, parse_judge_output
from critic_rag.prompts import ANSWER_FORMAT, EXPLANATION_MARKER
from critic_rag.reporting import summarize

ROOT = Path(__file__).resolve().parents[1]


class FixedModel:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, prompt, settings):
        self.calls.append((prompt, settings))
        return self.response


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.examples = {row.id: row for row in load_examples(ROOT / "data/demo.jsonl")}
        self.generator, self.judge = DemoGenerator(), DemoJudge()
        self.settings = GenerationSettings(seed=17, max_tokens=123)
        self.experiment = Experiment(self.generator, self.judge, self.settings)

    def test_correct_draft_has_no_revisions(self):
        row = self.experiment.run_example(self.examples["demo-correct"])
        self.assertEqual(row.status, "ok")
        self.assertEqual(row.calls, {"draft": 1, "judge": 1, "B": 0, "C": 0})
        self.assertEqual(len(self.generator.calls), 1)
        self.assertEqual(len(self.judge.calls), 1)
        self.assertEqual(set(row.answers.values()), {row.draft})

    def test_incorrect_is_one_judge_and_one_revision_per_variant(self):
        checkpoints = []

        def checkpoint(row):
            self.assertEqual(len(self.generator.calls), 1)
            checkpoints.append((row.draft, row.verdict, row.explanation))

        row = self.experiment.run_example(self.examples["demo-explanation"], checkpoint=checkpoint)
        self.assertEqual(row.status, "ok")
        self.assertEqual(row.calls, {"draft": 1, "judge": 1, "B": 1, "C": 1})
        self.assertEqual(len(self.generator.calls), 3)
        self.assertEqual(len(self.judge.calls), 1)
        self.assertEqual(checkpoints, [(row.draft, row.verdict, row.explanation)])
        self.assertEqual(row.prompts["C"], row.prompts["B"] + EXPLANATION_MARKER + row.explanation)
        self.assertNotIn(row.explanation, row.prompts["B"])
        self.assertNotIn(row.explanation, row.prompts["draft"])
        self.assertTrue(all(settings is self.settings for _, settings in self.generator.calls))
        for branch in ("B", "C"):
            self.assertIn(ANSWER_FORMAT, row.prompts[branch])
            self.assertIn('"draft": "Veloria"', row.prompts[branch])
        self.assertNotIn('"draft": "North Haven"', row.prompts["C"])

    def test_annotations_and_question_id_never_reach_models(self):
        original = self.examples["demo-explanation"]
        example = replace(original, id="SECRET_ID", answer="SECRET_GOLD_ANSWER")
        row = self.experiment.run_example(example)
        self.assertEqual(row.status, "ok")
        for prompt, _ in self.generator.calls + self.judge.calls:
            self.assertNotIn("SECRET_", prompt)
            self.assertNotIn("supporting_facts", prompt)
            self.assertNotIn('"answer":', prompt)
            body = prompt.split("Входные данные (JSON):\n", 1)[1]
            payload = json.JSONDecoder().raw_decode(body)[0]
            self.assertLessEqual(set(payload), {"question", "context", "draft"})

    def test_invalid_judge_is_recorded_without_correct_fallback(self):
        judge = FixedModel('{"verdict": "maybe", "explanation": "uncertain"}')
        row = Experiment(self.generator, judge).run_example(self.examples["demo-repair"])
        self.assertEqual(row.status, "error")
        self.assertEqual(row.error["type"], "JudgeOutputError")
        self.assertEqual(row.error["stage"], "judge")
        self.assertIsNone(row.verdict)
        self.assertIsNone(row.answers["B"])
        self.assertIsNone(row.answers["C"])
        self.assertEqual(row.answers["A"], row.draft)
        self.assertEqual(row.judge_raw, judge.response)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(len(self.generator.calls), 1)

    def test_parser_rejects_malformed_contracts(self):
        invalid = [
            "not JSON", "[]", "null", '"correct"',
            '{"verdict":"correct"}',
            '{"verdict":"correct","explanation":""}',
            '{"verdict":"incorrect","explanation":"   "}',
            '{"verdict":"correct","explanation":12}',
            '{"verdict":true,"explanation":"text"}',
            '{"verdict":"correct","explanation":"ok","extra":1}',
            '{"verdict":"incorrect","verdict":"correct","explanation":"ok"}',
            '```json\n{"verdict":"correct","explanation":"ok"}\n```',
            None,
        ]
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(JudgeOutputError):
                parse_judge_output(raw)

    def test_generator_failure_does_not_trigger_retries(self):
        class FailingGenerator(FixedModel):
            def complete(self, prompt, settings):
                if self.calls:
                    self.calls.append((prompt, settings))
                    raise RuntimeError("revision unavailable")
                return super().complete(prompt, settings)

        generator = FailingGenerator("Veloria")
        row = Experiment(generator, self.judge).run_example(self.examples["demo-explanation"])
        self.assertEqual(row.status, "error")
        self.assertEqual(row.error["stage"], "B")
        self.assertEqual(row.calls, {"draft": 1, "judge": 1, "B": 1, "C": 0})
        self.assertEqual(len(self.judge.calls), 1)

    def test_demo_summary_includes_improvements_and_regressions(self):
        results = [self.experiment.run_example(row) for row in self.examples.values()]
        summary = summarize(results)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["mean_f1_C_minus_B"], 0.25)
        self.assertEqual(summary["variants"]["A"]["mean_em"], 0.5)
        self.assertEqual(summary["variants"]["B"]["incorrect_to_correct"], 1)
        self.assertEqual(summary["variants"]["C"]["incorrect_to_correct"], 2)
        self.assertEqual(summary["variants"]["B"]["correct_to_incorrect"], 1)
        self.assertEqual(summary["variants"]["C"]["correct_to_incorrect"], 1)

    def test_failed_rows_are_excluded_from_all_three_paired_means(self):
        good = self.experiment.run_example(self.examples["demo-correct"])
        bad = Experiment(self.generator, FixedModel("broken")).run_example(self.examples["demo-repair"])
        summary = summarize([good, bad])
        self.assertEqual(summary["errors"], 1)
        self.assertTrue(all(row["n"] == 1 for row in summary["variants"].values()))
        empty = summarize([bad])
        self.assertIsNone(empty["mean_f1_C_minus_B"])
        self.assertIsNone(empty["variants"]["A"]["mean_em"])
