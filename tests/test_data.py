import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from critic_rag.data import has_all_supporting_facts, load_examples, prepare_examples
from critic_rag.models import Fragment, SupportingFact

ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def setUp(self):
        self.examples = load_examples(ROOT / "data/demo.jsonl")

    def test_coverage_filters_selected_context_without_adding_gold_fragments(self):
        original = self.examples[0]
        # Same title but only sentence 1 selected; the annotated sentence 0 is absent.
        selected = replace(original, fragments=(
            Fragment(original.fragments[0].title, ("An unrelated sentence.",), (1,)),
            *original.fragments[1:],
        ))
        self.assertFalse(has_all_supporting_facts(selected))
        prepared = prepare_examples([selected, self.examples[1]])
        self.assertEqual(prepared.excluded_ids, (selected.id,))
        self.assertEqual(prepared.evaluation, (self.examples[1],))
        self.assertEqual(selected.fragments[0].sentence_ids, (1,))

    def test_original_sentence_indices_survive_selection(self):
        example = replace(
            self.examples[0],
            fragments=(Fragment("Chosen", ("Sentence at original position 7.",), (7,)),),
            supporting_facts=(SupportingFact("Chosen", 7),),
        )
        self.assertTrue(has_all_supporting_facts(example))
        self.assertFalse(has_all_supporting_facts(replace(
            example, supporting_facts=(SupportingFact("Chosen", 0),)
        )))

    def test_id_split_is_repeatable_disjoint_and_independent_of_input_order(self):
        a = prepare_examples(self.examples, tuning_size=1, seed=42)
        b = prepare_examples(reversed(self.examples), tuning_size=1, seed=42)
        self.assertEqual(a, b)
        self.assertTrue({row.id for row in a.tuning}.isdisjoint(row.id for row in a.evaluation))
        self.assertEqual(len(a.tuning) + len(a.evaluation), len(self.examples))

    def test_invalid_split_and_duplicate_ids_rejected(self):
        for examples, size in ((self.examples, -1), (self.examples, 4), ([], 0),
                               ([self.examples[0], self.examples[0]], 0)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                prepare_examples(examples, size)

    def test_duplicate_ids_in_jsonl_rejected(self):
        line = (ROOT / "data/demo.jsonl").read_text(encoding="utf-8").splitlines()[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.jsonl"
            path.write_text(line + "\n" + line + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate question ID"):
                load_examples(path)
