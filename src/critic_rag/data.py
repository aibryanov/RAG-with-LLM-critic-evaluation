"""Read already selected context, filter coverage, then split by question ID."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .models import Example, Fragment, SupportingFact


def load_examples(path: Path) -> list[Example]:
    examples = []
    ids = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                example = Example(
                    id=row["id"],
                    question=row["question"],
                    fragments=tuple(
                        Fragment(f["title"], tuple(f["sentences"]), tuple(f["sentence_ids"]))
                        for f in row["context"]
                    ),
                    answer=row["answer"],
                    supporting_facts=tuple(
                        SupportingFact(title, index) for title, index in row["supporting_facts"]
                    ),
                )
                if example.id in ids:
                    raise ValueError(f"Duplicate question ID: {example.id}")
                ids.add(example.id)
                examples.append(example)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not examples:
        raise ValueError(f"No examples in {path}")
    return examples


def has_all_supporting_facts(example: Example) -> bool:
    # Inspect the exact fragments subsequently rendered into prompts. Never add text.
    present = {
        (fragment.title, index)
        for fragment in example.fragments
        for index in fragment.sentence_ids
    }
    return bool(example.supporting_facts) and all(
        (fact.title, fact.sentence_id) in present for fact in example.supporting_facts
    )


@dataclass(frozen=True)
class PreparedData:
    tuning: tuple[Example, ...]
    evaluation: tuple[Example, ...]
    excluded_ids: tuple[str, ...]
    seed: int


def prepare_examples(
    examples: Iterable[Example], tuning_size: int = 0, seed: int = 42
) -> PreparedData:
    if tuning_size < 0:
        raise ValueError("tuning_size must be nonnegative")
    examples = sorted(examples, key=lambda item: item.id)
    if len({example.id for example in examples}) != len(examples):
        raise ValueError("Question IDs must be unique before splitting")
    eligible = [example for example in examples if has_all_supporting_facts(example)]
    excluded = tuple(example.id for example in examples if not has_all_supporting_facts(example))
    if tuning_size >= len(eligible):
        raise ValueError("Coverage filter / tuning split leaves no evaluation examples")
    random.Random(seed).shuffle(eligible)
    return PreparedData(
        tuple(eligible[:tuning_size]), tuple(eligible[tuning_size:]), excluded, seed
    )
