"""Scripted demonstration, not a model and not evidence for the hypothesis.

Stubs read only model prompts. They cannot access gold answers or supporting facts.
The deliberately mistaken judge in the fourth case also demonstrates regression.
"""

import json
from dataclasses import dataclass

from .models import GenerationSettings
from .prompts import EXPLANATION_MARKER, INPUT_MARKER


@dataclass(frozen=True)
class Script:
    draft: str
    verdict: str
    explanation: str
    revision_b: str
    revision_c: str


SCRIPTS = {
    "In which city is the publisher of Lantern Review based?": Script(
        "Alder Bay", "correct",
        "Lantern Review is published by Ember Press, which is based in Alder Bay.",
        "Alder Bay", "Alder Bay",
    ),
    "Who founded the laboratory where Mira Vale works?": Script(
        "Nora Reed", "incorrect",
        "Mira works at Brook Laboratory. Its founder is Ivo Reed, not Nora Reed.",
        "Ivo Reed", "Ivo Reed",
    ),
    "Which country is the university attended by Tessa Moor located in?": Script(
        "Veloria", "incorrect",
        "Tessa attended Oriole University in North Haven, which is in Lydora. "
        "Veloria belongs to the distractor about South Haven; answer with the country.",
        "North Haven", "Lydora",
    ),
    "Was the archive founded before the museum?": Script(
        "yes", "incorrect",
        "The museum predates the archive, so the order in the draft is reversed.",
        "no", "no",
    ),
}


def _read_request(prompt: str) -> tuple[dict, str]:
    _, marker, body = prompt.partition(INPUT_MARKER)
    if not marker:
        raise ValueError("Demo stub expected the project prompt format")
    payload, end = json.JSONDecoder().raw_decode(body)
    if payload["question"] not in SCRIPTS:
        raise ValueError("No scripted response for this question; supply real model adapters")
    return payload, body[end:]


class DemoGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, GenerationSettings]] = []

    def complete(self, prompt: str, settings: GenerationSettings) -> str:
        self.calls.append((prompt, settings))
        payload, suffix = _read_request(prompt)
        script = SCRIPTS[payload["question"]]
        if "draft" not in payload:
            return script.draft
        return script.revision_c if suffix.startswith(EXPLANATION_MARKER) else script.revision_b


class DemoJudge:
    def __init__(self) -> None:
        self.calls: list[tuple[str, GenerationSettings]] = []

    def complete(self, prompt: str, settings: GenerationSettings) -> str:
        self.calls.append((prompt, settings))
        payload, _ = _read_request(prompt)
        script = SCRIPTS[payload["question"]]
        return json.dumps({"verdict": script.verdict, "explanation": script.explanation})
