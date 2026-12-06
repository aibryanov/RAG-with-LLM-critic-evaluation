"""One draft, one judge call, and at most one independent revision per branch."""

import json
from typing import Callable, Optional

from .metrics import score_answer
from .models import Example, GenerationSettings, JudgeResult, RunResult, TextModel
from .prompts import draft_prompt, judge_prompt, revision_prompt


class JudgeOutputError(ValueError):
    """The judge response does not satisfy the experiment's JSON contract."""


def _unique_keys(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise JudgeOutputError(f"Duplicate judge JSON key: {key}")
        result[key] = value
    return result


def parse_judge_output(raw: str) -> JudgeResult:
    if not isinstance(raw, str):
        raise JudgeOutputError("Judge response must be a JSON string")
    try:
        payload = json.loads(raw, object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as error:
        raise JudgeOutputError(f"Invalid judge JSON: {error.msg}") from error
    if not isinstance(payload, dict) or set(payload) != {"verdict", "explanation"}:
        raise JudgeOutputError("Judge JSON must contain exactly verdict and explanation")
    verdict, explanation = payload["verdict"], payload["explanation"]
    if not isinstance(verdict, str) or verdict not in ("correct", "incorrect"):
        raise JudgeOutputError("Judge verdict must be correct or incorrect")
    if not isinstance(explanation, str) or not explanation.strip():
        raise JudgeOutputError("Judge explanation must be a nonempty string")
    return JudgeResult(verdict, explanation)


class Experiment:
    def __init__(
        self,
        generator: TextModel,
        judge: TextModel,
        generation_settings: Optional[GenerationSettings] = None,
        judge_settings: Optional[GenerationSettings] = None,
    ) -> None:
        self.generator = generator
        self.judge = judge
        self.generation_settings = generation_settings or GenerationSettings()
        self.judge_settings = judge_settings or GenerationSettings()

    def run_example(
        self,
        example: Example,
        *,
        demonstration: bool = False,
        checkpoint: Optional[Callable[[RunResult], None]] = None,
    ) -> RunResult:
        result = RunResult(
            example.id,
            demonstration,
            generation_settings=self.generation_settings,
            judge_settings=self.judge_settings,
        )
        stage = "draft"

        def generate(branch: str, prompt: str) -> str:
            result.prompts[branch] = prompt
            result.calls[branch] += 1
            answer = self.generator.complete(prompt, self.generation_settings)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Generator response must be a nonempty string")
            return answer

        try:
            inputs = example.model_input
            result.draft = generate("draft", draft_prompt(inputs))
            result.answers["A"] = result.draft
            result.metrics["A"] = score_answer(result.draft, example.answer)
            stage = "judge"
            result.prompts["judge"] = judge_prompt(inputs, result.draft)
            result.calls["judge"] += 1
            result.judge_raw = self.judge.complete(result.prompts["judge"], self.judge_settings)
            judgment = parse_judge_output(result.judge_raw)
            result.verdict, result.explanation = judgment.verdict, judgment.explanation
            # Persist the shared diagnosis before either revision when a sink is supplied.
            if checkpoint is not None:
                stage = "checkpoint"
                checkpoint(result)
            if judgment.verdict == "correct":
                result.answers["B"] = result.answers["C"] = result.draft
            else:
                for branch, explanation in (("B", None), ("C", judgment.explanation)):
                    stage = branch
                    # C starts from the original draft, never from B's revised answer.
                    result.answers[branch] = generate(
                        branch, revision_prompt(inputs, result.draft, explanation)
                    )
            result.metrics = {
                branch: score_answer(answer, example.answer)
                for branch, answer in result.answers.items()
            }
            result.status = "ok"
        except Exception as error:
            # Preserve the draft, raw diagnosis, and attempted call counts. No fallback.
            result.error = {"stage": stage, "type": type(error).__name__, "message": str(error)}
        return result
