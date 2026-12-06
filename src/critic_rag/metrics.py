"""Answer EM/F1 compatible with HotpotQA's hotpot_evaluate_v1.py.

Behavioral reference (independent implementation, answer metrics only):
https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py
In particular, punctuation is ASCII, articles are English, and empty-token F1 is 0.
"""

import re
import string
from collections import Counter

from .models import AnswerMetrics

_PUNCTUATION = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_CATEGORICAL = frozenset(("yes", "no", "noanswer"))


def normalize_answer(answer: str) -> str:
    no_punctuation = answer.lower().translate(_PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", no_punctuation).split())


def exact_match_score(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def token_f1_score(prediction: str, reference: str) -> float:
    predicted, expected = map(normalize_answer, (prediction, reference))
    if predicted != expected and (predicted in _CATEGORICAL or expected in _CATEGORICAL):
        return 0.0
    predicted_tokens, expected_tokens = predicted.split(), expected.split()
    overlap = sum((Counter(predicted_tokens) & Counter(expected_tokens)).values())
    if not overlap:
        return 0.0
    # Algebraically identical to the harmonic mean of precision and recall.
    return 2.0 * overlap / (len(predicted_tokens) + len(expected_tokens))


def score_answer(prediction: str, reference: str) -> AnswerMetrics:
    return AnswerMetrics(
        em=exact_match_score(prediction, reference),
        f1=token_f1_score(prediction, reference),
    )
