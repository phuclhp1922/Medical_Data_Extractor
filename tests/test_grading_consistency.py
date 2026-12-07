"""Tests for the grader half of ``eval/consistency.py``: does the grader agree with itself?

Two counts over a grader check's answers, one answer per case (Phase 2 step 4, D36):

- ``score_counts(gradings) -> dict[str, dict[str, dict[int, int]]]``: for each case and each of
  the four scores, how many gradings gave each value. Only values that occur are keys:
  ``{"case_presentation_score": {4: 3, 5: 2}, ...}``.
- ``gate_counts(gradings, thresholds) -> dict[str, dict[str, int]]``: for each case, how many
  gradings pass ``thresholds`` and how many fail, as ``{"pass": n, "fail": n}``. The bar is an
  argument, so ≥3, ≥4, ≥5 or a different bar per score are all one function. Use the project's
  own rule, ``thresholds.passes(grading)``; it takes a ``Grading``, so build one from the dict
  with ``Grading.model_validate(record["grading"])``.

Both are keyed by ``source``. A grading that errored is skipped by both, because an error is not
an answer. A grading with ``is_case_report=False`` is skipped by ``score_counts`` only: its four
scores are undefined and must not be read (``Grading``'s docstring). ``gate_counts`` still counts
it, as a fail (D36).

Bars to test with: ``GradeThresholds()`` is the run's own gate, every score ≥3, and ``at_least(4)``
below makes every score ≥4. Both also require a differential and a final diagnosis.

No corpus, no API. Records here are small hand-built dicts carrying only the keys these counts
read, shaped like what ``curator.selfcheck.load_check`` returns for a grader check.

**Note on authorship.** The agent wrote these helpers. The two functions in ``consistency.py``,
and every ``assert`` here, are yours.
"""

from curator.config import GradeThresholds
from curator.eval.consistency import gate_counts, score_counts

#: The four scores, as the counts report them, in the order ``grading()`` takes them.
SCORES = [
    "case_presentation_score",
    "integrative_reasoning_score",
    "transparency_score",
    "images_usefulness_score",
]


# --------------------------------------------------------------------------------------
# Building records
# --------------------------------------------------------------------------------------


def grading(
    scores: tuple[int, int, int, int] = (4, 4, 4, 4),
    source: str = "case-1",
    repeat: int = 0,
    *,
    is_case_report: bool = True,
    differential: bool = True,
    final: bool = True,
) -> dict:
    """One finished grading, with ``scores`` in the order of ``SCORES``.

    ``grading((5, 4, 4, 5))`` is presentation 5, reasoning 4, transparency 4, images 5. A score
    outside 1 to 5, or not exactly four of them, raises ``ValueError``.
    """
    if len(scores) != len(SCORES) or not all(1 <= score <= 5 for score in scores):
        raise ValueError(f"{scores}: need four scores, each 1 to 5")
    return {
        "source": source,
        "draft": None,
        "repeat": repeat,
        "grading": {
            "think": "stub",
            "is_case_report": is_case_report,
            **dict(zip(SCORES, scores, strict=True)),
            "differential_diagnosis_present": differential,
            "final_diagnosis_present": final,
        },
    }


def errored(source: str = "case-1", repeat: int = 0) -> dict:
    """One grading whose call raised: it has ``error`` and no ``grading``."""
    return {
        "source": source,
        "draft": None,
        "repeat": repeat,
        "error": {"type": "RefusalError", "message": "stub"},
    }


def gradings_of(rounds: list[tuple[int, int, int, int] | None], source: str = "case-1") -> list:
    """All the gradings of one case, one per entry of ``rounds``, numbered 0, 1, 2, ...

    Each entry is four scores; ``None`` stands for a grading that errored.
    ``gradings_of([(4, 4, 4, 4), (4, 4, 3, 4), None])`` is three gradings: all 4s, transparency
    down to 3, errored.
    """
    if not rounds:
        raise ValueError("a case in a check has at least one grading")
    return [
        errored(source, repeat) if scores is None else grading(scores, source, repeat)
        for repeat, scores in enumerate(rounds)
    ]


def at_least(score: int) -> GradeThresholds:
    """A bar of ``score`` on all four scores, still requiring both diagnoses."""
    return GradeThresholds(
        case_presentation_score=score,
        images_usefulness_score=score,
        integrative_reasoning_score=score,
        transparency_score=score,
    )


# --------------------------------------------------------------------------------------
#   score_counts  one case worked out by hand first; each score's counts add up to the number
#                 of gradings that did not error and are case reports; a grading with
#                 is_case_report=False adds nothing
#   gate_counts   the same gradings at GradeThresholds() and at at_least(4) give different
#                 answers; pass + fail == gradings that did not error; a grading with
#                 is_case_report=False fails at any bar
#   both          two cases in one list keep their counts apart; an errored grading changes
#                 nothing
# --------------------------------------------------------------------------------------


def test_score_counts():
    """One case worked out by hand: three gradings, one errored, so each score's counts add up
    to two.
    """
    records = gradings_of(
        [
            (4, 4, 4, 4),
            (4, 4, 3, 4),
            None
        ]
    )
    assert score_counts(records) == {
        "case-1": {
            "case_presentation_score": {4: 2},
            "integrative_reasoning_score": {4: 2},
            "transparency_score": {4: 1, 3: 1},
            "images_usefulness_score": {4: 2}
        }
    }


def test_gate_counts():
    """The same gradings at GradeThresholds() and at at_least(4) give different answers: a 3
    passes the run's gate of 3 and fails a bar of 4.
    """
    records = gradings_of(
        [
            (4, 4, 4, 4),
            (4, 4, 3, 4),
            None
        ]
    )

    assert gate_counts(records, GradeThresholds()) == {
        "case-1": {"pass": 2, "fail": 0}
    }

    assert gate_counts(records, at_least(4)) == {
        "case-1": {"pass": 1, "fail": 1}
    }


def test_not_case_report_counts():
    """A grading with is_case_report=False adds nothing to score_counts, but fails gate_counts."""
    records = gradings_of(
        [
            (4, 4, 4, 4),
            (4, 4, 3, 4),
            None
        ]
    )
    records[1]["grading"]["is_case_report"] = False

    assert score_counts(records) == {
        "case-1": {
            "case_presentation_score": {4: 1},
            "integrative_reasoning_score": {4: 1},
            "transparency_score": {4: 1},
            "images_usefulness_score": {4: 1}
        }
    }

    assert gate_counts(records, GradeThresholds()) == {
        "case-1": {"pass": 1, "fail": 1}
    }


def test_two_cases_counts():
    """Two cases in one list, three gradings each with one errored, keep their counts apart."""
    records = gradings_of(
        [
            (4, 4, 4, 4),
            (4, 4, 3, 4),
            None
        ],
        source="case-1"
    ) + gradings_of(
        [
            (5, 5, 5, 5),
            (5, 5, 5, 5),
            None
        ],
        source="case-2"
    )

    assert score_counts(records) == {
        "case-1": {
            "case_presentation_score": {4: 2},
            "integrative_reasoning_score": {4: 2},
            "transparency_score": {4: 1, 3: 1},
            "images_usefulness_score": {4: 2}
        },
        "case-2": {
            "case_presentation_score": {5: 2},
            "integrative_reasoning_score": {5: 2},
            "transparency_score": {5: 2},
            "images_usefulness_score": {5: 2}
        }
    }

    assert gate_counts(records, GradeThresholds()) == {
        "case-1": {"pass": 2, "fail": 0},
        "case-2": {"pass": 2, "fail": 0}
    }
