"""Tests for ``eval/consistency.py``: does the editor agree with itself about one unchanged draft?

Two counts over a check's reviews, one answer per draft (Phase 2 step 3, D35):

- ``clean_counts(reviews) -> dict[str, dict[str, int]]``: for each draft, how many of its reviews
  raised no concern (``"clean"``) and how many raised at least one (``"flagged"``).
- ``section_counts(reviews) -> dict[str, dict[str, int]]``: for each draft, how many of its
  reviews flagged each of the five sections. A section flagged twice in one review counts once.
  Every section is present, zeros included.

Both are keyed by ``source``: the check reviews one draft per case. A review that errored is
skipped by both, because an error is not a verdict.

No corpus, no API. Records here are small hand-built dicts carrying only the keys these counts
read, shaped like what ``curator.selfcheck.load_check`` returns.

**Note on authorship.** The agent wrote these helpers. The functions in ``consistency.py``, and
every ``assert`` here, are yours.
"""

from curator.eval.consistency import clean_counts, section_counts
from curator.schemas import ChecklistSection

CPQ = ChecklistSection.CASE_PRESENTATION_QUALITY.value
DR = ChecklistSection.DIAGNOSTIC_REASONING.value
FD = ChecklistSection.FINAL_DIAGNOSIS.value
HAL = ChecklistSection.HALLUCINATIONS.value
SF = ChecklistSection.SOURCE_FIDELITY.value

#: The five section names, as the counts report them.
SECTIONS = [section.value for section in ChecklistSection]

#: Reviews per draft in the planned check, and the default for every draft built here.
REPEATS = 5


# --------------------------------------------------------------------------------------
# Building records
# --------------------------------------------------------------------------------------


def review(sections: list[str], source: str = "case-1", draft: int = 4, repeat: int = 0) -> dict:
    """One finished review, flagging ``sections``, one concern per entry. ``[]`` is clean.

    A section name that is not one of the five raises ``ValueError``, so a typo in a test cannot
    build a review no editor could write.
    """
    unknown = set(sections) - set(SECTIONS)
    if unknown:
        raise ValueError(f"{sorted(unknown)}: not a checklist section")
    return {
        "source": source,
        "draft": draft,
        "repeat": repeat,
        "verdict": {
            "concerns": [{"section": section, "explanation": "stub"} for section in sections]
        },
    }


def errored(source: str = "case-1", draft: int = 4, repeat: int = 0) -> dict:
    """One review whose call raised: it has ``error`` and no ``verdict``."""
    return {
        "source": source,
        "draft": draft,
        "repeat": repeat,
        "error": {"type": "RefusalError", "message": "stub"},
    }


def reviews_of(rounds: list[list[str] | None], source: str = "case-1", draft: int = 4) -> list:
    """All the reviews of one draft, one per entry of ``rounds``, numbered 0, 1, 2, ...

    Each entry lists the sections that review flagged; ``None`` stands for a review that errored.
    ``reviews_of([[DR], [], [DR, DR], None, [SF]])`` is five reviews: flagged, clean, flagged
    with DR twice, errored, flagged.
    """
    if not rounds:
        raise ValueError("a draft in a check has at least one review")
    return [
        errored(source, draft, repeat) if sections is None
        else review(sections, source, draft, repeat)
        for repeat, sections in enumerate(rounds)
    ]


# --------------------------------------------------------------------------------------
# Your tests  [yours] -- what D35 asks to cover. Add
#   from curator.eval.consistency import clean_counts, section_counts
# once the two functions exist.
#   clean_counts    one draft with mixed verdicts, worked out by hand first; clean + flagged ==
#                   the number of reviews that did not error; an errored review changes nothing
#   section_counts  a section flagged twice in one review counts once; all five sections
#                   present even at zero; no count above the number of reviews
#   both            two drafts in one list keep their counts apart (they are keyed by source)
# --------------------------------------------------------------------------------------

def test_clean_counts():
    """One draft with mixed verdicts, worked out by hand first; clean + flagged == the number of
    reviews that did not error; an errored review changes nothing.
    """
    source = "case-1"
    draft = 4
    rounds = [[DR], [], [DR, DR], None, [SF]]
    reviews = reviews_of(rounds, source, draft)
    counts = clean_counts(reviews)
    assert counts == {source: {"clean": 1, "flagged": 3}}


def test_section_counts():
    """A section flagged twice in one review counts once; all five sections present even at zero;
    no count above the number of reviews.
    """
    source = "case-1"
    draft = 4
    rounds = [[DR], [], [DR, DR], None, [SF]]
    reviews = reviews_of(rounds, source, draft)
    counts = section_counts(reviews)
    assert counts == {
        source: {CPQ: 0, DR: 2, FD: 0, HAL: 0, SF: 1}
    }


def test_two_drafts():
    """Two drafts in one list keep their counts apart (they are keyed by source)."""
    source1 = "case-1"
    draft1 = 4
    rounds1 = [[DR], [], [DR, DR], None, [SF]]
    reviews1 = reviews_of(rounds1, source1, draft1)

    source2 = "case-2"
    draft2 = 3
    rounds2 = [[], [CPQ], None, [HAL, HAL], [FD]]
    reviews2 = reviews_of(rounds2, source2, draft2)

    reviews = reviews1 + reviews2

    counts_clean = clean_counts(reviews)
    assert counts_clean == {
        source1: {"clean": 1, "flagged": 3},
        source2: {"clean": 1, "flagged": 3},
    }

    counts_section = section_counts(reviews)
    assert counts_section == {
        source1: {CPQ: 0, DR: 2, FD: 0, HAL: 0, SF: 1},
        source2: {CPQ: 1, DR: 0, FD: 1, HAL: 1, SF: 0},
    }
