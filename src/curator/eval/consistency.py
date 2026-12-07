"""Do the judges agree with themselves? Counts over repeated answers to one unchanged question.

``curator.selfcheck`` asks a judge the same question several times, and
``curator.selfcheck.load_check`` reads the answers back, one record per answer. The question never
changes between answers, so any difference between them is the judge's own: noise, not a
reaction to a rewrite.

- Phase 2 step 3, the editor (D35): ``clean_counts`` and ``section_counts``, over repeated
  reviews of one draft.
- Phase 2 step 4, the grader (D36): ``score_counts`` and ``gate_counts``, over repeated gradings
  of one case report.
"""

from curator.config import GradeThresholds
from curator.schemas import ChecklistSection, Grading

SCORES = [
    "case_presentation_score",
    "integrative_reasoning_score",
    "transparency_score",
    "images_usefulness_score",
]

SECTIONS = [section.value for section in ChecklistSection]


def clean_counts(reviews: list[dict]) -> dict[str, dict[str, int]]:
    """Count how many reviews are clean, and how many have concerns, for each draft."""
    result = {}

    for review in reviews:
        if "error" not in review and review["verdict"]:
            if review["source"] not in result:
                result[review["source"]] = {"clean": 0, "flagged": 0}

            if not review["verdict"]["concerns"]:
                result[review["source"]]["clean"] += 1
            else:
                result[review["source"]]["flagged"] += 1

    return result


def section_counts(reviews: list[dict]) -> dict[str, dict[str, int]]:
    """How many reviews flagged each section, for each draft."""
    result = {}

    for review in reviews:
        if "error" not in review and review["verdict"]:
            if review["source"] not in result:
                result[review["source"]] = dict.fromkeys(SECTIONS, 0)

            sections = {concern["section"] for concern in review["verdict"]["concerns"]}
            for section in sections:
                result[review["source"]][section] += 1

    return result


def score_counts(records: list[dict]) -> dict[str, dict[str, dict[int, int]]]:
    """Count how often each value comes up, for each of the four scores of each case report.

    Skips gradings that errored, and gradings that say "not a case report": their scores are
    undefined and must not be read.
    """
    result = {}

    for record in records:
        if "error" not in record and record["grading"]["is_case_report"]:
            if record["source"] not in result:
                result[record["source"]] = {score: {} for score in SCORES}

            for score in SCORES:
                value = record["grading"][score]

                if value not in result[record["source"]][score]:
                    result[record["source"]][score][value] = 0
                result[record["source"]][score][value] += 1

    return result


def gate_counts(records: list[dict], thresholds: GradeThresholds) -> dict[str, dict[str, int]]:
    """Count how many gradings pass ``thresholds``, and how many fail, for each case report.

    Skips gradings that errored. A grading that says "not a case report" fails, as in the run.
    """
    result = {}

    for record in records:
        if "error" not in record:
            if record["source"] not in result:
                result[record["source"]] = {"pass": 0, "fail": 0}

            if thresholds.passes(Grading.model_validate(record["grading"])):
                result[record["source"]]["pass"] += 1
            else:
                result[record["source"]]["fail"] += 1

    return result
