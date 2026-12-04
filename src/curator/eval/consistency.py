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

from curator.schemas import ChecklistSection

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
