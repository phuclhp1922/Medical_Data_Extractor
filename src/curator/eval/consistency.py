"""Does the editor agree with itself? Two counts over repeated reviews of one unchanged draft.

Phase 2 step 3 (PLAN.md; D35). ``curator.selfcheck`` shows the editor each chosen draft several
times, and ``curator.selfcheck.load_check`` reads the reviews back, one record per review. The
draft never changes between its reviews, so any difference between them is the editor's own:
noise, not a reaction to a rewrite.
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
