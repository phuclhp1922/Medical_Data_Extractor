r"""Phase 2's tables, printed from the records on disk. Free: no API calls.

From the repo root, in cmd::

    .venv\Scripts\python.exe -m curator.eval.report batch-20261026T090213Z      steps 1, 2 and 5
    .venv\Scripts\python.exe -m curator.eval.report selfcheck-editor-<time>     step 3
    .venv\Scripts\python.exe -m curator.eval.report selfcheck-grader-<time>     step 4

The folder decides the report. A batch (it has ``batch.json``) prints its funnel, the retry-budget
curve and the convergence counts. A check (it has ``check.json``) prints the editor's or the
grader's agreement with itself, beside what the batch said about the same draft or case.

This module counts nothing of its own. The counts come from ``curve``, ``convergence`` and
``consistency``; here they are only laid out, with sums and ratios of what those return. Cases
are named by number, and no explanation or case text is printed: the corpus is copyrighted. The
output is plain ASCII, so cmd shows it correctly at any code page.
"""

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from curator.config import GradeThresholds
from curator.eval.consistency import (
    SCORES,
    SECTIONS,
    clean_counts,
    gate_counts,
    score_counts,
    section_counts,
)
from curator.eval.convergence import concern_trend, section_repeats
from curator.eval.curve import calls_at_cap, retry_budget_curve
from curator.records import DEFAULT_RUNS_DIR, MANIFEST_NAME, load_batch, summarise_usage
from curator.run import case_number, format_funnel
from curator.schemas import ChecklistSection, Grading, Role
from curator.selfcheck import CHECK_MANIFEST_NAME, EDITOR, load_check, read_check_manifest

#: Short names for the five sections, as the tests and DECISIONS write them.
SHORT = {
    ChecklistSection.SOURCE_FIDELITY.value: "SF",
    ChecklistSection.CASE_PRESENTATION_QUALITY.value: "CPQ",
    ChecklistSection.DIAGNOSTIC_REASONING.value: "DR",
    ChecklistSection.FINAL_DIAGNOSIS.value: "FD",
    ChecklistSection.HALLUCINATIONS.value: "HAL",
}

#: Column headings for the four scores, in the order of ``SCORES``.
SCORE_HEADINGS = ["presentation", "reasoning", "transparency", "images"]

#: The bars the grader check is recounted at: the run's own gate (>=3), then two stricter ones.
BARS = (3, 4, 5)

#: The roles in the order a case meets them.
ROLES = (Role.GRADER.value, Role.EXTRACTOR.value, Role.EDITOR.value)


def case_label(source: str) -> str:
    """A case by its number alone. A name without one is cut short: it is the article's title."""
    number = case_number(source)
    return str(number) if number is not None else f"{source[:12]}..."


def bar(score: int) -> GradeThresholds:
    """Every score at least ``score``, still requiring both diagnoses. ``bar(3)`` is the run's."""
    return GradeThresholds(
        case_presentation_score=score,
        integrative_reasoning_score=score,
        transparency_score=score,
        images_usefulness_score=score,
    )


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "-"


def _k(tokens: int) -> str:
    return f"{tokens / 1000:.1f}k"


def _sections_flagged(verdict: Mapping[str, Any]) -> str:
    """A verdict as ``clean``, or the short names of the sections it flagged, each once."""
    flagged = {concern["section"] for concern in verdict["concerns"]}
    if not flagged:
        return "clean"
    return ",".join(SHORT[section] for section in SECTIONS if section in flagged)


# --------------------------------------------------------------------------------------
# A batch: steps 1 and 2 (the funnel, step 5's table, comes from run.py)
# --------------------------------------------------------------------------------------


def format_curve(records: list[dict]) -> str:
    """Step 1: per cap, the cases passed and stopped, and the calls and tokens that cap pays for.

    Calls and tokens are every finished case's, cases that never entered the loop included:
    their grading is paid at any cap. Error records are skipped (D33).
    """
    finished = [record for record in records if "error" not in record]
    if not finished:
        return "STEP 1  Retry-budget curve\n  no finished cases"
    curve = retry_budget_curve(finished)
    run_cap = max(curve)
    entered = curve[0]["entered"]

    lines = [
        "STEP 1  Retry-budget curve",
        f"  {entered} of {len(finished)} finished case(s) entered the loop; pass rate is of those.",
        f"  Caps above {run_cap} are unknown, not zero: this run stopped there.",
        "",
        "  cap  passed  hit cap  pass rate  calls  calls per pass",
    ]
    for cap, row in curve.items():
        calls = sum(len(calls_at_cap(record, cap)) for record in finished)
        per_pass = f"{calls / row['passed']:.1f}" if row["passed"] else "-"
        lines.append(
            f"  {cap:>3}  {row['passed']:>6}  {row['hit_cap']:>7}"
            f"  {_share(row['passed'], entered):>9}  {calls:>5}  {per_pass:>14}"
        )

    lines += ["", "  tokens at each cap, input / output (cached input is inside input)"]
    lines.append("  cap" + "".join(f"  {role.lower():>17}" for role in ROLES))
    for cap in curve:
        totals = {role: [0, 0] for role in ROLES}
        for record in finished:
            for call in calls_at_cap(record, cap):
                totals[call["role"]][0] += call["input_tokens"] or 0
                totals[call["role"]][1] += call["output_tokens"] or 0
        lines.append(
            f"  {cap:>3}"
            + "".join(f"  {_k(tin) + ' / ' + _k(tout):>17}" for tin, tout in totals.values())
        )
    return "\n".join(line.rstrip() for line in lines)


def format_convergence(records: list[dict]) -> str:
    """Step 2: whether concerns shrink between reviews, and which sections keep coming back."""
    trend = concern_trend(records)
    repeats = section_repeats(records)
    steps = sum(trend.values())
    lines = [
        "STEP 2  Converging, or moving the goalposts?",
        f"  concerns from one review to the next, over {steps} step(s):"
        f"  fewer {trend['down']}, same {trend['flat']}, more {trend['up']}",
        "",
        f"  {'section':<25}  repeated  new  repeated share",
    ]
    total_repeated = total_new = 0
    for section in SECTIONS:
        repeated, new = repeats[section]["repeated"], repeats[section]["new"]
        total_repeated += repeated
        total_new += new
        share = _share(repeated, repeated + new)
        lines.append(f"  {section:<25}  {repeated:>8}  {new:>3}  {share:>14}")
    lines.append(
        f"  {'total':<25}  {total_repeated:>8}  {total_new:>3}"
        f"  {_share(total_repeated, total_repeated + total_new):>14}"
    )
    lines += [
        "",
        "  'repeated' is an upper bound: concerns are matched by section alone (D34).",
    ]
    return "\n".join(line.rstrip() for line in lines)


def format_batch(batch_dir: Path) -> str:
    """Everything Phase 2 reads off one batch: the funnel, then steps 1 and 2."""
    records = load_batch(batch_dir)
    return "\n\n".join(
        [format_funnel(batch_dir), format_curve(records), format_convergence(records)]
    )


# --------------------------------------------------------------------------------------
# A check: steps 3 and 4
# --------------------------------------------------------------------------------------


def _answers_line(manifest: Mapping[str, Any], answers: list[dict]) -> str:
    planned = len(manifest["targets"]) * manifest["repeats"]
    errored = sum(1 for answer in answers if "error" in answer)
    line = f"  answers: {len(answers) - errored} finished, {errored} errored, of {planned} planned"
    if len(answers) < planned:
        line += f"; {planned - len(answers)} not yet run (resume to finish)"
    return line


def _errors_by_source(answers: list[dict]) -> dict[str, int]:
    errors: dict[str, int] = {}
    for answer in answers:
        if "error" in answer:
            errors[answer["source"]] = errors.get(answer["source"], 0) + 1
    return errors


def format_editor_check(
    manifest: Mapping[str, Any], answers: list[dict], batch: Mapping[str, dict]
) -> str:
    """Step 3: per draft, how many reviews were clean, and how many flagged each section.

    ``batch`` maps each source to its batch record, for the verdict the run itself gave.
    """
    clean = clean_counts(answers)
    sections = section_counts(answers)
    errors = _errors_by_source(answers)
    lines = [
        f"STEP 3  Editor self-consistency: each draft reviewed {manifest['repeats']} times",
        _answers_line(manifest, answers),
        "",
        "  case  draft  batch said        clean  flagged  "
        + "".join(f"{SHORT[section]:>4}" for section in SECTIONS)
        + "  errored",
    ]
    split = 0
    for target in manifest["targets"]:
        source, draft = target["source"], target["draft"]
        record = batch.get(source)
        said = _sections_flagged(record["verdicts"][draft]) if record else "?"
        counts = clean.get(source, {"clean": 0, "flagged": 0})
        per_section = sections.get(source, dict.fromkeys(SECTIONS, 0))
        if counts["clean"] and counts["flagged"]:
            split += 1
        lines.append(
            f"  {case_label(source):>4}  {draft:>5}  {said:<16}  {counts['clean']:>5}"
            f"  {counts['flagged']:>7}  "
            + "".join(f"{per_section[section]:>4}" for section in SECTIONS)
            + f"  {errors.get(source, 0):>7}"
        )
    lines += [
        "",
        f"  split verdicts (some reviews clean, some flagged): {split} of"
        f" {len(manifest['targets'])} draft(s)",
        "  " + ", ".join(f"{short} {section}" for section, short in list(SHORT.items())[:3]),
        "  " + ", ".join(f"{short} {section}" for section, short in list(SHORT.items())[3:]),
    ]
    return "\n".join(line.rstrip() for line in lines)


def _tally(counts: Mapping[int, int]) -> str:
    return " ".join(f"{value}x{times}" for value, times in sorted(counts.items())) or "-"


def _batch_grading(record: Mapping[str, Any] | None) -> Grading | None:
    if not record or "error" in record or not record.get("grading"):
        return None
    return Grading.model_validate(record["grading"])


def _score_table(
    manifest: Mapping[str, Any], answers: list[dict], batch: Mapping[str, dict]
) -> list[str]:
    """Step 4's first table: per case and score, the values given, after the batch's own."""
    scores = score_counts(answers)
    width = 18
    lines = [
        "  scores, as value x times; [n] is the batch's own grading",
        "  case" + "".join(f"  {heading:<{width}}" for heading in SCORE_HEADINGS),
    ]
    for target in manifest["targets"]:
        source = target["source"]
        own = _batch_grading(batch.get(source))
        tallies = scores.get(source, {})
        cells = []
        for name in SCORES:
            mark = "[-]" if own is None or not own.is_case_report else f"[{getattr(own, name)}]"
            cells.append(f"{mark} {_tally(tallies.get(name, {}))}")
        lines.append(f"  {case_label(source):>4}" + "".join(f"  {cell:<{width}}" for cell in cells))
    return lines


def _own_mark(own: Grading | None, score: int) -> str:
    """The batch's own grading at a bar: P, F, or ? when the batch has no grading."""
    if own is None:
        return "?"
    return "P" if bar(score).passes(own) else "F"


def _gate_table(
    manifest: Mapping[str, Any], answers: list[dict], batch: Mapping[str, dict]
) -> list[str]:
    """Step 4's second table: per case and bar, pass/fail over the answers, then the splits."""
    gates = {score: gate_counts(answers, bar(score)) for score in BARS}
    errors = _errors_by_source(answers)
    lines = [
        "  gate, as pass/fail over the answers; P or F is the batch's own grading at that bar",
        "  case" + "".join(f"  {'>=' + str(score):<8}" for score in BARS) + "  errored",
    ]
    split = dict.fromkeys(BARS, 0)
    for target in manifest["targets"]:
        source = target["source"]
        own = _batch_grading(batch.get(source))
        cells = []
        for score in BARS:
            counts = gates[score].get(source, {"pass": 0, "fail": 0})
            if counts["pass"] and counts["fail"]:
                split[score] += 1
            cells.append(f"{_own_mark(own, score)} {counts['pass']}/{counts['fail']}")
        lines.append(
            f"  {case_label(source):>4}" + "".join(f"  {cell:<8}" for cell in cells)
            + f"  {errors.get(source, 0):>7}"
        )
    cases = len(manifest["targets"])
    lines += [
        "",
        "  split gate (some answers pass, some fail): "
        + ", ".join(f">={score} {split[score]} of {cases}" for score in BARS),
        "  >=3 is the run's own gate. Every bar also needs both diagnoses and a case report.",
    ]
    return lines


def _not_case_lines(answers: list[dict]) -> list[str]:
    """One line naming the cases some answer called 'not a case report', or none."""
    not_case: dict[str, int] = {}
    for answer in answers:
        if "error" not in answer and not answer["grading"]["is_case_report"]:
            not_case[answer["source"]] = not_case.get(answer["source"], 0) + 1
    if not not_case:
        return []
    return [
        "  answers saying 'not a case report' (left out of the scores, failed at every bar): "
        + ", ".join(f"case {case_label(source)} x{n}" for source, n in not_case.items())
    ]


def format_grader_check(
    manifest: Mapping[str, Any], answers: list[dict], batch: Mapping[str, dict]
) -> str:
    """Step 4: per case, the values each score was given, and the gate at three bars.

    ``batch`` maps each source to its batch record, for the grading the run itself gave.
    """
    lines = [
        f"STEP 4  Grader self-consistency: each case report graded {manifest['repeats']} times",
        _answers_line(manifest, answers),
        "",
        *_score_table(manifest, answers, batch),
        "",
        *_gate_table(manifest, answers, batch),
        *_not_case_lines(answers),
    ]
    return "\n".join(line.rstrip() for line in lines)


def format_check(check_dir: Path, runs_dir: Path) -> str:
    """A check's report, step 3 or step 4 by its judge, beside the batch it was drawn from."""
    manifest = read_check_manifest(check_dir)
    answers = load_check(check_dir)
    batch_dir = _folder(manifest["batch"], runs_dir)
    batch = {record["source"]: record for record in load_batch(batch_dir)}
    header = (
        f"CHECK  {check_dir.name}  ({manifest['judge']}, {manifest['repeats']} answer(s) each,"
        f" from {manifest['batch']})"
    )
    usage = [call for answer in answers for call in answer.get("usage", [])]
    if usage:
        header += f"\nTOKENS {summarise_usage(usage)}  (finished answers only)"
    elif answers:
        header += "\nTOKENS not recorded: this check predates usage in check records"
    body = (format_editor_check if manifest["judge"] == EDITOR else format_grader_check)(
        manifest, answers, batch
    )
    return f"{header}\n\n{body}"


# --------------------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------------------


def _folder(name: str, runs_dir: Path) -> Path:
    """A folder given as a path, or as a name under ``runs_dir``."""
    path = Path(name)
    return path if path.is_dir() else runs_dir / name


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m curator.eval.report``. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m curator.eval.report",
        description="Print Phase 2's tables for a batch or a self-check. Free: reads files only.",
    )
    parser.add_argument("folder", help="a batch (steps 1, 2, 5) or a self-check (step 3 or 4)")
    parser.add_argument(
        "--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="where runs live (runs/)"
    )
    args = parser.parse_args(argv)

    folder = _folder(args.folder, args.runs_dir)
    if (folder / CHECK_MANIFEST_NAME).is_file():
        print(format_check(folder, args.runs_dir))
    elif (folder / MANIFEST_NAME).is_file():
        print(format_batch(folder))
    else:
        parser.error(f"{folder} is neither a batch ({MANIFEST_NAME}) nor a check"
                     f" ({CHECK_MANIFEST_NAME})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
