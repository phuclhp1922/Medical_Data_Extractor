r"""Phase 2 steps 3 and 4: ask a judge the same question several times, and keep every answer.

In step 2 the editor changed its mind from one review to the next, but the draft changed too.
Here nothing changes. Step 3 sends each chosen draft back to the editor ``repeats`` times, built
exactly as the run built it: ``review_case`` sees the source, the figures and the newest draft,
never an earlier verdict (D35). Step 4 (``--grader``) does the same for the grader: each case
report goes to ``grade_case`` ``repeats`` times (D36). Any difference between the answers is the
judge's own.

From the repo root, in cmd::

    .venv\Scripts\python.exe -m curator.selfcheck batch-20261026T090213Z --dry-run    free
    .venv\Scripts\python.exe -m curator.selfcheck batch-20261026T090213Z              the editor
    .venv\Scripts\python.exe -m curator.selfcheck batch-20261026T090213Z --grader     the grader
    .venv\Scripts\python.exe -m curator.selfcheck batch-20261026T090213Z --grader --cases 13 16
    .venv\Scripts\python.exe -m curator.selfcheck --resume selfcheck-editor-20261127T090000Z

Without ``--cases`` a check takes every case in the batch at the moment it starts, so a check
started after the batch has grown includes the cases already checked. ``--cases`` names the ones
wanted, by number or full name.

**Costs money.** One call per answer. The header prints the total before anything is sent.
Reading a check back is free: ``python -m curator.eval.report selfcheck-<judge>-<time>``.

A check is a folder, ``runs/selfcheck-<judge>-<UTC time>/``. It holds ``check.json`` (the judge,
the batch it reads, what is asked and how many times, fixed when the check is created) and one
record per answer: ``<source>.d<draft>.r<repeat>.json`` for the editor, ``<source>.grade.r<repeat>
.json`` for the grader. A finished answer keeps its call's token ``usage``, as a batch record
does; checks started before 2026-12-08 have none. The batch itself is only read, never written
to. The rules are a batch's (D29):

- Every error is recorded, and the check carries on. Ctrl+C stops it.
- Resume skips finished answers and retries errored ones.
- Nothing runs unless the settings and prompts match the batch's ``batch.json``, so every answer
  comes from the setup that produced the batch.
"""

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.runtime import Runtime

from curator.config import Configuration
from curator.nodes import grade_case, load_case, review_case
from curator.records import (
    DEFAULT_RUNS_DIR,
    MANIFEST_NAME,
    RECORD_SCHEMA_VERSION,
    _config_snapshot,
    _error_details,
    _git_revision,
    _prompt_versions,
    _stamp,
    _timing,
    _write_once,
    check_manifest,
    load_batch,
)
from curator.run import case_number
from curator.schemas import Draft

#: A check's own description, written once when the check folder is created.
CHECK_MANIFEST_NAME = "check.json"

#: Answers per target unless told otherwise (docs/PLAN.md, Phase 2 steps 3 and 4).
DEFAULT_REPEATS = 5

#: The two judges a check can ask. The editor reviews drafts; the grader grades case reports.
EDITOR, GRADER = "editor", "grader"


def _in_case_order(targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Case-number order, as a batch runs them: as text, "10---" would sort before "2---".
    return sorted(
        targets, key=lambda target: (case_number(target["source"]) or 0, target["source"])
    )


def last_drafts(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The newest draft of every case that entered the loop, as ``{"source", "draft"}`` (D35).

    That is the draft whose verdict ended the case: the one it passed on, or the one still
    flagged when the cap stopped it. Error records and cases stopped at grading have none.
    """
    return _in_case_order([
        {"source": record["source"], "draft": len(record["drafts"]) - 1}
        for record in records
        if "error" not in record and record["drafts"]
    ])


def graded_cases(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every case the batch graded, as ``{"source", "draft": None}`` (D36).

    That includes cases stopped at grading: they were graded too. Error records were not.
    """
    return _in_case_order([
        {"source": record["source"], "draft": None} for record in records if "error" not in record
    ])


def pick_cases(
    targets: list[dict[str, Any]], wanted: Sequence[str], in_batch: Sequence[str]
) -> list[dict[str, Any]]:
    """Keep only the targets of the cases asked for, by number (``"13"``) or full name.

    Args:
        targets: What the judge could be asked about, from ``last_drafts`` or ``graded_cases``.
        wanted: The cases asked for on the command line.
        in_batch: Every source with a record in the batch, to tell "not in the batch" apart
            from "in it, with nothing to check".

    Raises:
        ValueError: A case with no record in the batch, or one whose record gives this judge
            nothing to check (it errored, or for the editor, it never reached a review).
    """
    def is_case(source: str, item: str) -> bool:
        return case_number(source) == int(item) if item.isdigit() else source == item

    picked: list[dict[str, Any]] = []
    for item in wanted:
        if not any(is_case(source, item) for source in in_batch):
            raise ValueError(f"case {item} has no record in the batch: not added, or not run yet")
        found = [target for target in targets if is_case(target["source"], item)]
        if not found:
            raise ValueError(
                f"case {item} has nothing to check: it errored, or never reached a review"
            )
        picked += [target for target in found if target not in picked]
    return _in_case_order(picked)


def review_name(source: str, draft: int | None, repeat: int) -> str:
    """The file stem of one answer: ``<source>.d<draft>.r<repeat>``, or ``.grade.r<repeat>``."""
    return f"{source}.grade.r{repeat}" if draft is None else f"{source}.d{draft}.r{repeat}"


def write_check_manifest(
    check_dir: Path,
    cfg: Configuration,
    *,
    judge: str,
    batch: str,
    targets: list[dict[str, Any]],
    repeats: int,
    created_at: datetime,
) -> Path:
    """Create a check folder and describe the check in ``check.json``. Never edited afterwards.

    Raises:
        FileExistsError: The folder already exists; that is a resume, not a new check.
    """
    check_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "check": check_dir.name,
        "judge": judge,
        "batch": batch,
        "created_at": created_at.isoformat(),
        "repeats": repeats,
        "targets": targets,
        "config": _config_snapshot(cfg),
        "prompt_versions": _prompt_versions(),
        "git": _git_revision(),
    }
    return _write_once(manifest, check_dir / CHECK_MANIFEST_NAME)


def read_check_manifest(check_dir: Path) -> dict[str, Any]:
    """The check's ``check.json``, as written by ``write_check_manifest``."""
    return json.loads((check_dir / CHECK_MANIFEST_NAME).read_text(encoding="utf-8"))


def _review_files(check_dir: Path) -> list[Path]:
    return [path for path in sorted(check_dir.glob("*.json")) if path.name != CHECK_MANIFEST_NAME]


def finished_reviews(check_dir: Path) -> set[str]:
    """The answer names that already have a finished record in this check."""
    return {path.stem for path in _review_files(check_dir) if ".error." not in path.name}


def load_check(check_dir: Path) -> list[dict[str, Any]]:
    """Read a check back as one record per answer attempted, as ``load_batch`` does for cases.

    An answer with a finished record is represented by it. One with only error records is
    represented by its latest. Ordered by source, then draft, then repeat.
    """
    finished: dict[tuple, dict[str, Any]] = {}
    latest_error: dict[tuple, dict[str, Any]] = {}
    for path in _review_files(check_dir):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = (record["source"], record["draft"], record["repeat"])
        if "error" in record:
            # Sorted by name, and the name ends in the start time, so the last one read wins.
            latest_error[key] = record
        else:
            finished[key] = record
    chosen = {**latest_error, **finished}
    return [chosen[key] for key in sorted(chosen)]


def _usage(out: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The answer's token counts, stored as a batch record stores them."""
    return [call.model_dump(mode="json") for call in out.get("usage", [])]


def _verdict_fields(out: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """What an editor answer adds to its record, and a one-line summary for the log."""
    verdict = out["verdicts"][0]
    fields = {"verdict": verdict.model_dump(mode="json"), "usage": _usage(out)}
    return fields, f"{len(verdict.concerns)} concern(s)"


def _grading_fields(out: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """What a grader answer adds to its record, and a one-line summary for the log."""
    grading = out["grading"]
    scores = [
        grading.case_presentation_score,
        grading.integrative_reasoning_score,
        grading.transparency_score,
        grading.images_usefulness_score,
    ]
    fields = {"grading": grading.model_dump(mode="json"), "usage": _usage(out)}
    return fields, f"scores {scores}"


def run_check(
    check_dir: Path,
    batch_dir: Path,
    cfg: Configuration,
    *,
    load: Callable[..., dict] = load_case,
    review: Callable[..., dict] = review_case,
    grade: Callable[..., dict] = grade_case,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Ask the check's judge about every target its number of times, one record per answer.

    Args:
        check_dir (Path): An existing check folder (``write_check_manifest`` creates one).
        batch_dir (Path): The batch the drafts and cases come from.
        cfg (Configuration): Passed to the judge as its context.
        load: The node that reads a case off disk. Replaceable, so a test needs no corpus.
        review: The editor's node. Replaceable, so a test needs no network.
        grade: The grader's node. Replaceable, so a test needs no network.
        now (Callable[[], datetime]): The clock.
        log (Callable[[str], None]): Where the one-line progress reports go.

    Returns:
        list[Path]: The records written by this call, in order. Skipped answers add none.
    """
    manifest = read_check_manifest(check_dir)
    judge = manifest["judge"]
    drafts_by_source = {record["source"]: record.get("drafts") for record in load_batch(batch_dir)}
    done = finished_reviews(check_dir)
    runtime = Runtime(context=cfg)
    total = len(manifest["targets"]) * manifest["repeats"]
    written: list[Path] = []
    count = 0
    for target in manifest["targets"]:
        source, draft_index = target["source"], target["draft"]
        draft = None
        if judge == EDITOR:
            draft = Draft.model_validate(drafts_by_source[source][draft_index])
        case: dict | None = None  # read once per target, on its first answer that runs
        for repeat in range(manifest["repeats"]):
            count += 1
            name = review_name(source, draft_index, repeat)
            prefix = f"[{count}/{total}] {name}"
            if name in done:
                log(f"{prefix}  already finished, skipped")
                continue

            started_at = now()
            about = {
                "schema_version": RECORD_SCHEMA_VERSION,
                "check": check_dir.name,
                "judge": judge,
                "batch": batch_dir.name,
                "source": source,
                "draft": draft_index,
                "repeat": repeat,
            }
            try:
                if case is None:
                    case = load({"source": source}, runtime)
                if judge == EDITOR:
                    fields, summary = _verdict_fields(
                        review({"source": source, **case, "drafts": [draft]}, runtime)
                    )
                else:
                    fields, summary = _grading_fields(grade({"source": source, **case}, runtime))
            except Exception as error:  # D29: record every error, and carry on
                finished_at = now()
                record = {**about, "error": _error_details(error)}
                file_name = f"{name}.error.{_stamp(started_at.isoformat())}.json"
                log(f"{prefix}  errored  {type(error).__name__}: {error}")
            else:
                finished_at = now()
                record = {**about, **fields}
                file_name = f"{name}.json"
                log(f"{prefix}  {summary}")
            record.update(
                {
                    **_timing(started_at, finished_at),
                    "config": _config_snapshot(cfg),
                    "prompt_versions": _prompt_versions(),
                    "git": _git_revision(),
                }
            )
            written.append(_write_once(record, check_dir / file_name))
    return written


# --------------------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------------------


def _folder(name: str, runs_dir: Path) -> Path:
    """A folder given as a path, or as a name under ``runs_dir``."""
    path = Path(name)
    return path if path.is_dir() else runs_dir / name


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m curator.selfcheck",
        description="Ask a judge the same question several times. Costs money: one call per "
        "answer.",
    )
    parser.add_argument("batch", nargs="?", help="start a new check on this batch")
    parser.add_argument(
        "--grader",
        action="store_true",
        help="check the grader on the batch's case reports (step 4), not the editor (step 3)",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        metavar="CASE",
        help="only these cases, by number or full name (new checks only; default: every case)",
    )
    parser.add_argument("--resume", metavar="CHECK", help="resume this check instead")
    parser.add_argument(
        "--repeats",
        type=int,
        help=f"answers per target, new checks only (default {DEFAULT_REPEATS})",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print what would run and exit; costs nothing"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="where batches live (runs/)"
    )
    return parser


def _new_targets(
    args: argparse.Namespace, parser: argparse.ArgumentParser, judge: str, batch_dir: Path
) -> list[dict[str, Any]]:
    """What a new check asks about: every eligible case in the batch, or the ``--cases`` named."""
    records = load_batch(batch_dir) if batch_dir.is_dir() else []
    targets = graded_cases(records) if judge == GRADER else last_drafts(records)
    if not args.cases:
        return targets
    try:
        return pick_cases(targets, args.cases, [record["source"] for record in records])
    except ValueError as error:
        parser.error(str(error))


def _plan(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[Path | None, str, Path, list[dict[str, Any]], int]:
    """The check folder (``None`` for a new check), its judge, batch, targets and repeats."""
    if args.resume:
        check_dir = _folder(args.resume, args.runs_dir)
        if not (check_dir / CHECK_MANIFEST_NAME).is_file():
            parser.error(f"no check at {check_dir} (no {CHECK_MANIFEST_NAME})")
        manifest = read_check_manifest(check_dir)
        judge = manifest["judge"]
        batch_dir = _folder(manifest["batch"], args.runs_dir)
        targets, repeats = manifest["targets"], manifest["repeats"]
    else:
        check_dir = None
        judge = GRADER if args.grader else EDITOR
        batch_dir = _folder(args.batch, args.runs_dir)
        targets = _new_targets(args, parser, judge, batch_dir)
        repeats = args.repeats or DEFAULT_REPEATS
    if not (batch_dir / MANIFEST_NAME).is_file():
        parser.error(f"no batch at {batch_dir} (no {MANIFEST_NAME})")
    return check_dir, judge, batch_dir, targets, repeats


def _print_plan(
    cfg: Configuration, check_dir: Path | None, judge: str, batch_dir: Path,
    targets: list[dict[str, Any]], repeats: int,
) -> None:
    already = len(finished_reviews(check_dir)) if check_dir else 0
    print(f"check   {check_dir if check_dir else '(new)'}")
    print(f"batch   {batch_dir}")
    if judge == EDITOR:
        print(f"editor  {cfg.judge_model} (t={cfg.judge_temperature}, "
              f"effort={cfg.judge_reasoning_effort}) base_url={cfg.judge_base_url}")
    else:
        print(f"grader  {cfg.curator_model} (t={cfg.temperature})")
    what = "drafts" if judge == EDITOR else "cases"
    print(f"{what:<7} {len(targets)} x {repeats} = {len(targets) * repeats} {judge} calls"
          f" (already finished: {already})")
    for target in targets:
        detail = "" if target["draft"] is None else f"  draft {target['draft']}"
        print(f"  {target['source']}{detail}")
    print()


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m curator.selfcheck``. Returns the process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if bool(args.batch) == bool(args.resume):
        parser.error("name a batch to start a check, or --resume a check; not both")
    if args.resume and (args.repeats is not None or args.grader or args.cases):
        parser.error("a resume keeps the check's judge, cases and repeats; give none of them")
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be at least 1")

    # Case names can hold characters Windows' default console encoding cannot print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv()
    cfg = Configuration.from_env()
    check_dir, judge, batch_dir, targets, repeats = _plan(args, parser)

    # The batch's answers came from its settings; answers under any others would measure a
    # different judge.
    differences = check_manifest(batch_dir, cfg)
    if differences:
        print(f"Refusing: {batch_dir.name} was run under different settings.")
        for line in differences:
            print(f"  {line}")
        print("Restore the settings the batch was run with.")
        return 2

    _print_plan(cfg, check_dir, judge, batch_dir, targets, repeats)
    if args.dry_run:
        print("dry run: nothing sent")
        return 0
    if not targets:
        print("nothing to ask")
        return 0

    if check_dir is None:
        created_at = datetime.now(UTC)
        check_dir = args.runs_dir / f"selfcheck-{judge}-{created_at:%Y%m%dT%H%M%SZ}"
        write_check_manifest(
            check_dir, cfg, judge=judge, batch=batch_dir.name, targets=targets,
            repeats=repeats, created_at=created_at,
        )
    run_check(check_dir, batch_dir, cfg)
    print(f"\nrecords in {check_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
