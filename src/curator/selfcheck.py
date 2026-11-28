r"""Phase 2 step 3: show the editor the same saved draft several times, and keep every verdict.

In step 2 the editor changed its mind from one review to the next, but the draft changed too.
Here it does not. Each chosen draft goes back to the editor ``repeats`` times, built exactly as
the run built it: ``review_case`` sees the source, the figures and the newest draft, never an
earlier verdict. Any difference between the verdicts is the editor's own (D35).

From the repo root, in cmd::

    .venv\Scripts\python.exe -m curator.selfcheck batch-20261026T090213Z --dry-run    free
    .venv\Scripts\python.exe -m curator.selfcheck batch-20261026T090213Z              new check
    .venv\Scripts\python.exe -m curator.selfcheck --resume selfcheck-20261127T090000Z  resume

**Costs money.** One editor call per review. The header prints the total before anything is sent.

A check is a folder, ``runs/selfcheck-<UTC time>/``. It holds ``check.json`` (the batch it reads,
the drafts chosen and the number of repeats, fixed when the check is created) and one record per
review, ``<source>.d<draft>.r<repeat>.json``. The batch itself is only read, never written to.
The rules are a batch's (D29):

- Every error is recorded, and the check carries on. Ctrl+C stops it.
- Resume skips finished reviews and retries errored ones.
- Nothing runs unless the settings and prompts match the batch's ``batch.json``, so every review
  runs under the setup that produced the draft.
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
from curator.nodes import load_case, review_case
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

#: Reviews per draft unless told otherwise (PLAN.md, Phase 2 step 3).
DEFAULT_REPEATS = 5


def last_drafts(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The newest draft of every case that entered the loop, as ``{"source", "draft"}`` (D35).

    That is the draft whose verdict ended the case: the one it passed on, or the one still
    flagged when the cap stopped it. Error records and cases stopped at grading have none.
    """
    targets = [
        {"source": record["source"], "draft": len(record["drafts"]) - 1}
        for record in records
        if "error" not in record and record["drafts"]
    ]
    # Case-number order, as a batch runs them: as text, "10---" would sort before "2---".
    return sorted(
        targets, key=lambda target: (case_number(target["source"]) or 0, target["source"])
    )


def review_name(source: str, draft: int, repeat: int) -> str:
    """The file stem of one review: ``<source>.d<draft>.r<repeat>``."""
    return f"{source}.d{draft}.r{repeat}"


def write_check_manifest(
    check_dir: Path,
    cfg: Configuration,
    *,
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
    """The review names that already have a finished record in this check."""
    return {path.stem for path in _review_files(check_dir) if ".error." not in path.name}


def load_check(check_dir: Path) -> list[dict[str, Any]]:
    """Read a check back as one record per review attempted, as ``load_batch`` does for cases.

    A review with a finished record is represented by it. One with only error records is
    represented by its latest. Ordered by source, then draft, then repeat.
    """
    finished: dict[tuple[str, int, int], dict[str, Any]] = {}
    latest_error: dict[tuple[str, int, int], dict[str, Any]] = {}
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


def run_check(
    check_dir: Path,
    batch_dir: Path,
    cfg: Configuration,
    *,
    load: Callable[..., dict] = load_case,
    review: Callable[..., dict] = review_case,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Review every target in ``check.json`` its number of times, writing one record per review.

    Args:
        check_dir (Path): An existing check folder (``write_check_manifest`` creates one).
        batch_dir (Path): The batch the drafts come from.
        cfg (Configuration): Passed to the editor as its context.
        load: The node that reads a case off disk. Replaceable, so a test needs no corpus.
        review: The node that reviews a draft. Replaceable, so a test needs no network.
        now (Callable[[], datetime]): The clock.
        log (Callable[[str], None]): Where the one-line progress reports go.

    Returns:
        list[Path]: The records written by this call, in order. Skipped reviews add none.
    """
    manifest = read_check_manifest(check_dir)
    drafts_by_source = {record["source"]: record.get("drafts") for record in load_batch(batch_dir)}
    done = finished_reviews(check_dir)
    runtime = Runtime(context=cfg)
    total = len(manifest["targets"]) * manifest["repeats"]
    written: list[Path] = []
    count = 0
    for target in manifest["targets"]:
        source, draft_index = target["source"], target["draft"]
        draft = Draft.model_validate(drafts_by_source[source][draft_index])
        case: dict | None = None  # read once per draft, on its first review that runs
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
                "batch": batch_dir.name,
                "source": source,
                "draft": draft_index,
                "repeat": repeat,
            }
            try:
                if case is None:
                    case = load({"source": source}, runtime)
                out = review({"source": source, **case, "drafts": [draft]}, runtime)
            except Exception as error:  # D29: record every error, and carry on
                finished_at = now()
                record = {**about, "error": _error_details(error)}
                file_name = f"{name}.error.{_stamp(started_at.isoformat())}.json"
                log(f"{prefix}  errored  {type(error).__name__}: {error}")
            else:
                finished_at = now()
                verdict = out["verdicts"][0]
                record = {
                    **about,
                    "verdict": verdict.model_dump(mode="json"),
                    "usage": [call.model_dump(mode="json") for call in out["usage"]],
                }
                file_name = f"{name}.json"
                log(f"{prefix}  {len(verdict.concerns)} concern(s)")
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
        description="Review saved drafts again, several times each. Costs money: one editor "
        "call per review.",
    )
    parser.add_argument("batch", nargs="?", help="start a new check on this batch's drafts")
    parser.add_argument("--resume", metavar="CHECK", help="resume this check instead")
    parser.add_argument(
        "--repeats",
        type=int,
        help=f"reviews per draft, new checks only (default {DEFAULT_REPEATS})",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print what would run and exit; costs nothing"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="where batches live (runs/)"
    )
    return parser


def _plan(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[Path | None, Path, list[dict[str, Any]], int]:
    """The check folder (``None`` for a new check), its batch, its drafts and its repeats."""
    if args.resume:
        check_dir = _folder(args.resume, args.runs_dir)
        if not (check_dir / CHECK_MANIFEST_NAME).is_file():
            parser.error(f"no check at {check_dir} (no {CHECK_MANIFEST_NAME})")
        manifest = read_check_manifest(check_dir)
        batch_dir = _folder(manifest["batch"], args.runs_dir)
        targets, repeats = manifest["targets"], manifest["repeats"]
    else:
        check_dir = None
        batch_dir = _folder(args.batch, args.runs_dir)
        targets = last_drafts(load_batch(batch_dir)) if batch_dir.is_dir() else []
        repeats = args.repeats or DEFAULT_REPEATS
    if not (batch_dir / MANIFEST_NAME).is_file():
        parser.error(f"no batch at {batch_dir} (no {MANIFEST_NAME})")
    return check_dir, batch_dir, targets, repeats


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m curator.selfcheck``. Returns the process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if bool(args.batch) == bool(args.resume):
        parser.error("name a batch to start a check, or --resume a check; not both")
    if args.resume and args.repeats is not None:
        parser.error("--repeats is fixed when a check starts; a resume keeps it")
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be at least 1")

    # Case names can hold characters Windows' default console encoding cannot print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv()
    cfg = Configuration.from_env()
    check_dir, batch_dir, targets, repeats = _plan(args, parser)

    # The draft was written and judged under the batch's settings; a review under any others
    # would measure a different editor.
    differences = check_manifest(batch_dir, cfg)
    if differences:
        print(f"Refusing: {batch_dir.name} was run under different settings.")
        for line in differences:
            print(f"  {line}")
        print("Restore the settings the batch was run with.")
        return 2

    already = len(finished_reviews(check_dir)) if check_dir else 0
    total = len(targets) * repeats
    print(f"check   {check_dir if check_dir else '(new)'}")
    print(f"batch   {batch_dir}")
    print(f"editor  {cfg.judge_model} (t={cfg.judge_temperature}) base_url={cfg.judge_base_url}")
    print(f"drafts  {len(targets)} x {repeats} reviews = {total} editor calls"
          f" (already finished: {already})")
    for target in targets:
        print(f"  {target['source']}  draft {target['draft']}")
    print()
    if args.dry_run:
        print("dry run: nothing sent")
        return 0
    if not targets:
        print("nothing to review")
        return 0

    if check_dir is None:
        created_at = datetime.now(UTC)
        check_dir = args.runs_dir / f"selfcheck-{created_at:%Y%m%dT%H%M%SZ}"
        write_check_manifest(
            check_dir, cfg, batch=batch_dir.name, targets=targets, repeats=repeats,
            created_at=created_at,
        )
    run_check(check_dir, batch_dir, cfg)
    print(f"\nrecords in {check_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
