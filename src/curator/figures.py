import json
import re
from dataclasses import dataclass
from pathlib import Path

from curator.config import corpus_dir_from_env


@dataclass(frozen=True)
class Figure:
    """A data class representing a figure in the corpus.

    Attributes:
        label (str): The extracted label for the figure, if available.
        image_path (Path): The path to the figure's image file.
        caption (str): The caption text for the figure.
        caption_label (str | None): The label extracted from the caption, if available.
    """
    label: str
    image_path: Path
    caption: str
    caption_label: str | None

    @property
    def disagrees(self) -> bool:
        """Determine if there is a disagreement between the figure's label and its caption label.

        Returns:
            bool: True if both labels are present and they do not match; False otherwise.
        """
        return self.caption_label is not None and self.label != self.caption_label

    @property
    def confirmed(self) -> bool:
        """Determine if the figure's label is confirmed by its caption label.

        Returns:
            bool: True if both labels are present and they match; False otherwise.
        """
        return self.caption_label is not None and self.label == self.caption_label


class CorpusError(Exception):
    """Base class for exceptions in this module."""


def corpus_root() -> Path:
    """Return the root directory of the corpus.

    Delegates to :mod:`curator.config`, which owns ``CURATOR_CORPUS_DIR`` and its default.
    Kept as a function here so existing callers and tests need no change.

    The arrow points this way -- figures depends on config, never the reverse -- because
    everything in the package depends on config, and that inbound traffic is what makes it
    the stable module (Clean Architecture ch14, SDP). Reversing it would close a cycle.

    Returns:
        Path: The configured corpus root.
    """
    return corpus_dir_from_env()



def _caption_label(caption: str, chapter: int, image_count: int) -> str | None:
    """Extract the figure label from a caption, if it matches the expected chapter and image count.

    The function looks for a pattern like 'Fig. 24.1' in the caption. It checks that the chapter
    number matches the provided chapter and that the figure number does not exceed the image count.
    If a valid label is found, it is returned; otherwise, None is returned."""

    # Regex to find figure labels like 'Fig. 24.1'
    match = re.search(r"Fig\. (\d+)[.-](\d+)", caption)
    if not match:
        return None

    fig_chapter, fig_number = int(match.group(1)), int(match.group(2))

    # Check if the chapter matches and the figure number is within the image count
    if fig_chapter == chapter and 1 <= fig_number <= image_count:
        return f"Fig. {fig_chapter}.{fig_number}"

    return None


def agreement_report(resolved: dict[str, list[Figure]]) -> dict[str, int]:
    """Generate a report on the agreement between different methods of labeling figures.

    This function analyzes the resolved case data and counts the number of cases, figures,
    and how many figures are confirmed by captions. It returns a dictionary with these counts."""

    cases = len(resolved)
    figures = sum(len(figures) for figures in resolved.values())
    caption_confirmed = sum(
        1 for figures in resolved.values() for f in figures if f.confirmed
    )
    disagrements = sum(
        1 for figures in resolved.values() for f in figures if f.disagrees
    )
    positional_only = sum(
        1 for figures in resolved.values() for f in figures if f.caption_label is None
    )

    return {
        "cases": cases,
        "figures": figures,
        "caption_confirmed": caption_confirmed,
        "disagreements": disagrements,
        "positional_only": positional_only
    }

def chapter_of(path: Path) -> int:
    """Extract the chapter number from a directory name.

    The chapter number is expected to be the leading integer in the directory name,
    followed by a hyphen. For example, '24---A-14-Year-Old-Boy-from-Tanzania' yields 24."""
    import re

    match = re.match(r"(\d+)-", Path(path).name)
    if not match:
        raise CorpusError(f"Directory name '{path}' does not start with a chapter number.")
    return int(match.group(1))


def resolve_case(case_dir: Path) -> list[Figure]:
    """List the figures of one case, in the order they appear in the case.

    Reads MinerU's ``{case_dir}/auto/*_content_list.json`` and keeps the blocks whose ``type`` is
    ``"image"``. MinerU writes one content list per case; if there were several, the first one
    found is read. Each image is labelled by its position: the nth image of chapter 24 is
    ``Fig. 24.n``. The caption is then checked against that label (``caption_label``), so a
    figure whose caption names a different number shows up as ``disagrees``.

    Args:
        case_dir (Path): One case's MinerU output directory, named with its chapter number
            first, e.g. ``24---A-14-Year-Old-Boy-from-Tanzania``.

    Returns:
        list[Figure]: One per image, in document order. Empty for a case with no images.

    Raises:
        CorpusError: If the directory name does not start with a chapter number, or the case
            has no ``_content_list.json``.
    """
    content_dir = Path(f"{case_dir}/auto")
    chapter = chapter_of(case_dir)
    files = list(content_dir.glob("*_content_list.json"))

    if not files:
        raise CorpusError(f"No _content_list.json found for {chapter} in {content_dir}")

    with open(files[0], encoding='utf-8') as file:
        data = json.load(file)

    images = [item for item in data if item.get("type") == "image"]

    image_count = len(images)
    figures = []

    for position, item in enumerate(images, start=1):
        caption = " ".join(item.get("image_caption", []))
        image_path = content_dir / item.get("img_path", "")
        label = f"Fig. {chapter}.{position}"
        caption_label = _caption_label(caption, chapter, image_count)

        figures.append(
            Figure(label=label, image_path=image_path, caption=caption, caption_label=caption_label)
        )

    return figures


def resolve_corpus() -> dict[str, list[Figure]]:
    """List the figures of every case in the corpus.

    Runs :func:`resolve_case` on each subdirectory of :func:`corpus_root`, in chapter order
    (case 2 before case 10, not after it as a plain name sort would put it). Any case that
    fails stops the whole call: there is no partial result.

    Returns:
        dict[str, list[Figure]]: Case directory name to that case's figures, in chapter order.
            A case with no images maps to an empty list.

    Raises:
        CorpusError: If a subdirectory name does not start with a chapter number, or a case has
            no ``_content_list.json``.
    """
    corpus_dir = corpus_root()
    resolved = {}

    case_dirs = [p for p in corpus_dir.iterdir() if p.is_dir()]

    for case_dir in sorted(case_dirs, key=lambda x: chapter_of(x)):
        figures = resolve_case(case_dir)
        resolved[case_dir.name] = figures

    return resolved
