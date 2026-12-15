# Datasheet

Where the data this pipeline reads comes from, what the pipeline makes of it, and what may be
done with either. The headings follow *Datasheets for Datasets* (Gebru et al., 2021), cut to
what applies to a small, undistributed corpus.

## Motivation

The pipeline reimplements the curation flow of MedCaseReasoning (Wu et al., 2025) and adds
figure resolution and an editor → extractor refine loop. The corpus exists to study what that
loop does (see the [README](README.md#results)), not to release a dataset.

## Source

- **What:** the case chapters of *Clinical Cases in Tropical Medicine* (Elsevier, 2022).
- **How many:** 93 cases, numbered 1 to 94 in the corpus; number 18 is absent.
- **Rights:** the book is copyrighted. It is used here for research and is not redistributed,
  in whole or in part.

## Extraction

- **Tool:** [MinerU](https://github.com/opendatalab/MinerU) 2.5.4, `pipeline` backend, the same
  backend for all 93 cases. It needs a GPU, so it ran in Colab, from
  [`01_pdf_extraction_mineru.ipynb`](notebooks/archive/01_pdf_extraction_mineru.ipynb). MinerU is
  not a dependency of this package.
- **Output per case:** the text as markdown, MinerU's list of content blocks
  (`_content_list.json`), and the figure images.
- **Quality:** the text is uncleaned PDF extraction. Page layout can split a passage, and the
  grader's prompt warns the model of this.
- **Reproducible:** the pipeline reads MinerU's own output, unchanged, so its inputs can be
  regenerated from the PDFs. (The earlier prototype read a post-processed copy whose processing
  script is lost; see [`docs/PLAN.md`](docs/PLAN.md), section 1.1.)

## Figures

- [`figures.py`](src/curator/figures.py) reads each case's `_content_list.json`, keeps the
  blocks MinerU typed as images (tables are typed separately), and labels each one by chapter
  and position, checked against the label in its caption.
- **142 figures over 93 cases:**

  | figures in a case | 0 | 1 | 2 | 3 | 5 |
  |---|---|---|---|---|---|
  | cases | 12 | 26 | 51 | 3 | 1 |

- The 12 cases without figures are 9, 13, 16, 29, 40, 45, 46, 70, 73, 87, 88 and 91. **They are
  skipped before grading** ([`run.py`](src/curator/run.py)), so 81 cases are eligible. The
  grading rubric scores the usefulness of images and has no rule for a case without any, and
  the batches that did grade such cases gave unstable scores (see the README's finding 4).

## What the pipeline produces

- **Per case, per batch:** one JSON record holding the grading, every draft of the teaching case
  (case prompt, reasoning points quoting the source, reasoning narrative, image finding, final
  diagnosis), the editor's verdicts, the token usage of each call, the settings, the prompt
  fingerprints and the commit.
- **Per self-check answer:** one JSON record with the judge's verdict or grading.
- These records quote the book, so they are derived from copyrighted text. They stay on the
  machine that made them, under `runs/`, which git ignores.

## What this repository contains

Code, prompts, tests and documentation only. `.gitignore` blocks the corpus (`extracted_data/`,
`data/`), PDFs, images other than plots under `reports/`, run records (`runs/`), earlier
outputs (`outputs/`, `benchmark_image/`), human labels (`eval_labels/`,
`*.labels.jsonl`) and recorded model calls (`tests/cassettes/`), all of which can quote the
book. The example teaching case in the README is invented.

## Uses

- **Intended:** studying how an LLM curation loop behaves: what it passes, what it rejects, and
  whether its judges agree with themselves.
- **Not intended:** clinical decisions; training or publishing a model or dataset built from
  this corpus; any redistribution of the source or of anything derived from it.
- **Limits to keep in mind:** 93 cases from one textbook in one specialty; judges from a single
  vendor; no clinician review of the output.

## Maintenance

Maintained by the repository owner. Questions and corrections are welcome as GitHub issues.
