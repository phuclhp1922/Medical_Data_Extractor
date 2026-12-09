# Medical VLM Data Curator

Curates medical visual-reasoning training data from published case reports, using a LangGraph pipeline with an LLM grader, extractor and editor. Each case report becomes a teaching case — *case prompt → diagnostic reasoning → final diagnosis* — with its relevant figures attached. The flow is improvised from [MedCaseReasoning](https://arxiv.org/abs/2505.11733) (Wu et al., 2025); see [Source and attribution](#source-and-attribution).

> **Status: working pipeline, study in progress.** `src/curator/` runs every case through
> grading, extraction and the editor's refine loop, and records each one. The study of that
> loop has run on the **first 10 of the 93** case reports so far; the
> [results](#results-so-far-first-10-of-93-cases) are for those 10 and will be updated as the
> rest are run.

---

## Pipeline

```mermaid
flowchart LR
    PDF[Case report PDF] -->|MinerU 2.5.4| MD[Markdown + figures]
    MD --> FIG[Figure resolver]
    FIG --> G{Grader}
    G -->|not a case report| NC[not_case]
    G -->|below the gate| LS[low_score]
    G -->|passes| EX[Extractor]
    EX --> ED{Editor}
    ED -->|concerns| EX
    ED -->|still flagged after 4 refines| HC[hit_max_refines]
    ED -->|clean| OUT["passed (teaching case)"]
```

Every case ends in exactly one of these four states and leaves a JSON record: its drafts, the
editor's verdicts, the grading, the token usage of each call, the settings, the prompt
fingerprints and the commit. A case whose run fails gets an error record instead, saying what
failed and where, and the batch carries on. The grader and extractor run on gpt-4.1, the editor
on gpt-5.5.

| Stage | Does | Where it lives |
|---|---|---|
| **Extraction** | PDF → markdown + figures (MinerU, needs a GPU) | [`01_pdf_extraction_mineru.ipynb`](notebooks/archive/01_pdf_extraction_mineru.ipynb) |
| **Curation** | grade → extract → review → refine, one record per case | [`graph.py`](src/curator/graph.py), [`nodes.py`](src/curator/nodes.py), [`run.py`](src/curator/run.py) |
| **Evaluation** | what the refine loop does: retry budget, convergence, self-consistency | [`eval/`](src/curator/eval/), [`selfcheck.py`](src/curator/selfcheck.py) |

## What is adapted, and what is added

| | MedCaseReasoning (Wu et al., 2025) | This project |
|---|---|---|
| **Source** | open-access PubMed Central case reports: 98,994 in, 14,489 cases out | 93 case reports from one textbook, which is copyrighted and not redistributed |
| **Grading** | o4-mini scores each report on five clinician-written criteria | the same criteria, plus a sixth, usefulness of the images; "not a case report" is an explicit answer rather than `NA` scores |
| **Extraction** | case prompt, numbered reasons quoting the article, final diagnosis | the same, plus an image finding and a prose reasoning narrative, validated against a schema |
| **Figures** | none: imaging is summarised from the text | each case's figures are resolved and labelled, and sent to all three models |
| **Checking** | a separate model checks each case against a five-part checklist and flags faults from a fixed list | the same checklist, but each concern names its section and explains itself in free text |
| **A flagged case** | removed | sent back to the extractor with the concerns, up to 4 times; a case still flagged is recorded as `hit_max_refines` |
| **Validation** | four physicians reviewed 100 final cases (98% free of invented details, 92% with a faithful, inferable diagnosis, 93% with faithful reasoning) | no clinician review yet; the study [below](#results-so-far-first-10-of-93-cases) measures what the refine loop does |

## Results so far (first 10 of 93 cases)

Ten cases is a small sample, so read these as early numbers. Everything below is printed by
`python -m curator.eval.report` from the run's records.

**Funnel.** All 10 passed grading. 4 came out as teaching cases; 6 were still flagged by the
editor after the 4th refine and stopped there. No errors.

**What the refine loop buys.** Up to the moment a cap would stop a case, every decision is the
same, so one run at a cap of 4 refines also contains the runs at caps 0 to 3.

| refines allowed | passed | calls | calls per pass |
|---|---|---|---|
| 0 | 0 of 10 | 30 | – |
| 1 | 1 of 10 | 50 | 50.0 |
| 2 | 3 of 10 | 68 | 22.7 |
| 3 | 4 of 10 | 82 | 20.5 |
| 4 | 4 of 10 | 94 | 23.5 |

No case passed on its first draft: all 4 passes came from the loop. The 4th refine cost 12 calls
and passed nothing more.

**Is the loop converging?** Over 32 review-to-review steps, the number of concerns fell 17
times, held 5 and rose 10. Diagnostic reasoning is the sticking point: of the 37 concerns about
it raised after a first review, 36 came where the review before had already flagged it (an
upper bound on repetition, since concerns are matched by section alone). A hand check of two stuck cases found the editor asking
to undo fixes it had requested one pass earlier, and going back and forth on whether the
reasoning may rule out other diagnoses, which two prompt rules forbid. That is a lead from two
cases, not yet a result.

**Do the judges agree with themselves?** Each judge was asked the same question 5 times, with
nothing changed in between.

- **Editor:** on 5 of the 10 final drafts, the verdict split between clean and flagged. Two of
  the six drafts the run gave up on came back clean 2 times in 5, so part of "passed" versus
  "stuck" above is chance.
- **Grader:** at the run's own gate (every score ≥ 3), 9 of 10 cases got the same pass/fail all
  5 times. The exception is the only case with no figures. The rubric scores "usefulness of
  images" but says nothing about a case without any, and the score ranged from 1 to 4. 12 of the
  93 cases have no figures.

**Cost.** 94 calls for the 10 cases: 555k input tokens (172k of them cached) and 112k output.

**Limitations.**
- n = 10 so far.
- No clinician has reviewed this pipeline's output. The paper's physician review covers its own
  pipeline; the models and the corpus here differ, so that result does not transfer.
- The paper checks its cases with another vendor's model (gemini-2.5-pro). Here all three roles
  run on OpenAI models, so a judge preferring its own vendor's writing can't be ruled out.
- The judges are not yet calibrated against human labels; that is deferred.
- The notebook prototype in [`notebooks/archive/`](notebooks/archive/) reported 51 teaching
  cases. That number is not comparable: its editor approved every draft, and its refine step
  never saw the figures.

## Example output

A teaching case is the extractor's final draft. This one is **invented for illustration**; it
is not from the corpus, which is not distributed.

```json
{
  "image_finding": "The chest radiograph shows a right-sided pneumothorax: a visible pleural line with no lung markings beyond it. It confirms the diagnosis the history suggests.",
  "case_prompt": "A 24-year-old tall, thin man has had sudden right-sided chest pain and breathlessness since it began at rest two hours ago. He smokes ten cigarettes a day. Breath sounds are reduced on the right, and oxygen saturation is 95% on room air.",
  "reasoning_points": "1. Sudden pleuritic pain at rest in a tall young smoker points to a primary spontaneous pneumothorax: \"the pain started suddenly while he was sitting at his desk\".\n2. Reduced breath sounds on one side fit air in the pleural space: \"breath sounds were reduced over the right hemithorax\".",
  "reasoning_narrative": "A tall, thin young smoker with sudden one-sided chest pain at rest and reduced breath sounds on that side most likely has a primary spontaneous pneumothorax, which the radiograph confirms.",
  "final_diagnosis": "Primary spontaneous pneumothorax"
}
```

Each draft also carries `think`, the model's working before it answers, and the case's figures
travel with it.

## Data governance

**The source corpus is copyrighted and is not distributed here.** It derives from *Clinical
Cases in Tropical Medicine* (Elsevier, 2022). This repository contains code only. It does not
contain — and `.gitignore` actively blocks — case report PDFs, extracted text, extracted
figures, generated teaching cases, run records, or human labels that quote source text. Where
the data comes from, how it was extracted and what may be done with it: [`DATASHEET.md`](DATASHEET.md).

## Setup

Requires Python ≥ 3.11.

```bash
git clone https://github.com/phuclhp1922/Medical_Data_Extractor.git
cd Medical_Data_Extractor
python -m venv .venv
```

Activate the virtual environment (run this in every new terminal):

| Shell | Command |
|---|---|
| Windows cmd | `.venv\Scripts\activate.bat` |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Git Bash | `source .venv/Scripts/activate` |
| macOS / Linux | `source .venv/bin/activate` |

Then install:

```bash
pip install -e ".[dev,eval]"
```

Install the notebook filter, which strips cell outputs before they are committed:

```bash
nbstripout --install --attributes .gitattributes
```

Configure credentials and models:

```bash
cp .env.example .env    # then add your API key, the models and the corpus folder
```

### Running the extraction stage

MinerU needs a GPU, so this stage runs in Colab or Kaggle. It is not yet packaged; run
[`notebooks/archive/01_pdf_extraction_mineru.ipynb`](notebooks/archive/01_pdf_extraction_mineru.ipynb).
The corpus was produced with **MinerU 2.5.4, `pipeline` backend**.

### Running the pipeline

These need the extracted corpus. Without it, the tests still run.

```bash
python -m curator.run --limit 10                      # a new batch: the first ten cases
python -m curator.run --batch <batch> 11 12 13        # add cases 11-13 to a batch and run them
python -m curator.run --batch <batch>                 # resume: skip finished cases, retry errors
python -m curator.run --show <batch> 4                # print case 4's record (free)
python -m curator.run --funnel <batch>                # count the batch's outcomes (free)

python -m curator.selfcheck <batch> --dry-run         # plan an editor self-check (free)
python -m curator.selfcheck <batch> --grader --cases 13 16    # grade cases 13 and 16 5 times
python -m curator.eval.report <batch or check>        # print the results tables (free)
```

**Runs cost money.** Each case makes at most `1 + 2 × (max_refines + 1)` model calls (11 at a
cap of 4), and each self-check answer one call. Every run prints its call ceiling before
anything is sent, and a batch refuses to resume under a changed model setting or prompt, so one
batch is always one experiment.

### Tests

With the virtual environment activated:

```bash
python -m pytest
```

The cassette-replay test, which replays recorded model calls offline, runs only on a machine
that has the corpus and a recorded cassette, and skips elsewhere.

## Layout

```
src/curator/
  config.py         settings, models and grading thresholds
  schemas.py        structured outputs: grading, draft, editor verdict
  state.py          what one case carries through the graph; its four end states
  graph.py          LangGraph state machine
  nodes.py          load / grade / extract / review
  llm.py            the model client: pacing and retries
  parsing.py        structured-output calls, typed errors, token usage
  figures.py        deterministic figure resolver
  images.py         figures as model inputs
  prompts/          grader / extractor / editor prompts, each fingerprinted
  records.py        one JSON record per case; batch manifests
  funnel.py         outcome counts
  run.py            CLI: run, grow and resume batches
  selfcheck.py      CLI: ask a judge the same question several times
  eval/             retry-budget curve, convergence, self-consistency, report
tests/              unit tests
notebooks/archive/  the original prototype, outputs stripped
docs/PLAN.md        the working plan and its findings
```

## Source and attribution

The curation flow and prompts are adapted from **MedCaseReasoning** (Wu et al., 2025,
[arXiv:2505.11733](https://arxiv.org/abs/2505.11733)): grading case reports against
clinician-developed criteria, extracting a case prompt, diagnostic reasoning and final
diagnosis, then checking the result for faithfulness with a separate LLM. This project adds
figure resolution and an editor → extractor refinement loop.

```bibtex
@article{wu2025medcasereasoning,
  title   = {MedCaseReasoning: Evaluating and learning diagnostic reasoning from clinical case reports},
  author  = {Wu, Kevin and Wu, Eric and Thapa, Rahul and Wei, Kevin and Zhang, Angela and Suresh, Arvind and Tao, Jacqueline J. and Sun, Min Woo and Lozano, Alejandro and Zou, James},
  journal = {arXiv preprint arXiv:2505.11733},
  year    = {2025}
}
```

Case reports: *Clinical Cases in Tropical Medicine*, Elsevier, 2022. Used for research; not
redistributed. PDF extraction by [MinerU](https://github.com/opendatalab/MinerU). Orchestration
by [LangGraph](https://github.com/langchain-ai/langgraph).

Code is MIT licensed. The dataset it produces is not licensed for redistribution.
