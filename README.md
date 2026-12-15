# Medical VLM Data Curator

Curates medical visual-reasoning training data from published case reports, using a LangGraph pipeline with an LLM grader, extractor and editor. Each case report becomes a teaching case — *case prompt → diagnostic reasoning → final diagnosis* — with its relevant figures attached. The flow is improvised from [MedCaseReasoning](https://arxiv.org/abs/2505.11733) (Wu et al., 2025); see [Source and attribution](#source-and-attribution).

> **Status: working pipeline; first study finished.** `src/curator/` runs every case through
> grading, extraction and the editor's refine loop, and records each one. Four batches on the
> **first 21 case reports** (20 cases: the corpus has no case 18) tested the loop, a second
> editor model and a rewrite of the checklist, and self-checks asked the editor to review the
> same drafts again. The [results](#results) cover those cases; the other 73 have not been run.

---

## Pipeline

```mermaid
flowchart LR
    PDF[Case report PDF] -->|MinerU 2.5.4| MD[Markdown + figures]
    MD --> FIG[Figure resolver]
    FIG -->|no figures| SK[skipped, not run]
    FIG -->|figures| G{Grader}
    G -->|not a case report| NC[not_case]
    G -->|below the gate| LS[low_score]
    G -->|passes| EX[Extractor]
    EX --> ED{Editor}
    ED -->|concerns| EX
    ED -->|still flagged after 4 refines| HC[hit_max_refines]
    ED -->|clean| OUT["passed (teaching case)"]
```

Every case that runs ends in exactly one of these four states and leaves a JSON record: its
drafts, the editor's verdicts, the grading, the token usage of each call, the settings, the
prompt fingerprints and the commit. A case whose run fails gets an error record instead, saying
what failed and where, and the batch carries on. Cases with no figures (12 of the 93) are
skipped before grading: this is a dataset of image cases, and the grading rubric has no rule for
a case without images. The grader and extractor run on gpt-4.1, the editor on gpt-5.5.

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
| **Figures** | none: imaging is summarised from the text | each case's figures are resolved and labelled, and sent to all three models; cases without figures are skipped |
| **Checking** | a separate model checks each case once against a five-part checklist and flags faults from a fixed list | the paper's audit prompt and checklist, nearly word for word, on gpt-5.5; each concern names its section and explains itself. Four rules were later rewritten where the checklist contradicts itself ([finding 3](#results)) |
| **A flagged case** | removed | sent back to the extractor with the concerns, up to 4 times; a case still flagged is recorded as `hit_max_refines` |
| **Validation** | four physicians reviewed 100 final cases (98% free of invented details, 92% with a faithful, inferable diagnosis, 93% with faithful reasoning) | no clinician review yet; the study [below](#results) measures what the refine loop does |

## Results

Four batches ran on overlapping cases. The pilot is the baseline. The next two each changed one
part of the setup, and the fourth made both changes at once. Every number below comes from the
run records, most of it as printed by `python -m curator.eval.report`. With 20 cases this is a
pilot study: read the numbers as directions, not rates.

| Batch | Editor | Prompts | Reached the loop | Passed | Held up on re-review |
|---|---|---|---|---|---|
| Pilot | gpt-5.5 | as adapted from the paper | 17 of 19 | 9 | 6 |
| Editor swap | gpt-5.4 on Azure OpenAI | the same | 13 of 20 | 0 | – |
| Checklist rewrite | gpt-5.5 | four rules rewritten | 15 of 16 | 5 | 4 |
| Both changes | gpt-5.4 on Azure OpenAI | four rules rewritten | 12 of 12 | 2 | 0 |

Cases that did not reach the loop stopped at grading (2, 3 and 1 of them), except four in the
editor swap, which Azure refused to run (finding 5). The checklist rewrite skipped the three
cases without figures. The fourth batch ran only the 12 cases with figures that had reached the
loop in the editor swap. Eleven cases ran under all four setups. A pass held up if the editor,
asked about the same final draft 5 more times, called it clean at least 3 times (finding 4).

### 1. No first draft passes: under the paper's own rule, this pipeline keeps nothing

The paper removes every case its checker flags, after a single check, and kept about 75% of
them (19,428 → 14,489). This pipeline uses the same checklist, and none of its 57 first drafts,
across all four batches, came back clean; the median was 3 concerns. Every pass came from the
refine loop. In the pilot:

| refines allowed | passed | calls | calls per pass |
|---|---|---|---|
| 0 | 0 of 17 | 53 | – |
| 1 | 4 of 17 | 87 | 21.8 |
| 2 | 7 of 17 | 113 | 16.1 |
| 3 | 8 of 17 | 133 | 16.6 |
| 4 | 9 of 17 | 151 | 16.8 |

Up to the moment a cap would stop a case, every decision is the same, so one run at a cap of 4
also contains the runs at caps 0 to 3. The calls include grading all 19 cases. Of the 9 passes,
6 held up on re-review (finding 4): about 25 calls per pass that holds, before counting the
re-reviews themselves.

**Is the loop converging?** Over 49 review-to-review steps in the pilot, the number of concerns
fell 27 times, held 10 and rose 12. Diagnostic reasoning is the sticking point: of the 51
concerns about it raised after a first review, 50 came where the review before had already
flagged it (an upper bound on repetition, since concerns are matched by section alone). A hand
check of two stuck cases found the editor asking to undo fixes it had requested one pass earlier.

### 2. The editor model decides the outcome

Twelve cases reached the loop in both the pilot and the editor swap, under the same prompts.
gpt-5.5 passed 6 of them and gpt-5.4 passed none. All six disagreements go the same way (exact
sign test, p ≈ 0.03), and none of gpt-5.4's 65 reviews was clean. The fourth batch repeated the
comparison under the rewritten prompts. Passes on the 11 cases that ran under all four setups:

| Editor | Original prompts | Rewritten prompts |
|---|---|---|
| gpt-5.5 | 5 | 4 |
| gpt-5.4 | 0 | 2 |

Case by case, gpt-5.5 did better on 5 of the 11 and gpt-5.4 on none. Counting only passes that
held up when the same draft was reviewed again (finding 4), the table reads 3 and 4 for gpt-5.5,
and 0 and 0 for gpt-5.4.

The swap was made for cost, not quality, and it decided the result. It also changed the provider
and set a reasoning effort (left at its default, gpt-5.4 did not reason at all), so what was
compared is two editor setups, not two models alone. At medium effort gpt-5.4 used about twice
the reasoning tokens per review that gpt-5.5 did (about 2,300–2,600 against 1,100–1,200), so it
is not stricter for lack of thinking. Stricter does not mean right: without human labels, it is
open which editor is correct.

### 3. The checklist contradicts itself, and fixing it did not raise the pass rate

Three rules pull against each other: the case prompt must not reveal the diagnosis, the
diagnosis must be deducible without a test the case prompt leaves out, and the diagnosis must be
a single name. In tropical medicine the diagnosis usually rests on a confirmatory test, such as a
blood film or a biopsy, so satisfying one rule breaks another. The extractor escaped by hedging
the diagnosis name, and the editor then flagged the name: one case's diagnosis ran to 2, 8, 4, 2
and 15 words over its five drafts. The reasoning rules clash too. Each point must quote the
article but use only what the case prompt shows, and the prototype's "discuss only the final
diagnosis" reverses the paper's "include every alternative diagnosis".

The rewrite made the figures a case prompt cites count as evidence (judged by the image, not its
caption), said a deducibility problem is fixed in the case prompt and never in the name, took
quotes from the case presentation, and counted ruling out look-alikes as reasoning. The rewrite
did not help:

- On the 15 cases both gpt-5.5 batches ran, passes went from 7 to 5, and concerns per review
  rose from 2.59 to 2.84. Counting only passes that held up on re-review (finding 4), it is 4
  and 4.
- On gpt-5.4, 0 passes of 12 became 2, but neither pass held up on re-review (finding 4).
- Across the 11 cases run under all four setups, two cases did better with the rewrite and two
  worse.
- The rule against hedged names did not take. On those 11 cases, concerns about the final
  diagnosis per review stayed level (0.41 and 0.39 on gpt-5.5, 0.64 and 0.65 on gpt-5.4), and
  three final drafts still ended on a diagnosis name of 7 to 14 words.

These contradictions are in the paper's own audit prompt, and its own published example shows
how loosely its checker applied them. In Table 8 the case prompt stops at a core-needle biopsy
showing ductal carcinoma in situ, yet the final diagnosis is sebaceous carcinoma and the
reasoning cites a PAS stain: both rest on later pathology the case prompt never shows. A strict
reading of the checklist would flag that case twice; gpt-5.5 reads it strictly. On this point
the rewrite's quote rule moved this pipeline further from the paper, not closer.

### 4. A flag is reproducible; a pass often is not

Each judge was asked the same question 5 times, with nothing changed in between. The editor
re-reviewed the final draft of every case (the one whose verdict ended it) in three batches: the
pilot, the checklist rewrite and the fourth batch, 44 drafts in all. The editor swap was not
re-checked, since none of its 65 reviews had been clean. The grader re-graded the pilot's first
10 cases.

| Final drafts the batch... | Editor | Drafts | Clean re-reviews | Clean at least 3 times in 5 |
|---|---|---|---|---|
| gave up on | gpt-5.5 | 18 | 5 of 90 | 0 |
| gave up on | gpt-5.4 | 10 | 1 of 50 | 0 |
| passed | gpt-5.5 | 14 | 46 of 70 | 10 |
| passed | gpt-5.4 | 2 | 2 of 10 | 0 |

- **Editor:** a flag is stable. Of the 28 drafts the runs gave up on, 24 were flagged all 5
  times, and none came back clean in a majority. A pass is not. Of the 16 passed drafts, 6 came
  back clean fewer than 3 times in 5, and two never came back clean at all. The loop stops
  at the first clean review, so it keeps lucky draws. A majority of 5 reviews would cut the
  pilot's 9 passes to 6, the rewrite's 5 to 4 and the fourth batch's 2 to none. Each editor
  re-reviewed its own batch's drafts, so this measures how steady each editor is, not how they
  would judge the same draft.
- **Grader:** at the run's own gate (every score ≥ 3), 9 of 10 cases got the same pass/fail all
  5 times. The exception was the only case with no figures: the rubric scores "usefulness of
  images" but says nothing about a case without any, and the score ranged from 1 to 4. In the
  editor swap the same grader gave it 2, and it stopped at grading. That is why cases without
  figures are now skipped.

### 5. A managed cloud's filter refused medical images

Azure OpenAI refused the editor's first review of 4 of 20 cases ("Image processing blocked"),
so those cases never ran. The same images went through OpenAI's own API without a problem. A
filter that drops some medical images, probably the most graphic ones, biases a dataset built
around images.

### Cost

| Batch | Calls | Tokens in (cached) / out | Cost |
|---|---|---|---|
| Pilot | 151 | 887k (264k) / 176k | $5.19–6.34 |
| Editor swap | 146 | 881k (314k) / 252k | $4.40–5.15 |
| Checklist rewrite | 140 | 884k (265k) / 171k | $5.23–6.36 |
| Both changes | 124 | 804k (276k) / 237k | $4.16–4.83 |
| Editor self-check, gpt-5.4 | 60 | 426k (361k) / 169k | $2.71–3.61 |
| Editor self-checks, gpt-5.5 (three) | 110 | 742k (558k) / 137k | $5.03–7.81 |

Estimated from the recorded tokens, per million tokens in / out: gpt-4.1 at $2 / $8, gpt-5.5 at
$5 / $30 and gpt-5.4 at $2.50 / $15. The low end prices cached input at zero, the high end at
the full input price. Failed calls are not recorded (about $0.20 in the editor swap). The first
two self-checks (the editor on the pilot's cases 1–10, and the grader) ran before tokens were
recorded, so they are not listed.

### Limitations

- n = 20 cases, from one textbook in one specialty.
- No clinician has reviewed this pipeline's output. The paper's physician review covers its own
  pipeline; the models and the corpus here differ, so that result does not transfer.
- Every judge here is an OpenAI model, so a judge preferring its own vendor's writing can't be
  ruled out. The paper's checker came from another vendor (gemini-2.5-pro), and findings 1 to 3
  suggest the checker matters more than the rules. That was not tested here.
- The judges are not calibrated against human labels.
- The topics of the editor's concerns (finding 3) were sorted by keyword over its explanations,
  plus a hand check of a few cases. That classification is rough.
- The notebook prototype in [`notebooks/archive/`](notebooks/archive/) reported 51 teaching
  cases. That number is not comparable: its editor approved every draft, and its refine step
  never saw the figures.

### What would come next

- Run the paper's checker, gemini-2.5-pro, as the editor on the drafts already made. If it
  passes most first drafts, the checker explains the gap with the paper.
- A pass rule that does not hinge on one noisy review, such as a majority over several reviews
  (finding 4 tests it on final drafts only).
- Clinician review of the cases that passed.
- The other 73 cases.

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
batch is always one experiment. Cases with no figures are skipped, and the run names them before
it starts.

### Tests

With the virtual environment activated:

```bash
python -m pytest
```

The cassette-replay test, which replays recorded model calls offline, runs only on a machine
that has the corpus and a recorded cassette, and skips elsewhere. It matches each request byte
for byte, so after any prompt edit it fails until the cassette is re-recorded with
`python -m tests.test_replay` (5 model calls).

## Layout

```
src/curator/
  config.py         settings, models, grading thresholds, the editor's reasoning effort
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
  run.py            CLI: run, grow and resume batches; skips cases with no figures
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
