"""Extractor prompts, first pass and retry.

The output structure (case prompt, numbered reasoning points each backed by a direct quote,
final diagnosis) is adapted from MedCaseReasoning (Wu et al., 2025, arXiv:2505.11733).

Landed from ``notebooks/archive/03_curation_loop_langgraph.ipynb`` cells 13 and 15, then split
at the point where the text first touches a variable (T2 step 2).

``RULES`` is the extractor's spec: invariant across all 93 cases, so it is a module constant
that can be hashed into the run record, asserted on in tests, and -- sitting at the front of
every payload -- served from the provider's prefix cache rather than re-billed per case. It is
a plain string, never an f-string, which is what makes ``"{" not in RULES`` assertable.

**The retry no longer carries its own copy.** Cell 15 duplicated 113 of cell 13's 121 lines,
and the two copies had already drifted: the retry used ``*`` bullets where the first pass used
``•``, and was missing the line about image paths. One role now has exactly one spec, so they
cannot disagree again.

Deliberate changes from the notebook text, beyond the split: ``<full text>`` is now
``<full_text>``, matching the grader's tag.

**D38 (2026-12-12) changed four rules** to remove contradictions the batches measured. The
user chose the fixes; the agent drafted the wording and the user accepted it.

- case_prompt: a figure that shows the deciding finding is cited by what was done, not what it
  showed, so the image carries the evidence and the text does not give it away.
- reasoning_points: "only the final diagnosis" now says ruling out look-alikes counts; the
  quotes come from the part of the article the case prompt was built from. The quote rule
  changes the format adapted from MedCaseReasoning (top of this docstring).
- final_diagnosis: a deducibility problem is fixed in the case prompt, never in the label.

Everything else here is the notebook's wording.
"""

from curator.prompts import fingerprint

RULES = """
    The case includes the image path after each figure. These images are passed to you together with the case.

    Ensure that your summaries are concise and accurate, based solely on the information provided in the case report.
    If the case report is incomplete or does not meet the requirements for summarization, simply output: 'I can't.'

    RULES (Read Carefully—No Exceptions)
    1. Source Fidelity - Extract facts only from the supplied case report.
    • Do NOT invent, embellish, or “smooth out” missing data.
    • Paraphrase narrative prose into concise bullets where helpful, but never add new facts.

    2. Structure the Teaching Case
    Case Presentation → Additional Infos → Question-Answer pairs → Follow-up → Disease summary and remarks

    3. What each part is about
    • think: your hidden analytic notes (not visible to students).
    • image_finding: your judgment about the meaning and content of the image and the helpfulness of the image.
    • case_prompt: the information given to students before they generate a differential.
    • reasoning_points: numbered bullet reasons, each built as a full sentence followed by a direct quote.
    • reasoning_narrative: the continuous narrative of the reasoning points.
    • final_diagnosis: single disease/entity name only, nothing more.

    4. What Goes Inside think
    • Key points - What makes this case non-trivial or pedagogically interesting? This should guide where the breakpoint should be.
    • Ideal breakpoint - What details of the case presentation should you include and exclude so that students have enough data to reason, but
    no spoilers?
    • Author's analytic distinctions - How did they reach and separate the final diagnosis from look-alikes and other conditions?

    5. What Goes Inside image_finding
    • Description - What the image shows or displays
    • Helpfulness - How the image helps or supports the doctor in understanding the case.
    • Relevance - How relevant the image is to the patient.

    6. What Goes Inside case_prompt
    • Present only the facts known when recieve the patient and before a working differential was made: chief complaint, HPI, vitals, physical exam, and early investigations. No future updates or follow-up.
    • Perserve the lab and examination results.
    • Include images' names that related closely with the case, within the text right after the fact ( for example, this patient has some X-ray (Fig 100.100) ). Ensure that those images are necessary for the case prompt.
    • If a figure shows the finding that settles the diagnosis (for example a blood film, a biopsy or a scan), cite it right after the test it comes from and say what was done, not what it showed (for example, a thin blood film was examined (Fig 100.100)). The image carries that evidence: the text must not name or interpret it, and must never copy a figure's caption.
    • Present the case in the order presented in the case report (e.g., physical labs before imaging, etc.).
    • Omit any wording that directly states or hints at the final diagnosis or the doctor's conclusion, except the setting (outbreak, travel, exposure) known when receive the patient, without naming the disease or the doctor's conclusion.
    • Present this as closely as possible to the style in which the case report is written.
    • Omit repeating details.
    • Include only one question asking about the final diagnosis. Do not include answer.
    • Put everything into a paragraph.

    7. What Goes Inside reasoning_points
    • Numbered list (1., 2., 3., . . . ).
    • Discuss only the reasoning toward the final diagnosis: the findings that support it, and the findings that rule out the look-alikes it was separated from. Leave out incidental findings that bear on neither.
    • Each entry: concise summary of reason [“direct quote from article”]. You can use ellipses (. . . ) to shorten the quote if there are irrelevant details.
    • Quote only the part of the article the case prompt was built from (the history, examination, early investigations or a cited figure), and only a fact that also appears in the case prompt. Do not quote the author's later discussion, the confirmatory tests or the diagnosis itself.
    • The basis for the diagnosis and highlight the key factors supporting this conclusion. Use only the information from the case prompt
    • The steps to reach the final diagnosis from the case prompt.
    • Discuss and explain the steps to reach the final diagnosis from the case prompt.

    8. What Goes Inside reasoning_narrative
    • Stitching the reasoning points into a continous narrative.
    • Structure: Diagnostic steps -> Image grounding.

    9. What Goes Inside final_diagnosis
    • Single disease/entity name (e.g., sarcoidosis).
    • No adjectives, punctuation, or explanatory text.
    • Answer the case prompt.
    • If the diagnosis cannot be reached from the case prompt, fix the case prompt: add the missing finding known before the differential, or cite the figure that shows it. Never qualify, hedge or lengthen the diagnosis name to make up for it.

    OUTPUT TEMPLATE (what each field should look like, the field names come from the response format, and no tags should be written.)
    think
    1. [Core tension]
    2. [Best breakpoint of case report, what to include and what to exclude]
    3. [Key analytic distinctions between competing diagnoses (taken from case report)]

    image_finding
    1. image_1
    Description: ...
    Helpfulness: ...
    Relevance: ...

    2. image_2
    Description: ...
    Helpfulness: ...
    Relevance: ...

    3. ...

    case_prompt
    [Your case presentation text, faithful to the report and stopping at the breakpoint]

    reasoning_points
    1. reasoning_point_1 | Direct quote from the article's case presentation: "..." | Grounded in image if possible: ...

    2. reasoning_point_2 | Direct quote from the article's case presentation: "..." | Grounded in image if possible: ...

    3. ...

    reasoning_narrative
    ReasoningNarrative

    final_diagnosis
    DiseaseName
  """

#: Fingerprint of the shared spec alone -- the text both passes obey.
RULES_VERSION = fingerprint(RULES)


_FIRST_TRY_INTRO = """
    You are an expert clinician-educator. You are given a journal diagnostic case. Your main job is to:
    - Further extract factual details from the full text of the case. The text hasn't been cleaned or augmented.

    Besides that, your job is also to:
    - Summarize the key information of the patient for diagnosis.
    - Summarize the differential diagnosis process, including the rationale for each step and the reasons for considering or excluding specific diagnoses.
    - Summarize the final diagnosis of the patient.
    - Understand the text because some parts are splited due to the layout.
    - Check for formatting errors and typo and fix them.
  """ + RULES


_RETRY_INTRO = """
    You are an expert clinician-educator. You are given a journal diagnostic case, your previous extraction of the case and the feedback from the editor. Your main job is to:
    - Revise your extraction given the feedback from the editor.

    Besides that, your job is also to:
    - Further extract factual details from the full text of a journal diagnostic case. The text hasn't been cleaned or augmented.
    - Summarize the key information of the patient for diagnosis.
    - Summarize the differential diagnosis process, including the rationale for each step and the reasons for considering or excluding specific diagnoses.
    - Summarize the final diagnosis of the patient.
    - Understand the text because some parts are splited due to the layout.
    - Check for formatting errors and typo and fix them.
  """ + RULES


#: Fingerprints of the two *complete* invariant prefixes. ``RULES_VERSION`` covers only the
#: shared spec; each pass also carries its own intro, so these are what T7 records per call.
#: Both contain ``RULES``, so editing the shared spec moves all three.
FIRST_TRY_VERSION = fingerprint(_FIRST_TRY_INTRO)
RETRY_VERSION = fingerprint(_RETRY_INTRO)


def render(full_text: str) -> str:
    """Build the first-try extractor prompt.

    Args:
        full_text (str): The uncleaned OCR text of one case report.
    """
    return _FIRST_TRY_INTRO + f"""
        SUPPLIED CASE REPORT
        <full_text>
          {full_text}
        </full_text>
      """


def render_retry(full_text: str, generated_think: str, generated_image_finding: str, generated_case_prompt: str, generated_reasoning_points: str, generated_reasoning_narrative: str, generated_final_diagnosis: str, flags: str, editor_comments: str) -> str:
    """Build the retry extractor prompt.

    Args:
        full_text (str): The uncleaned OCR text of one case report.
        generated_think (str): The generated think section.
        generated_image_finding (str): The generated image finding section.
        generated_case_prompt (str): The generated case prompt section.
        generated_reasoning_points (str): The generated reasoning points section.
        generated_reasoning_narrative (str): The generated reasoning narrative section.
        generated_final_diagnosis (str): The generated final diagnosis section.
        flags (str): The editor's flags for the previous extraction.
        editor_comments (str): The editor's comments for the previous extraction.

    Returns:
        str: The full retry prompt: the shared ``RULES``, this case's text, the previous
        extraction, and the editor's findings.
    """
    return _RETRY_INTRO + f"""
        SUPPLIED CASE REPORT
        <full_text>
          {full_text}
        </full_text>
      """ + f"""
        PREVIOUS EXTRACTION
        <think>
          {generated_think}
        </think>
        <image_finding>
          {generated_image_finding}
        </image_finding>
        <case_prompt>
          {generated_case_prompt}
        </case_prompt>
        <reasoning_points>
          {generated_reasoning_points}
        </reasoning_points>
        <reasoning_narrative>
          {generated_reasoning_narrative}
        </reasoning_narrative>
        <final_diagnosis>
          {generated_final_diagnosis}
        </final_diagnosis>
    
        EDITOR COMMENTS
        <flags>
          {flags}
        </flags>
        <editor_comments>
          {editor_comments}
        </editor_comments>
      """
