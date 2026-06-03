# Agentic Clinical Discharge Summary Generator

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![Healthcare AI](https://img.shields.io/badge/Domain-Healthcare_AI-green)](#)
[![Architecture](https://img.shields.io/badge/Style-Agentic_Workflow-orange)](#)
[![Submission](https://img.shields.io/badge/Assignment-Take--Home-lightgrey)](#)

## Project Overview

Agentic Clinical Discharge Summary Generator is a healthcare AI system that converts fragmented clinical PDFs into a structured discharge-summary draft for clinician review.

The project is intentionally conservative. It prioritizes evidence-backed extraction, explicit uncertainty, and clinician oversight. Part 1 produces the discharge-summary pipeline. Part 2 adds a separate learning layer that reduces edit burden across repeated review runs without modifying the Part 1 workflow.

> Note: the system is designed for clinician review, not autonomous clinical decision-making.

## Executive Summary

Clinical PDFs are the input to the system.
The documents are processed with local text extraction first, then OCR for low-text pages.
An agent loop plans the next tool, executes it, and updates shared state after each step.
Conflict detection preserves contradictory clinical evidence instead of guessing.
Medication reconciliation compares admission and discharge medications and flags review items.
Safety validation keeps missing, pending, and unsupported fields explicit.
The result is a structured discharge-summary draft for clinician review.
Part 2 sits on top as a separate learning layer that reuses correction memory across runs.

## Key Features

- Single PDF and folder-based CLI support
- Local text extraction before OCR
- OCR batching for quota efficiency
- Persistent page-level caching
- Deterministic agent loop with bounded iterations
- Structured discharge-summary schema
- Conflict preservation instead of silent resolution
- Medication reconciliation with review flags
- Per-field confidence and evidence reporting
- Separate Part 2 learning layer with persistent correction memory
- Before/after learning metrics and improvement reports

## Architecture

### High-Level Architecture

```mermaid
flowchart LR
    A[Clinical PDFs] --> B[PDF Reader]
    B --> C[OCR Layer]
    C --> D[Information Extraction]
    D --> E[Agent State]
    E --> F[Planner]
    F --> G[Conflict Detection]
    G --> H[Medication Reconciliation]
    H --> I[Safety Validator]
    I --> J[Confidence Generator]
    J --> K[Discharge Summary]
```

| Stage | Component | Purpose |
|---|---|---|
| 1 | PDF Reader | Extract local text and identify pages that need OCR |
| 2 | OCR Layer | Recover text from scanned pages only when required |
| 3 | Information Extraction | Extract demographics, diagnoses, medications, procedures, and follow-up items |
| 4 | Agent State | Hold documents, facts, conflicts, traces, and outputs |
| 5 | Planner | Select the next safe action |
| 6 | Conflict Detection | Preserve contradictions for clinician review |
| 7 | Medication Reconciliation | Compare admission and discharge medication evidence |
| 8 | Safety Validator | Enforce missing, pending, and conflict safeguards |
| 9 | Confidence Generator | Build per-field confidence and evidence reports |
| 10 | Output Writer | Persist JSON, markdown, trace, and learning artifacts |

## System Workflow

### Agent Loop

```mermaid
flowchart TD
    O[Observe State] --> P[Plan]
    P --> S[Select Tool]
    S --> X[Execute]
    X --> E[Evaluate Result]
    E --> U[Update State]
    U --> O
    E --> R[Repeat Until Complete or Limit Reached]
```

| Step | Action | Result |
|---|---|---|
| 1 | Observe | Inspect current state and completed tools |
| 2 | Plan | Choose the next safe action |
| 3 | Select Tool | Pick the next tool from the fixed sequence |
| 4 | Execute | Run the tool and capture output |
| 5 | Evaluate | Inspect tool result and errors |
| 6 | Update State | Store documents, facts, conflicts, and outputs |
| 7 | Repeat | Re-run planning until complete or the iteration limit is reached |

### Part 1 Workflow

```mermaid
flowchart LR
    A[Input PDF or Folder] --> B[Read Patient Documents]
    B --> C[Extract Structured Information]
    C --> D[Detect Conflicts]
    D --> E[Medication Reconciliation]
    E --> F[Compose Summary]
    F --> G[Safety Validation]
    G --> H[Discharge Summary JSON / MD]
    G --> I[Trace / Confidence / Validation Reports]
```

| Stage | Component | Purpose |
|---|---|---|
| 1 | CLI | Accept a single PDF or a folder |
| 2 | PDF Reader | Extract text locally and OCR only when needed |
| 3 | Information Extractor | Convert clinical text into structured facts |
| 4 | Conflict Detector | Preserve contradictions and surface review flags |
| 5 | Medication Reconciliation | Compare admission and discharge medication evidence |
| 6 | Summary Composer | Assemble evidence-backed discharge-summary fields |
| 7 | Safety Validator | Ensure missing, pending, and conflicting fields remain explicit |
| 8 | Output Writer | Persist JSON, markdown, trace, and confidence artifacts |

### Part 2 Workflow

```mermaid
flowchart LR
    A[Discharge Summary] --> B[Correction Memory]
    B --> C[Candidate Summary]
    C --> D[Simulated Doctor Review]
    D --> E[Metrics]
    E --> F[Learning Engine]
    F --> G[Updated Memory]
    G --> B
```

| Stage | Component | Purpose |
|---|---|---|
| 1 | Load Part 1 Output | Start from `discharge_summary.json` |
| 2 | Correction Memory | Apply previously learned corrections |
| 3 | Candidate Summary | Produce the current learned draft |
| 4 | Simulated Reviewer | Generate a consistent clinician-edited target |
| 5 | Metrics | Measure edit burden and section accuracy |
| 6 | Learning Engine | Learn recurring correction patterns |
| 7 | Persistent Memory | Save corrections for future runs |
| 8 | Reports | Write metrics, comparison, and learning documents |

## Repository Structure

```text
Dscribe/
|-- src/
|   |-- agent/
|   |-- tools/
|   |-- models/
|   `-- learning/
|-- output/
|-- main.py
|-- part2.py
|-- requirements.txt
|-- README.md
`-- .env.example
```

| Path | Purpose |
|---|---|
| `src/agent/` | Planner, state, and Part 1 orchestration logic |
| `src/tools/` | PDF ingestion, OCR, extraction, reconciliation, conflict detection, safety validation, and prompt helpers |
| `src/models/` | Pydantic schemas shared across the system |
| `src/learning/` | Part 2 learning layer, metrics, correction memory, and evaluation runner |
| `output/` | Generated artifacts from Part 1 and Part 2 |
| `main.py` | Part 1 CLI entrypoint |
| `part2.py` | Part 2 CLI entrypoint |
| `requirements.txt` | Python dependency list |
| `.env.example` | Environment variable template |

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| PDF Processing | PyMuPDF |
| Schemas | Pydantic |
| Environment Config | python-dotenv |
| Data Handling | pandas |
| OCR / LLM API | Google Gemini API |

## Dataset

The synthetic patient PDFs used for evaluation were supplied as part of the Dscribe take-home assignment and are therefore not included in this repository.

To run the project, provide a compatible clinical PDF and execute:

python main.py --pdf <path_to_pdf>

## Core Components

| Component | File | Responsibility |
|---|---|---|
| PDF Reader | `src/tools/pdf_reader.py` | Read PDFs, use local text first, OCR low-text pages, and cache page text |
| OCR / Gemini Client | `src/tools/gemini_client.py` | Validate models, handle fallback, retry requests, and perform OCR/generation |
| Information Extractor | `src/tools/information_extractor.py` | Extract structured clinical facts from document text |
| Planner | `src/agent/planner.py` | Select the next tool in a deterministic order |
| Agent State | `src/agent/state.py` | Store documents, facts, traces, conflicts, and outputs |
| Medication Reconciliation | `src/tools/medication_reconciliation.py` | Compare admission and discharge medication evidence |
| Conflict Detector | `src/tools/conflict_detector.py` | Preserve contradictory evidence for review |
| Safety Validator | `src/tools/safety_validator.py` | Check missing, pending, conflicting, and unsupported content |
| Confidence Generator | `src/agent/discharge_agent.py` | Build per-field confidence and evidence reports |
| Learning Layer | `src/learning/*` | Simulate doctor edits, learn correction patterns, and produce Part 2 reports |

## Safety & Reliability

### Why this design?

- Safety over autonomy: the system refuses to invent facts.
- Traceability over opacity: important outputs carry source evidence.
- Evidence over hallucination: unsupported claims are labeled explicitly.
- Clinician review over automated decisions: conflicts and ambiguous items become review flags.
- Auditability over black-box behavior: the agent loop, validation, and confidence reports are written to disk.

### Safety guarantees

- No hallucination policy
- Missing values remain explicit
- Conflicts are preserved instead of silently resolved
- Pending results remain pending
- Medication changes requiring review are flagged
- Confidence is derived from evidence, not guessed

### Reliability safeguards

- Startup Gemini model validation
- Fallback model support
- Rate-limit handling and retry logic
- OCR batching to reduce quota pressure
- Cache-based reuse of extracted page text
- Bounded iteration limit in the agent loop

## Confidence Framework

Confidence is deterministic and evidence-driven.

| Confidence | Meaning |
|---|---|
| High | Multiple consistent pages, strong evidence quality, no conflict |
| Medium | Clear supporting evidence with moderate consistency |
| Low | Missing evidence, conflicting evidence, weak extraction quality, or inferred-only data |

### Confidence Report Contents

- value
- confidence
- evidence pages
- source snippets
- conflict status
- extraction method

The confidence report is written to `output/confidence_report.json`.

## Learning Framework (Part 2)

Part 2 is NOT model training.

The system does not train or fine-tune an LLM. Instead, the learning layer stores recurring correction patterns in persistent memory and applies those corrections to future summaries. Clinical facts are never invented, and the underlying Part 1 extraction and safety behavior remain unchanged.

### Learning files

- `output/correction_memory.json`
- `output/learning_history.json`

### Reward Function

The reward increases when the candidate summary requires fewer clinician edits.

| Metric | Meaning |
|---|---|
| Normalized edit distance | Distance between the candidate summary and the simulated doctor-edited summary |
| Section-level accuracy | How many major sections match exactly after canonicalization |

### Part 1 vs Part 2

| Capability | Part 1 | Part 2 |
|---|---:|---:|
| Summary Generation | Yes | |
| Safety Validation | Yes | |
| Learning | | Yes |
| Correction Memory | | Yes |
| Evaluation Metrics | | Yes |
| Conflict Preservation | Yes | Yes |
| Confidence Reporting | Yes | |

### Part 2 Learning Diagram

```mermaid
flowchart LR
    A[Discharge Summary] --> B[Correction Memory]
    B --> C[Candidate Summary]
    C --> D[Simulated Doctor Review]
    D --> E[Metrics]
    E --> F[Learning Engine]
    F --> G[Updated Memory]
```

## Output Artifacts

| Artifact | Description |
|---|---|
| `output/discharge_summary.json` | Final structured discharge-summary draft |
| `output/discharge_summary.md` | Human-readable markdown summary |
| `output/trace.json` | Agent step-by-step execution trace |
| `output/confidence_report.json` | Per-field confidence, evidence, and method report |
| `output/extraction_validation_report.json` | Field validation and backfill audit report |
| `output/run_stats.json` | Runtime statistics, OCR stats, and Gemini usage |
| `output/learning_metrics.json` | Part 2 metrics, baseline/post-learning scores, and improvement |
| `output/learning_report.md` | Narrative report of learning outcomes |
| `output/before_after_comparison.md` | Baseline vs learned summary comparison |
| `output/correction_memory.json` | Persistent learned correction patterns |
| `output/learning_history.json` | Historical record of learning runs |
| `output/improvement_curve.png` | Improvement curve visualization |

## Repository Hygiene

The following files and directories should not be committed to GitHub:

- `.env`
- patient PDF files
- `venv/`
- cache files under `.cache/`
- temporary OCR images under `tmp_pdf_images/`
- generated outputs under `output/`

These are environment-specific, generated, or sensitive artifacts and should stay out of the repository history.

## How To Run

### Part 1

Install dependencies:

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

Configure environment:

```powershell
copy .env.example .env
```

Set `GEMINI_API_KEY` in `.env`.

Run with a single PDF:

Windows / PowerShell:

```powershell
venv\Scripts\python.exe main.py --pdf "patient 2 (1).pdf"
```

Run with a folder of PDFs:

Windows / PowerShell:

```powershell
venv\Scripts\python.exe main.py --patient_folder ./patients/patient_1
```

Optional flags:

Windows / PowerShell:

```powershell
venv\Scripts\python.exe main.py --pdf "patient 2 (1).pdf" --cache
venv\Scripts\python.exe main.py --pdf "patient 2 (1).pdf" --cache --refresh-cache
venv\Scripts\python.exe main.py --pdf "patient 2 (1).pdf" --cache --debug
```

### Part 2

Windows / PowerShell:

```powershell
venv\Scripts\python.exe part2.py --input output/discharge_summary.json --output_dir output --runs 3
```

On Linux or macOS, the equivalent virtual-environment paths may differ.

## Sample Outputs

### Safety-first example

```json
{
  "allergies": {
    "value": "CONFLICT DETECTED",
    "confidence": "low",
    "evidence_pages": [16, 17],
    "source_snippets": [
      "Allergy status: Not Known",
      "Conflicting allergy entry found"
    ],
    "conflict": true,
    "method": "OCR"
  }
}
```

### Missing field example

```json
{
  "discharge_date": {
    "value": "MISSING",
    "confidence": "low",
    "evidence_pages": [],
    "source_snippets": [],
    "conflict": false,
    "method": "text"
  }
}
```

### Pending results example

```json
{
  "pending_results": {
    "value": "Urine culture and sensitivity sent - report awaited",
    "confidence": "medium",
    "evidence_pages": [12],
    "source_snippets": ["Urine culture and sensitivity sent - report awaited"],
    "conflict": false,
    "method": "OCR"
  }
}
```

## Performance Optimizations

| Optimization | Effect |
|---|---|
| OCR batching | Reduces Gemini calls on large scanned PDFs |
| Local text-first extraction | Skips OCR when page text is already available |
| Page cache | Reuses previously extracted page text |
| Retry handling | Helps recover from transient Gemini failures and rate limits |
| Request counting | Makes Gemini usage observable and auditable |

## Design Decisions

### Why a deterministic planner?

A deterministic planner is easier to audit, safer for healthcare review, and less likely to drift into unstable behavior.

### Why OCR caching?

Large clinical PDFs are expensive to OCR. Page-level caching avoids repeating work on unchanged documents and helps keep Gemini usage within quota.

### Why confidence reports?

Clinician reviewers need to see which fields are well supported and which are fragile. Confidence reporting makes that visible without hiding the evidence trail.

### Why medication reconciliation?

Medication discrepancies are clinically important and often appear across multiple sections of the chart. Reconciliation surfaces additions, removals, and changes explicitly.

### Why conflict preservation?

Conflicts should not be silently resolved in a healthcare workflow. The system preserves them and escalates them to the clinician.

### Why keep Part 2 separate?

Part 2 is an evaluation and correction-learning layer. Keeping it separate ensures Part 1 remains stable, auditable, and submission-safe.

## Limitations

- Scanned PDF quality still affects OCR accuracy.
- Mixed-patient PDFs can create legitimate conflict cases.
- The planner is deterministic, so it is easier to audit than a fully adaptive agent but less flexible.
- Gemini availability depends on API access and model support.
- Some fields may remain `MISSING` when the source documents do not explicitly support them.
- Part 2 stores recurring correction patterns rather than training or fine-tuning an LLM.
- Part 2 improves future summaries through correction memory, but it does not invent new facts or resolve evidence conflicts.

## Future Improvements

- Add page-type classification for better section targeting
- Improve sentence-level provenance
- Calibrate confidence scoring using labeled data
- Add regression tests over de-identified discharge packets
- Expand review workflows for conflicts and ambiguous fields
- Add richer learning metrics for Part 2

## Assignment Compliance

### Part 1

- Agentic workflow: implemented, verified in `output/trace.json`
- Planning and re-planning: implemented, verified in `output/trace.json`
- OCR pipeline with local-first extraction: implemented, verified in `output/run_stats.json`
- Caching and failure handling: implemented, verified in `output/run_stats.json`
- Safety validation and conflict preservation: implemented, verified in `output/discharge_summary.json` and `output/trace.json`
- Confidence reporting: implemented, verified in `output/confidence_report.json`
- CLI usability: implemented, verified in `main.py` and the documented run commands

### Part 2

- Simulated doctor reviewer: implemented, verified in `output/learning_history.json`
- Reward function: implemented, verified in `output/learning_metrics.json`
- Persistent correction memory: implemented, verified in `output/correction_memory.json`
- Multi-run evaluation: implemented, verified in `output/learning_metrics.json`
- Before/after comparison: implemented, verified in `output/before_after_comparison.md`
- Improvement reporting: implemented, verified in `output/learning_report.md` and `output/improvement_curve.png`
- Separate learning layer: implemented, verified in `part2.py` and `src/learning/*`
- Safety guarantees preserved: implemented, verified in `output/discharge_summary.json` and `output/confidence_report.json`

### Observed demo results

- Baseline score improved from `0.9559` to `1.0000` in the first documented demo run.
- Later runs converged to `1.0000` baseline and `1.0000` post-learning after memory persistence.
- Section-level accuracy improved to `1.0000`.
- Edit burden decreased to zero in later runs.

The earlier improvement appears because the candidate summary still needed corrections before the memory had fully converged. In later runs, the persistent correction memory had already learned the recurring patterns, so the baseline candidate matched the simulated doctor reviewer and no additional edits were required.

## Conclusion

This project is structured for technical review rather than marketing. It is conservative, auditable, and aligned with clinician oversight.

Part 1 provides the discharge-summary extraction pipeline. Part 2 adds a separate learning layer that reduces edit burden across repeated review runs without changing the original extraction system.
