# AI-Assisted Health Insurance Claim Verification System

An assistive, modular Python + LangGraph system that processes health insurance claim PDFs, extracts structured patient and billing fields, validates claims against predefined consistency rules, and retrieves relevant insurance policy clauses using a TF-IDF + cosine similarity RAG pipeline.

> **Important Disclaimer:** This system is strictly an **assistive decision-support tool** for human claim reviewers. It does **not** autonomously approve or reject insurance claims.

---

## Objectives

1. **Document Processing & Information Extraction:** Extract and clean text from claim PDFs (`claim_form`, `hospital_invoice`, `discharge_summary`) using PyMuPDF and extract key fields into structured JSON.
2. **Claim Validation:** Detect missing mandatory documents, missing required fields, cross-document mismatches (patient name, policy number, hospital name), invalid/out-of-policy dates, and invoice-vs-claim amount discrepancies.
3. **Policy Clause Retrieval (RAG):** Index an insurance policy PDF with TF-IDF and retrieve the most relevant policy clauses with source references (`filename | Page X | Section`) using cosine similarity.
4. **LangGraph Orchestration:** Connect Extraction (Node A), Policy Retrieval (Node B), Claim Validation (Node C), and Final Assessment Generation (Node D) via a shared state and conditional routing.
5. **Structured JSON Assessment:** Output a clear preliminary claim assessment indicating whether the claim appears consistent or requires further human review.

---

## Tech Stack & Libraries

| Area | Technology / Library |
|---|---|
| Language & Design | Python 3.12, Object-Oriented Programming (OOP) |
| PDF Processing | PyMuPDF (`pymupdf`) |
| Information Extraction | Regular Expressions (`re`), rule-based NLP |
| RAG & Retrieval | `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`), `numpy` |
| Workflow Orchestration | `langgraph`, `langchain-core` |
| Testing | `pytest` |
| Output Format | Structured JSON |

---

## Project Structure

```text
├── main.py                              # CLI entry point
├── requirements.txt                     # Python dependencies
├── datasets/                            # Sample policy & claim PDFs
│   ├── README.md
│   ├── policy/
│   │   └── health_insurance_policy.pdf
│   ├── claim_valid/                     # Complete, consistent claim (3 PDFs)
│   └── claim_inconsistent/              # Incomplete/mismatched claim (2 PDFs)
├── outputs/                             # Generated JSON assessment reports
│   ├── assessment_claim_valid.json
│   └── assessment_claim_inconsistent.json
├── scripts/
│   └── generate_sample_pdfs.py          # Script to regenerate sample PDFs
├── src/
│   ├── config.py                        # Constants, mandatory docs, required fields
│   ├── models/schemas.py                # Structured dataclasses
│   ├── utilities/
│   │   ├── pdf_reader.py                # PyMuPDF reader with error handling
│   │   └── text_cleaner.py              # Text cleaning & overlapping chunker
│   ├── helpers/
│   │   ├── date_parser.py               # Multi-format date parser (ISO-8601)
│   │   └── field_extractor.py           # Regex + keyword document classifier
│   ├── tools/
│   │   ├── extraction_tool.py           # Node A tool: PDF extraction & consolidation
│   │   ├── rag_retriever.py             # Node B tool: TF-IDF + cosine similarity RAG
│   │   └── claim_validator.py           # Node C tool: validation rules engine
│   ├── prompts/
│   │   └── assessment_templates.py      # Assessment summaries & disclaimer
│   └── workflow/
│       ├── state.py                     # LangGraph shared ClaimVerificationState
│       ├── nodes.py                     # Nodes A, B, C, D & conditional router
│       └── graph.py                     # StateGraph builder & runner
└── tests/                               # Unit & integration tests
```

---

## Setup & Usage Guide

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. (Optional) Regenerate Sample PDFs

```powershell
.venv\Scripts\python.exe -m scripts.generate_sample_pdfs
```

### 3. Run Claim Verification via CLI

**Verify the valid sample claim:**
```powershell
.venv\Scripts\python.exe main.py `
  --claim-dir datasets/claim_valid `
  --policy datasets/policy/health_insurance_policy.pdf `
  --output outputs/assessment_claim_valid.json
```

**Verify the inconsistent sample claim:**
```powershell
.venv\Scripts\python.exe main.py `
  --claim-dir datasets/claim_inconsistent `
  --policy datasets/policy/health_insurance_policy.pdf `
  --output outputs/assessment_claim_inconsistent.json
```

**Verify specific PDF files:**
```powershell
.venv\Scripts\python.exe main.py `
  --claim-files datasets/claim_valid/claim_form.pdf datasets/claim_valid/hospital_invoice.pdf `
  --policy datasets/policy/health_insurance_policy.pdf
```

### 4. Run Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## Sample Input & Output

- **Sample Inputs:**
  - `datasets/claim_valid/`: `claim_form.pdf`, `hospital_invoice.pdf`, `discharge_summary.pdf` for patient *Aarav Mehta* (Acute Appendicitis, `$4,250.00`).
  - `datasets/claim_inconsistent/`: `claim_form.pdf` and `hospital_invoice.pdf` for *Rohan Sharma* / *Rohan S. Verma* (missing discharge summary, name mismatch, `$5,200.00` vs `$6,500.00` mismatch, dates outside policy period, elective cosmetic procedure).
- **Sample Outputs:**
  - `outputs/assessment_claim_valid.json` -> `"status": "CONSISTENT_WITH_DOCUMENTS_AND_POLICY"`
  - `outputs/assessment_claim_inconsistent.json` -> `"status": "FURTHER_REVIEW_REQUIRED"`

---

## How Each Component Works

### 1. Document Parsing & Information Extraction
- `PDFReader` (`src/utilities/pdf_reader.py`) uses `pymupdf` to extract text page by page and gracefully catches missing, encrypted, or corrupted PDFs.
- `TextCleaner` (`src/utilities/text_cleaner.py`) normalizes whitespace, line breaks, and control characters.
- `FieldExtractor` (`src/helpers/field_extractor.py`) classifies each document (`claim_form`, `hospital_invoice`, `discharge_summary`) and extracts `patient_name`, `policy_number`, `hospital_name`, `admission_date`, `discharge_date`, `diagnosis`, `treatment_details`, `total_invoice_amount`, and `claim_amount` using regular expressions.

### 2. Basic RAG Implementation (TF-IDF + Cosine Similarity)
- `PolicyRAGRetriever` (`src/tools/rag_retriever.py`) loads `health_insurance_policy.pdf`, splits each page into overlapping chunks (`chunk_size=450`, `chunk_overlap=80`), and records page numbers and section headings.
- Chunks are vectorized with `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))`.
- Queries built from the extracted diagnosis, treatment details, and claim requirements are matched against the policy matrix via `cosine_similarity`, returning the top-k clauses with similarity scores and source references.

### 3. LangGraph AI Workflow
The pipeline is organized as a static `StateGraph` (`src/workflow/graph.py`) with a shared `ClaimVerificationState`:

```text
START -> [Node A: process_documents]
            |-- (readable docs found) --> [Node B: retrieve_policy_clauses] -> [Node C: validate_claim] -> [Node D: generate_assessment] -> END
            |-- (no readable docs) -----> [Node D: generate_assessment] -> END
```

- **Conditional Edge (`route_after_extraction`):** If no readable claim PDFs are found, the graph skips policy retrieval and jumps directly to final assessment generation so the error report is produced cleanly without wasted retrieval work.
