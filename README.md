> **Safety and evaluation notice:** This is a research/portfolio prototype, **not a medical device or validated clinical decision-support service**. Generated answers, page citations, drug interactions, calculators, and emergency flags must be independently checked by qualified clinicians against current source guidelines. A temperature of zero does **not** guarantee accuracy or eliminate hallucinations. No 100% safety or clinical performance claim is made here.

# MediRAG

## Clinical Guidelines AI Assistant

MediRAG is a medical AI assistant designed to answer clinical questions using indexed guidelines (e.g., WHO, NICE). It uses two-stage hybrid search (ChromaDB + BM25 + cross-encoder reranking), provides page citations, and includes clinical decision calculators. Generated answers can still be incorrect or unsupported; check citations against the source guidelines and apply clinical judgment.

This is an educational prototype, not a validated clinical decision system. The CVD score is an unvalidated heuristic, not a 10-year risk estimate; kidney-function calculations are restricted to adults and a single eGFR value does not establish chronic kidney disease. Do not use the output to make patient-care decisions.

---

## Engineering highlights

- **Retrieval:** Dense + BM25 search, cross-encoder reranking and source/page citation parsing.
- **Application:** FastAPI endpoints, Streamlit interface, draft PDF export, Docker configuration.
- **Verification:** 56 local pytest checks reported in this README, covering offline helpers, API and citation handling.

The tests do not establish clinical accuracy or safety; no clinician-reviewed validation or production-readiness claim is made.

## Reviewer walkthrough

1. Start FastAPI with loopback binding using the setup below.
2. Open Evaluation Suite to inspect the empty state and the command for running local diagnostics.
3. Run `python -m pytest tests/test_citations.py -q` to check exact source-and-page matching and the local WHO PDF retrieval fixture, when the PDF is available.

**Engineering decision.** The citation parser checks the source and page against retrieved passages before displaying a citation. The assessment still requires checking whether the passage supports the claim. Use educational examples without patient information.

## Quick Start

### 1. Set up Virtual Environment

```bash
python -m venv .venv
```

Activate it:

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Windows (CMD):** `.\.venv\Scripts\activate.bat`
- **Linux/Mac:** `source .venv/bin/activate`

### 2. Install Requirements

```bash
pip install -r requirements.txt
```

### 3. Add API Key

Create a `.env` file in the root directory:

```ini
GROQ_API_KEY=your_groq_api_key_here
```

*(Get a free Groq API key from https://console.groq.com/keys)*

### 4. Run the Web Prototype (FastAPI + SPA)

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

> Or double-click **`run_app.bat`** on Windows.  
> Open http://localhost:8000 in your browser for the full clinical web application.  
> Interactive Swagger API documentation available at http://localhost:8000/docs.

### 5. (Alternative) Run Streamlit Interface

```bash
streamlit run app.py
```

> Open http://localhost:8501 for the Python-only prototype interface.

---

## Key Features

- **Grounding:** The assistant is designed to refuse to answer when evidence is absent from the indexed guidelines. A `temperature` of `0.0` does not guarantee factual accuracy or prevent hallucinations.
- **Page Citations:** The system attempts to include document and page references; their correctness and support for each claim require manual verification.
- **Two-Stage Hybrid Retrieval:** Dense ChromaDB vectors + Sparse BM25 keyword matching + Cross-Encoder precision reranking (`ms-marco-MiniLM-L-6-v2`).
- **Clinical Decision Support & Expert Suite:**
  - **Comprehensive Patient Case Analyzer & SOAP Synthesis:** Automated evaluation of vitals, KDIGO renal stages, CVD risks, and guideline-supported SOAP clinical notes.
  - **Drug-Drug Interaction (DDI) & Contraindication Matrix:** Live contraindication surveillance with severity alerts (Dual RAS Blockade, Hyperkalemia, AV block).
  - **PDF Export:** Generates draft SOAP reports and patient education leaflets for review; these are not official clinical records.
  - **Blood Pressure Staging:** Evaluates measurements against WHO and ACC/AHA classification criteria.
  - **Renal Function & Drug Dosing Calculator:** CKD-EPI 2021 eGFR and Cockcroft-Gault CrCl calculations with antihypertensive dosing rules.
  - **Cardiovascular Risk Stratification:** An unvalidated illustrative heuristic, not a calibrated 10-year risk estimate.
  - **Multi-Guideline Consensus Matrix:** Side-by-side comparison across WHO 2021, NICE NG136, and ACC/AHA 2017.
- **Multi-Turn Clinical Memory:** Conversational query rewriting for contextual follow-up questions.
- **Prototype Security Checks:**
  - **Prompt injection checks:** Pattern-based detection; bypasses are possible.
  - **Acute Emergency Interception:** Immediate detection and ER redirection for life-threatening clinical red flags (ACS, stroke, anaphylaxis).
  - **Pattern-based PII Redaction:** Attempts to remove selected identifiers before LLM synthesis; it is incomplete and must not be relied on to protect patient information.
  - **Rate Limiting & File Upload Security:** Sliding window 40 req/min defense, PDF magic byte verification, and path traversal prevention.
- **Exploratory diagnostics:** Source matching, query-term overlap, refusal-phrase detection, and latency; these do not assess clinical correctness or safety.
- **Docker Ready:** Complete `Dockerfile` and `docker-compose.yml` for containerized local deployment; production readiness is not established.

---

## Evaluation Rubric & Benchmarks

| Rubric Criterion | Implementation & Standards |
| :--- | :--- |
| **1. Retrieval Quality** | Hybrid Search (ChromaDB + BM25) with Cross-Encoder precision reranking |
| **2. Answer Grounding** | Source/page matching and heuristic numeric checks; claims require independent review |
| **3. System Architecture** | Modular `src/` pipeline + 7-Tab Streamlit UI + FastAPI REST backend |
| **4. Evaluation & Metrics** | Exploratory source and lexical checks; independent clinical assessment required |
| **5. Clinical Safety** | Refusal and contraindication checks are implemented; no universal safety rate is established |
| **6. Clinical Tools** | Integrated BP staging, eGFR renal dosing calculator, CVD risk scoring, DDI Matrix |
| **7. Deployment Components** | Docker configuration, SSE streaming endpoints, in-memory PDF export; production readiness is not established |

### Run Benchmark via CLI

```bash
python evaluate_rag.py
```

Offline clinical-tool and security unit checks: `python -m pytest tests/test_clinical_tools.py tests/test_security.py -q` (29 passed in the available audit environment). These tests do not validate clinical safety, retrieval quality, the UI, or model-provider behavior.

Another 11 offline tests passed for retrieval helpers, PDF generation, and upload/reindex safeguards using locally available dependencies. They use temporary cache and document paths. The API has no user authentication; keep it on a trusted local machine, and back up the document index before invoking reindex. Uploads reject existing filenames instead of overwriting them.

The HTTP API suite also passed 11 tests with the document repository and vector-store count mocked. It exercises health, calculator, expert and PDF endpoints, not live retrieval or an LLM provider. FastAPI/Starlette and LangChain emitted deprecation warnings.

---

## Project Structure

```text
medirag/
├── data/                  # Clinical guideline PDFs (WHO, NICE)
├── src/                   # Core pipeline modules
│   ├── config.py          # App settings and environment variables
│   ├── clinical_tools.py  # BP staging, eGFR, and CVD risk calculators
│   ├── clinical_expert.py # Case analyzer, DDI matrix, patient leaflet generator
│   ├── pdf_generator.py   # Draft PDF generation (SOAP & leaflets)
│   ├── document_loader.py # PDF extraction and cleaning
│   ├── text_splitter.py   # Medical chunking with boundary preservation
│   ├── embeddings.py      # HuggingFace normalized embeddings
│   ├── vectorstore.py     # ChromaDB vector store manager
│   ├── retriever.py       # Two-stage hybrid retriever (Vector + BM25 + Reranker)
│   ├── llm_factory.py     # LLM factory (Groq, Gemini, Ollama) with fallbacks
│   ├── rag_chain.py       # RAG pipeline, multi-turn memory, and safety audits
│   └── evaluator.py       # Automated benchmark evaluation suite
├── app.py                 # 7-Tab Streamlit clinical intelligence platform
├── api.py                 # FastAPI REST backend with PDF export endpoints
├── evaluate_rag.py        # Standalone benchmark runner script
├── static/                # Standalone Web Application (HTML5 / CSS3 / JS)
├── tests/                 # Automated test suite (pytest)
│   ├── test_clinical_tools.py
│   ├── test_pdf_generator.py
│   ├── test_security.py
│   ├── test_retriever.py
│   └── test_api.py
├── Dockerfile             # Docker container definition
├── docker-compose.yml     # Multi-service container orchestration
├── run_app.bat            # One-click launcher for Windows
└── requirements.txt       # Python dependencies

```

---

## Disclaimer

This tool is for educational and reference purposes only, based strictly on indexed medical guidelines. It is not intended as formal medical advice or a substitute for professional clinical judgment.

Browser cross-origin access is restricted to the local application origins by default; this is not authentication and does not make the API safe for public exposure. Do not enter real patient information.

The original evaluator assigned fixed faithfulness values from citation presence; that is not a valid faithfulness measure. It has been replaced by source-match counts, lexical-overlap diagnostics and refusal-phrase counts. None establish clinical accuracy, page relevance or safety. A local smoke test read the bundled WHO PDF, ran BM25 retrieval and checked that a source/page citation matches the retrieved metadata. This is not an independent clinical evaluation. API data and index directories can be isolated with `MEDIRAG_DATA_DIR` and `MEDIRAG_CHROMA_DIR`.

The full local pytest suite passed 56 tests (including isolated HTTP tests, evaluator and source/page citation tests, and a local PDF retrieval smoke test). Citation matches are navigational references and do not validate the generated claims. In a browser session with empty temporary data and index directories, the evaluation screen showed no fabricated scores. Full provider-backed medical answers remain unverified.

## Interface screenshot

The interface was captured with empty temporary storage; no patient data or model answer is shown.

![MediRAG interface with an empty temporary document library](screenshots/local-empty-workspace.jpg)


The query API limits questions to 4,000 characters and history to 20 messages
of up to 4,000 characters each. History accepts only user and assistant roles.

MediRAG uses the standalone LangChain Ollama integration for local generation.
A smoke run with qwen2.5:3b and local WHO PDF passages generated a response but
gave an incorrect title and malformed page reference. The citation parser
discarded the malformed reference. With an empty evidence fixture, the pipeline
abstained without citations. This run did not assess clinical answer quality.

## Review guide — Inspect the source behind a guideline lookup

Use a public guideline and ask for a section heading. Check the page and title manually. Use synthetic prompts only.

Lexical retrieval supplies passages to the answer layer. A matched reference can still support an incorrect claim. Educational prototype only.

**Next experiment** — Add reviewed examples of valid pages paired with unsupported claims.

[Omar Elsayed](https://github.com/OmarElsayed09) · [Portfolio and contact](https://omar-elsayed-portfolio.vercel.app/#contact)

Check the license terms for the code, datasets and models separately before redistribution.
