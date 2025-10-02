# Agentic Finance RAG

Agentic Finance RAG is an end‑to‑end Retrieval‑Augmented Generation system
designed to transform messy, real‑world financial documents into
actionable insights. It ingests SEC 10‑K/10‑Q filings, annual reports,
Environmental/Social/Governance (ESG) disclosures and other investor
materials, extracts both structured tables and unstructured narrative,
stores them in a vector database and exposes a question‑answering API
backed by large language models. Financial analysts and decision makers
interact with the system through a React‑based frontend that supports
complex queries, on‑the‑fly calculations and rich visualisations.

## Problem Statement & Business Context

Financial professionals are inundated with information. Corporate filings
contain hundreds of pages of text, dozens of tables and appendices,
written in dense legal language. Extracting insights like growth rates,
debt ratios or risk factors requires painstaking manual effort. As
reporting becomes more frequent (quarterly or even continuous) and
broader (covering ESG/RSE information), manual analysis no longer
scales.

Agentic Finance RAG addresses this bottleneck by combining modern
retrieval techniques with generative AI. It can ingest and index
voluminous documents, retrieve the most relevant passages for a given
query, call bespoke calculation tools and generate responses that
cite their sources. The goal is not to replace analysts but to
augment them with fast, explainable insights.

## Core Features

* **Multi‑source ingestion** – Download filings directly from the SEC
  EDGAR API, scrape investor relations sites and ingest local PDFs. OCR
  via Tesseract unlocks scanned documents. Tables are extracted using
  `pdfplumber`/`tabula-py` and combined with narrative text.
* **Preprocessing and metadata tagging** – Documents are split into
  overlapping windows of ~512 tokens with 50‑token overlap. Each
  chunk retains metadata such as company, year, section and page.
* **Vector indexing with FAISS** – Each chunk is embedded using
  OpenAI's `text-embedding-3-small` model (1536 dimensions). A
  persistent FAISS index stores embeddings on disk and can be
  reloaded between sessions. The index and metadata are backed up to
  Azure Blob Storage for resilience.
* **Agentic reasoning** – A LangChain ReAct agent orchestrates
  retrieval, tool invocation and answer generation. The agent has
  access to tools for compound annual growth rate, ratios and KPI
  comparisons and can decide when to call them. If LangChain is
  unavailable the system falls back to a simple summarisation of the
  retrieved context.
* **FastAPI backend** – Exposes RESTful endpoints for querying,
  uploading new documents and monitoring metrics. Pydantic models
  provide request/response validation. Unit tests ensure core
  functionality.
* **React frontend** – Offers a clean interface with an autocomplete
  query box, answer cards that list sources, KPI charts and system
  metrics. All API calls are abstracted behind an Axios service.
* **MLOps integration** – Embedding models, retrieval configurations
  and prompts are logged to MLflow. Azure Monitor tracks drift in
  query embeddings and triggers retraining via Azure ML pipelines
  defined in YAML. The FAISS index can be rebuilt automatically when
  significant drift is detected.
* **Dockerised deployment** – The entire stack runs in Docker
  containers. A `docker-compose.yml` file launches the backend,
  frontend and MLflow tracking server with persistent volumes for
  indexes and artifacts.

## Refactoring Improvements

The original version of this project coupled document ingestion
directly into the FastAPI backend and scattered configuration values
throughout the codebase. In this refactored release the following
improvements have been introduced:

* **Decoupled ingestion** – The ingestion pipeline now lives in the
  standalone `ingestion/` package and can be run as a separate job or
  Azure ML pipeline. The FastAPI service simply loads the latest
  vector index from disk or Azure Blob Storage on startup and never
  performs ingestion itself.
* **Unified configuration** – A single YAML file (`config/config.yaml`)
  defines all non‑secret parameters (e.g. vector store type,
  retrieval settings, FinOps budgets). Sensitive values live in
  `config/secrets.json` which is excluded from version control. The
  `utils/config_loader.py` module centralises loading and merging
  configuration from YAML, secrets and environment variables.
* **Vector store abstraction** – Retrieval is now implemented via a
  pluggable interface in `app/core/vector_store.py`. FAISS is
  provided by default but swapping in Chroma, Pinecone or Azure
  Cognitive Search requires only implementing a new subclass and
  setting `vector_store_type` in the config.
* **Late binding & dependency injection** – Modules no longer import
  configuration or global variables at definition time. All
  parameters are passed through helper functions or read lazily via
  the config loader, making the codebase easier to test and extend.
* **Clean package layout** – The backend logic resides in the
  top‑level `app/` package, ingestion scripts in `ingestion/`, common
  helpers in `utils/` and tests under `tests/`. This separation of
  concerns makes it clear which components run where and simplifies
  deployment.

## Architecture Overview

### Ingestion Pipeline

1. **Data acquisition** – The `ingestion/sec_ingest.py` module
   constructs calls to the SEC EDGAR API to retrieve recent filings.
   The `ingestion/pdf_ingest.py` script extracts text from PDFs,
   performing OCR when necessary. Each page becomes a document
   annotated with metadata.
2. **Preprocessing** – `ingestion/preprocess.py` splits documents
   into overlapping chunks. Overlap helps maintain context between
   neighbouring chunks.
3. **Index construction** – In the refactored pipeline the
   `ingestion/index_builder.py` and `ingestion/pipeline.py` modules
   compute embeddings for each chunk using the configured model and
   write them into the vector store via the `FinanceRetriever`. The
   resulting index and its metadata are stored on disk (e.g. in
   `faiss.index` and `faiss.index.meta`) and can optionally be
   uploaded to Azure Blob Storage for persistence.

### Backend and Agent

The FastAPI service resides in the top‑level `app/` package. Its sole
responsibility is to serve queries; it does **not** perform
ingestion. The main endpoints are:

* `POST /query` – Accepts a natural language question and an optional
  `top_k`. The `FinanceAgent` embeds the query, retrieves the
  specified number of context chunks and either uses a ReAct‑style
  LangChain agent to reason or falls back to summarisation. The
  response includes the answer and metadata for each source chunk.
* `GET /health` – Returns basic system status including the index
  size and the current timestamp. This can be extended to include
  memory usage or other diagnostics.

Because ingestion is decoupled, there is no `/ingest` endpoint in the
FastAPI app. To add new documents you must run the ingestion
pipeline separately (see the [`ingestion/pipeline.py` script](ingestion/pipeline.py)).

The agent orchestrator in `services/agent.py` defines how
retrieval, tool invocation and summarisation work together. It uses
OpenAI ChatCompletion and LangChain’s `initialize_agent` when the
dependencies are available. Tools for CAGR, ratio and KPI
comparison are defined in `services/tools.py` and exposed to the
agent. When LangChain or OpenAI are missing the agent gracefully
falls back to deterministic behaviour.

### Frontend

Located in `frontend/react-app/`, the React frontend provides a
simple yet extensible interface. Key components include:

* **QueryBox** – A controlled input with submit handling. Users enter
  questions like “What are the key risks in Company X’s latest 10‑K?”
  or “Compute the debt‑to‑equity ratio for Company Y over the last 5
  years.”
* **SummaryCard** – Displays the answer returned by the backend and
  enumerates the source chunks used. Metadata such as page and
  company is shown for traceability.
* **MetricsChart** – Uses Recharts to plot KPI trends over time.
  Future iterations could pull data directly from the agent’s
  computation tools.

### MLOps

The `mlops/` directory contains utilities and definitions for model
management:

* **mlflow_logger.py** – Wrapper functions for logging parameters,
  metrics and artifacts to an MLflow server. The tracking URI is
  configurable via `config/config.yaml`.
* **drift_monitoring.py** – Example script that computes a simple
  drift metric based on cosine similarity of recent query embeddings
  versus a baseline. It shows how to send metrics to Azure Monitor.
* **retraining_pipeline.yaml** – An Azure ML pipeline definition
  specifying preprocessing, index building and registration steps. A
  scheduled job could invoke this pipeline when drift exceeds a
  threshold.

## Metrics and Business Implications

Key metrics to track include:

| Metric | Description | Business implication |
|-------|-------------|---------------------|
| **Index size** | Number of embedded chunks in FAISS | Indicates coverage of ingested documents; larger index captures more information but increases retrieval latency. |
| **Retrieval latency** | Time to compute embeddings and search the index | Low latency ensures analysts receive answers quickly during time‑sensitive tasks. |
| **Answer relevance** | Proportion of queries for which the correct sources are among the top_k retrieved | High relevance builds trust in the system; poor relevance triggers retraining. |
| **Tool utilisation** | Frequency with which the agent calls calculation tools | Reveals how often users ask for numeric analyses; informs prioritisation of new tools. |
| **Drift metric** | Average cosine similarity between current and baseline query embeddings | A drop in similarity may indicate changing user interests or new jargon that the model must learn. |

A successful deployment will reduce the time analysts spend searching
through filings, improve the accuracy of ad‑hoc calculations and
surface emerging risks sooner. By tracking the metrics above and
closing the loop through retraining, the system can adapt to evolving
financial landscapes.

## FinOps & Caching

One of the major operating costs of a RAG system is the usage of
proprietary language models for embeddings and completions. To control
these costs without sacrificing user experience the refactored system
implements several FinOps optimisations:

- **Query‑level caching** – The backend checks a Redis cache before
  computing embeddings or making any LLM calls. If a user asks a
  question that has been answered before, the cached answer (and
  associated sources) are returned immediately. This dramatically
  reduces repeat API calls. The cache TTL is configurable via
  `query_cache_ttl` in the config and Redis connection details are
  specified by `redis_url`.
- **Embedding deduplication** – During ingestion each text chunk’s
  SHA‑256 hash is stored as part of the metadata. When new documents
  are processed, the index builder checks whether the hash already
  exists in the vector store and skips recomputing the embedding for
  duplicate chunks. The number of skipped versus new embeddings is
  logged.
- **Cost monitoring** – Every call to OpenAI’s embedding or chat API
  records the number of tokens consumed. The `costs` section of
  `config.yaml` defines a cost per 1 000 tokens for embeddings and
  completions. The `utils.cost_tracker` module accumulates token
  counts and computes an estimated spend. These metrics are exposed
  via the `/cost` endpoint, logged to MLflow and displayed in the
  frontend’s FinOps dashboard. Optional budgets can be set via
  `finops.max_embedding_cost_usd` and `finops.max_completion_cost_usd`.

Together these features reduce unnecessary API calls, provide
transparency into spend and allow operators to cap costs if needed.

## Ingestion Management & Scheduling

Ingestion is now executed independently of the serving API. You have
two options for running the pipeline:

1. **Manual invocation** – Run `python -m ingestion.pipeline --pdf
   <path>` or `--input-dir <dir>` to process new documents, update
   the FAISS index and (optionally) upload it to Azure Blob Storage.
2. **Azure ML Pipeline** – The file `mlops/retraining_pipeline.yaml`
   defines a multi‑step Azure ML job that preprocesses raw PDFs,
   computes embeddings and registers the updated index. You can submit
   this pipeline via the Azure ML CLI or SDK. To automate periodic
   ingestion, use the `mlops/schedule_pipeline.py` script which
   registers a **quarterly schedule** (every three months) for the
   published pipeline. This ensures the index stays up‑to‑date with
   new filings without manual intervention.

When the scheduled job runs, ingestion costs are controlled via the
same FinOps mechanisms described above. Embedding deduplication and
budget enforcement apply equally to the pipeline.

## Lessons Learned & Future Improvements

* **Data quality matters** – Filings often contain scanned pages,
  poorly formatted tables and footnotes. High‑quality OCR and table
  extraction libraries are critical. Future work could integrate
  machine learning models for table structure recognition.
* **Prompt engineering** – The agent’s performance is sensitive to
  how prompts are structured. Iterative testing and logging via
  MLflow can reveal what works best for financial language.
* **Caching embeddings** – Embedding generation is expensive. Caching
  computed embeddings for repeated queries and using streaming
  responses can further reduce latency.
* **Security & compliance** – Financial data is sensitive. Role‑based
  access control, audit logging and encryption at rest (both for
  embeddings and documents) should be implemented. Integration with
  Azure Key Vault for secret management is recommended.
* **Internationalisation** – Expanding beyond US and European filings
  requires support for multiple languages and accounting standards.

## Repository Structure
The refactored project is organised into top‑level packages to reflect
clear separation of concerns. A high‑level overview is shown below.

```text
Agentic_Finance_RAG/
├── app/                 # FastAPI backend (no ingestion logic)
│   ├── api/             # Pydantic models and API routers
│   ├── core/            # Agent, retriever, summariser, tools, vector store
│   └── main.py         # Application entrypoint
├── ingestion/           # Standalone ingestion and indexing pipeline
│   ├── pdf_ingest.py    # Extract text/tables from PDFs (with OCR)
│   ├── preprocess.py    # Chunk documents and tag with metadata
│   ├── sec_ingest.py    # Download SEC filings via EDGAR API
│   ├── embedding.py     # Compute embeddings for chunks
│   ├── index_builder.py # Write embeddings to the vector store
│   └── pipeline.py      # CLI to orchestrate end‑to‑end ingestion
├── utils/               # Shared utilities
│   ├── config_loader.py # Load YAML/secrets/env into a single dict
│   ├── azure_blob.py    # Upload/download FAISS indexes
│   └── openai_manager.py# OpenAI API wrappers with graceful fallback
├── config/              # Default configuration and secrets template
│   ├── config.yaml      # Non‑secret defaults (vector store, retrieval, FinOps)
│   └── secrets_template.json # Template for API keys and connection strings
├── frontend/            # React application for user interaction
│   └── react-app/
├── mlops/               # MLflow logging and Azure ML pipeline definition
├── tests/               # Pytest unit tests for ingestion and serving
├── docker/              # Dockerfiles and compose file
├── README.md            # You are here (project overview)
└── SETUP.md             # Setup and deployment instructions
```

## Running the Project

This repository is designed to run with minimal friction once
dependencies and secrets are configured. See **SETUP.md** for detailed
instructions. At a high level:

1. Install Docker and Docker Compose.
2. Copy `config/secrets_template.json` to `config/secrets.json` and
   fill in your OpenAI and Azure credentials.
3. Run `docker-compose up --build` from the `docker/` directory. This
   starts the backend on port 8000, the frontend on port 3000 and an
   MLflow server on port 5000.
4. Navigate to `http://localhost:3000` to access the UI. Submit
   questions and upload documents. Monitor logs via the Docker
   dashboard or `docker-compose logs`.

## Manual Configuration Required

The project deliberately leaves secrets blank to avoid committing
credentials. Before running you **must** supply:

* **OpenAI API Key** – Required for embeddings and GPT models. Set
  `OPENAI_API_KEY` in your environment or in `config/secrets.json`.
* **Azure Blob Storage Connection String** – Allows uploading and
  downloading the FAISS index. Set `AZURE_BLOB_CONNECTION_STRING`.
* **Azure credentials** – If using Azure ML pipelines or Monitor,
  populate `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` and
  `AZURE_TENANT_ID`.
* **Blob container name** – Defaults to `finance-rag-index` but can be
  changed in `config/config.yaml` and the Docker compose file.

With these values in place, the system can download filings, index
documents, answer questions and retrain itself over time.