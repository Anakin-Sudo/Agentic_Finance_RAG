# Setup Guide

This guide walks you through configuring, installing and running the
Agentic Finance RAG project. Whether you are deploying on your local
machine or in an Azure environment, follow the steps below to get the
system up and running.

## 1. Prerequisites

* **Docker** and **Docker Compose** installed on your host. The
  deployment uses containers for reproducibility. You can install
  Docker Desktop from [https://www.docker.com/products/docker-desktop/](https://www.docker.com/products/docker-desktop/).
* A **Python 3.10** environment if you intend to run scripts outside
  of Docker (e.g. ingestion scripts locally). The repository uses
  `pip` to manage dependencies.
* **Node.js** (>= 18) and `npm` if you wish to work on the frontend
  outside of Docker. This is optional for normal usage.
* Accounts and API keys for **OpenAI** (for embeddings and GPT) and
  **Azure** (Blob Storage, Monitor and ML pipelines). These keys are
  not included in the repository.
* **Redis** – A cache is required for query‑level result caching.
  When using the provided Docker Compose file a Redis server is
  started automatically. For production you may provision an Azure
  Cache for Redis instance and set its connection string in the
  `REDIS_URL` environment variable.

## 2. Clone the Repository

Clone this repository to your local machine and change into the root
directory:

```bash
git clone <repo_url>
cd Agentic_Finance_RAG
```

## 3. Configure Secrets

The project reads sensitive information (API keys, connection strings)
from environment variables and a secrets file. A template is provided
under `config/secrets_template.json`. Copy it to `config/secrets.json`
and fill in your details:

```bash
cp config/secrets_template.json config/secrets.json
```

Edit `config/secrets.json` and supply the following:

| Key | Description |
|----|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key for embeddings and GPT. |
| `AZURE_BLOB_CONNECTION_STRING` | Connection string to your Azure Storage account. |
| `AZURE_BLOB_CONTAINER` | Name of the container to store the FAISS index (default: `finance-rag-index`). |
| `AZURE_CLIENT_ID` / `AZURE_CLIENT_SECRET` / `AZURE_TENANT_ID` | Credentials for Azure AD if using Azure ML/Monitor. |

You may also override any value in `config/config.yaml` by setting an
environment variable of the same name. For example, to change the
embedding dimension:

```bash
export EMBEDDING_DIM=1024
export REDIS_URL=redis://<your_redis_host>:6379/0
```

## 4. Build and Run with Docker Compose

All services can be launched together using Docker Compose. This will
build the backend and frontend images, start an MLflow tracking
server and create persistent volumes for the FAISS index and MLflow
artifacts.

```bash
cd docker
docker-compose up --build
```

The first build may take several minutes. Once complete:

* The backend API is available at `http://localhost:8000`.
* The frontend app is available at `http://localhost:3000`.
* The MLflow UI is available at `http://localhost:5000`.
* A Redis cache is available on port `6379` and is used by the backend
  for query‑level caching. If you deploy your own Redis instance set
  the `REDIS_URL` environment variable accordingly.

To stop the services run `docker-compose down`. The `index_data`
and `mlflow_data` volumes persist across runs.

## 5. Manual Ingestion and Indexing

Ingestion is decoupled from the FastAPI service. To add new
documents you must run the ingestion pipeline as a separate job
before starting the backend. The pipeline can ingest individual PDF
files, entire directories or be orchestrated by an Azure ML pipeline.

Activate your Python environment and install the dependencies listed
in `docker/Dockerfile.backend` if necessary. Then run:

```bash
# Ingest a single PDF and update the index (stored at the
# configured path, default /data/faiss.index). Metadata such as
# company and year can be passed as optional arguments.
python -m ingestion.pipeline --pdf /path/to/report.pdf --company ACME --year 2024 --upload

# Ingest all PDFs in a directory
python -m ingestion.pipeline --input-dir /path/to/reports --upload

# The --upload flag will push the updated index files to Azure Blob
# Storage using the credentials provided in config/secrets.json.
```

You can schedule ingestion runs via cron, Airflow or Azure ML. The
`mlops/retraining_pipeline.yaml` file provides an example of an
Azure ML pipeline that downloads raw data, preprocesses it and
updates the vector index.

## 6. Testing

Unit tests reside under the top‑level `tests/` directory. To run
them outside of Docker install pytest and execute:

```bash
pip install pytest
pytest tests
```

The tests avoid external API calls by using zero‑vector embeddings and
mocking network interactions. You can configure the FAISS index
path via the `FAISS_INDEX_PATH` environment variable when running
tests to avoid clobbering your production index.

## 7. Azure ML Retraining Pipeline

The file `mlops/retraining_pipeline.yaml` defines a three‑step Azure
ML pipeline for preprocessing new data, rebuilding the FAISS index and
registering it. To submit it via the Azure ML CLI:

```bash
az ml job create --file mlops/retraining_pipeline.yaml --resource-group <rg> --workspace-name <ws>
```

Ensure that the pipeline has access to your data in Azure Blob
Storage and that the compute target specified in the YAML exists.

## 8. Scheduling and FinOps

To automate regular ingestion runs and control costs you can
register a schedule for the Azure ML pipeline and monitor API usage:

1. **Register a quarterly schedule** – Use the provided
   `mlops/schedule_pipeline.py` script to create a schedule that runs
   the ingestion pipeline every three months. This script relies on
   the Azure ML SDK v1. First publish the pipeline (via the CLI or
   SDK) and then run:

   ```bash
   python mlops/schedule_pipeline.py --workspace-config /path/to/aml_config.json \
       --pipeline-name finance_rag_retrain_pipeline
   ```

   Replace the workspace configuration path with your own. The
   script will look up the published pipeline by name and create a
   schedule called `finance-rag-quarterly-ingestion`. Check the
   Azure portal to confirm the schedule has been created.

2. **Monitor costs** – The backend exposes a `/cost` endpoint which
   returns the total number of embedding and completion tokens
   consumed and estimated costs. The React app displays these
   metrics on the FinOps dashboard. Costs are also logged to MLflow
   (see the `mlops` directory) so you can analyse spending over time.

3. **Set budgets** – In `config/config.yaml` you can set
   `finops.max_embedding_cost_usd` and
   `finops.max_completion_cost_usd`. When a request would exceed
   these budgets the system returns a zero vector (for embeddings) or
   a truncated summary (for completions) instead of calling the
   OpenAI API. This prevents runaway costs if the cache is cold or
   queries spike.

Adjust these parameters according to your risk appetite and
operational budget.

## 9. Additional Notes

* **Resource limits** – Vector indexes can become large. Monitor
  memory usage and consider sharding the index or using a Hierarchical
  Navigable Small World (HNSW) index in FAISS for larger scales.
* **GPU acceleration** – If you enable GPU support in your Docker
  environment you may install `faiss-gpu` instead of `faiss-cpu` in
  the backend Dockerfile. This accelerates vector search but requires
  CUDA drivers.
* **Frontend customisation** – The React app uses minimal styling.
  Feel free to incorporate your organisation’s design system or use
  component libraries such as Material‑UI or Ant Design.

With the above configuration complete you should have a fully
functional RAG system capable of ingesting financial documents and
answering complex analytical questions.