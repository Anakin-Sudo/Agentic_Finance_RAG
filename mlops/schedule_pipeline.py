"""Schedule the Azure ML ingestion pipeline.

This script creates or updates a recurring schedule for the RAG
ingestion pipeline. The schedule triggers the retraining pipeline
defined in ``retraining_pipeline.yaml`` every three months. It
demonstrates how to use the Azure ML SDK (v1) to orchestrate
pipelines on a schedule. You should run this script once after
deploying the pipeline to register the schedule.

Usage::

    python mlops/schedule_pipeline.py --workspace-config /path/to/aml_config.json

Before running, ensure you have authenticated with Azure and your
workspace configuration file is available. See the README for
instructions.
"""

from __future__ import annotations

import argparse
import logging

try:
    # Azure ML v1 SDK imports. We fall back gracefully if not installed.
    from azureml.core import Workspace, Experiment
    from azureml.pipeline.core import ScheduleRecurrence, Schedule
    from azureml.pipeline.core import PublishedPipeline
except ImportError as exc:  # pragma: no cover
    Workspace = None  # type: ignore
    Experiment = None  # type: ignore
    ScheduleRecurrence = None  # type: ignore
    Schedule = None  # type: ignore
    PublishedPipeline = None  # type: ignore

logger = logging.getLogger(__name__)


def schedule_pipeline(workspace_config: str, pipeline_name: str = "finance_rag_retrain_pipeline") -> None:
    """Create or update a quarterly schedule for the ingestion pipeline.

    Parameters
    ----------
    workspace_config : str
        Path to the Azure ML workspace configuration JSON file.
    pipeline_name : str
        Name of the published pipeline to schedule.
    """
    if Workspace is None:
        raise RuntimeError(
            "Azure ML SDK is not installed. Install azureml-core to use scheduling features."
        )
    ws = Workspace.from_config(path=workspace_config)
    # Look up the latest published pipeline by name
    pipelines = PublishedPipeline.list(ws)
    pipeline = None
    for p in pipelines:
        if p.name == pipeline_name:
            pipeline = p
            break
    if pipeline is None:
        raise RuntimeError(f"No published pipeline named {pipeline_name} found in workspace")
    # Create a monthly recurrence every 3 months
    recurrence = ScheduleRecurrence(frequency="Month", interval=3)
    # Create or update the schedule
    schedule = Schedule.create(
        workspace=ws,
        name="finance-rag-quarterly-ingestion",
        pipeline_id=pipeline.id,
        experiment_name=pipeline.experiment_name,
        recurrence=recurrence,
        wait_for_provisioning=True,
    )
    logger.info("Created schedule %s to run every three months", schedule.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Register a quarterly ingestion pipeline schedule.")
    parser.add_argument(
        "--workspace-config",
        dest="workspace_config",
        required=True,
        help="Path to Azure ML workspace configuration JSON file.",
    )
    parser.add_argument(
        "--pipeline-name",
        dest="pipeline_name",
        default="finance_rag_retrain_pipeline",
        help="Name of the published pipeline to schedule.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    schedule_pipeline(args.workspace_config, args.pipeline_name)


if __name__ == "__main__":
    main()