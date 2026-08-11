import os
import traceback
import uuid
from typing import Any

from dotenv import load_dotenv

from agents.video_agent.agent import run_video_agent
from agents.guideline_agent.agent import run_guideline_agent
from agents.audit_agent.agent import run_audit_answering_agent


load_dotenv()


def _require_env(name: str) -> str:
    """
    Reads a required environment variable.

    Raises a clear error when the value is missing.
    """
    value = os.getenv(name)

    if not value or not value.strip():
        raise ValueError(
            f"{name} is missing from the .env file."
        )

    return value.strip()


def _validate_gcs_uri(name: str, uri: str) -> None:
    """
    Validates that an input value is a Google Cloud Storage URI.
    """
    if not uri.startswith("gs://"):
        raise ValueError(
            f"{name} must be a valid gs:// URI. "
            f"Received: {uri}"
        )


def _create_audit_job_id() -> str:
    """
    Uses AUDIT_JOB_ID from .env when provided.

    Otherwise, creates one new job ID for the entire pipeline.
    """
    configured_job_id = os.getenv(
        "AUDIT_JOB_ID",
        "",
    ).strip()

    if configured_job_id:
        return configured_job_id

    return f"JOB_{uuid.uuid4().hex.upper()}"


def _extract_evidence_index_uri(
    video_result: Any,
) -> str:
    """
    Extracts the Evidence Index GCS URI returned by Agent 1A.

    Supports either:

    1. A plain GCS URI string:
       gs://bucket/output/evidence/evidence_index.json

    2. A dictionary:
       {
           "evidence_index": {...},
           "gcs_uri": "gs://bucket/output/evidence/evidence_index.json"
       }
    """

    if isinstance(video_result, str):
        evidence_index_uri = video_result.strip()

    elif isinstance(video_result, dict):
        evidence_index_uri = video_result.get(
            "gcs_uri"
        )

    else:
        raise ValueError(
            "Agent 1A returned an unsupported result type. "
            f"Received: {type(video_result).__name__}"
        )

    if (
        not isinstance(evidence_index_uri, str)
        or not evidence_index_uri.strip()
    ):
        raise ValueError(
            "Agent 1A did not return a valid "
            "Evidence Index GCS URI."
        )

    evidence_index_uri = evidence_index_uri.strip()

    _validate_gcs_uri(
        "Agent 1A Evidence Index URI",
        evidence_index_uri,
    )

    return evidence_index_uri


def main() -> None:
    print("=" * 60)
    print("Facility Audit Agent Pipeline started")
    print("=" * 60)

    video_uri = _require_env("VIDEO_URI")
    guide_uri = _require_env("GUIDE_URI")
    questions_uri = _require_env("QUESTIONS_URI")

    _validate_gcs_uri("VIDEO_URI", video_uri)
    _validate_gcs_uri("GUIDE_URI", guide_uri)
    _validate_gcs_uri("QUESTIONS_URI", questions_uri)

    audit_job_id = _create_audit_job_id()

    print(f"Audit job ID: {audit_job_id}")
    print()
    print(f"Video URI: {video_uri}")
    print(f"Guide URI: {guide_uri}")
    print(f"Questions URI: {questions_uri}")
    print()

    try:
        # ==================================================
        # Agent 1A: Video Dissector
        # ==================================================

        print("=" * 60)
        print("Starting Agent 1A: Video Dissector")
        print("=" * 60)

        video_result = run_video_agent(
            video_uri=video_uri,
            audit_job_id=audit_job_id,
        )

        evidence_index_uri = (
            _extract_evidence_index_uri(
                video_result
            )
        )

        print()
        print("Agent 1A completed successfully.")
        print(
            "Evidence Index uploaded to: "
            f"{evidence_index_uri}"
        )
        print()

        # ==================================================
        # Agent 1B: Guideline Decomposition
        # ==================================================

        print("=" * 60)
        print(
            "Starting Agent 1B: "
            "Guideline Decomposition"
        )
        print("=" * 60)

        guideline_criteria_uri = (
            run_guideline_agent(
                guide_uri=guide_uri,
                questions_uri=questions_uri,
                audit_job_id=audit_job_id,
            )
        )

        if (
            not isinstance(
                guideline_criteria_uri,
                str,
            )
            or not guideline_criteria_uri.strip()
        ):
            raise ValueError(
                "Agent 1B did not return a valid "
                "Guideline Criteria URI."
            )

        guideline_criteria_uri = (
            guideline_criteria_uri.strip()
        )

        _validate_gcs_uri(
            "Agent 1B Guideline Criteria URI",
            guideline_criteria_uri,
        )

        print()
        print("Agent 1B completed successfully.")
        print(
            "Enriched Guideline Criteria "
            "uploaded to: "
            f"{guideline_criteria_uri}"
        )
        print()

        # ==================================================
        # Agent 2: Audit Question Answering
        # ==================================================

        print("=" * 60)
        print(
            "Starting Agent 2: "
            "Audit Question Answering"
        )
        print("=" * 60)

        print(
            "Questions URI: "
            f"{questions_uri}"
        )

        print(
            "Agent 1A Evidence Index URI: "
            f"{evidence_index_uri}"
        )

        print(
            "Agent 1B Guideline Criteria URI: "
            f"{guideline_criteria_uri}"
        )

        print()

        final_output_uri = (
            run_audit_answering_agent(
                questions_uri=questions_uri,
                guideline_criteria_uri=(
                    guideline_criteria_uri
                ),
                evidence_index_uri=(
                    evidence_index_uri
                ),
                audit_job_id=audit_job_id,
                top_k=3,
            )
        )

        if (
            not isinstance(final_output_uri, str)
            or not final_output_uri.strip()
        ):
            raise ValueError(
                "Agent 2 did not return a valid "
                "final output URI."
            )

        final_output_uri = final_output_uri.strip()

        _validate_gcs_uri(
            "Agent 2 Final Output URI",
            final_output_uri,
        )

        print()
        print("Agent 2 completed successfully.")
        print(
            "Answered Questions uploaded to: "
            f"{final_output_uri}"
        )
        print()

        # ==================================================
        # Pipeline completion
        # ==================================================

        print("=" * 60)
        print(
            "Facility Audit Pipeline "
            "completed successfully"
        )
        print("=" * 60)

        print(f"Audit job ID: {audit_job_id}")

        print(
            "Agent 1A output: "
            f"{evidence_index_uri}"
        )

        print(
            "Agent 1B output: "
            f"{guideline_criteria_uri}"
        )

        print(
            "Agent 2 output: "
            f"{final_output_uri}"
        )

    except Exception as error:
        print()
        print("=" * 60)
        print("Facility Audit Pipeline failed")
        print("=" * 60)

        print(f"Audit job ID: {audit_job_id}")
        print(f"Error: {error}")

        traceback.print_exc()

        raise


if __name__ == "__main__":
    main()