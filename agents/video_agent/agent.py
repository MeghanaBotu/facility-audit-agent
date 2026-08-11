import json
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.cloud import storage
from google.genai import types

from utils.file_loader import load_instructions_file


load_dotenv()

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
LOCATION = os.getenv(
    "GOOGLE_CLOUD_LOCATION",
    "us-central1",
)
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "gemini-2.5-flash",
)

BUCKET_NAME = os.getenv(
    "GCS_BUCKET",
    "audit-agent-501715-storage",
)

OUTPUT_FOLDER = os.getenv(
    "GCS_OUTPUT_FOLDER",
    "output/evidence",
)


def _validate_configuration() -> None:
    """Validate required Google Cloud configuration."""

    if not PROJECT_ID:
        raise ValueError(
            "GOOGLE_CLOUD_PROJECT is missing from the .env file."
        )

    if not LOCATION:
        raise ValueError(
            "GOOGLE_CLOUD_LOCATION is missing from the .env file."
        )

    if not MODEL_NAME:
        raise ValueError(
            "MODEL_NAME is missing from the .env file."
        )

    if not BUCKET_NAME:
        raise ValueError(
            "GCS_BUCKET is missing from the .env file."
        )


def _clean_json_response(response_text: str) -> str:
    """Remove Markdown code fences from Gemini output."""

    cleaned_text = response_text.strip()

    if cleaned_text.startswith("```json"):
        cleaned_text = cleaned_text[len("```json"):].strip()
    elif cleaned_text.startswith("```"):
        cleaned_text = cleaned_text[len("```"):].strip()

    if cleaned_text.endswith("```"):
        cleaned_text = cleaned_text[:-3].strip()

    return cleaned_text


def _parse_json_response(
    response_text: str,
) -> dict[str, Any]:
    """Parse and validate the Evidence Index returned by Gemini."""

    cleaned_text = _clean_json_response(response_text)

    try:
        evidence_index = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Gemini returned invalid JSON.\n"
            f"Raw response:\n{cleaned_text}"
        ) from exc

    if not isinstance(evidence_index, dict):
        raise ValueError(
            "Gemini response must be one JSON object."
        )

    required_fields = {
        "audit_job_id",
        "video_id",
        "video_uri",
        "segments",
    }

    missing_fields = required_fields.difference(
        evidence_index.keys()
    )

    if missing_fields:
        raise ValueError(
            "Evidence Index is missing required fields: "
            f"{sorted(missing_fields)}"
        )

    segments = evidence_index.get("segments")

    if not isinstance(segments, list):
        raise ValueError(
            "'segments' must be a JSON array."
        )

    if not segments:
        raise ValueError(
            "Gemini returned an Evidence Index with no segments."
        )

    required_segment_fields = {
        "segment_id",
        "start_time",
        "end_time",
        "facility_area",
        "visual_observations",
        "audio_commentary",
        "audio_visual_alignment",
        "audit_relevant_tags",
        "key_frames",
        "uncertainties",
    }

    for segment_index, segment in enumerate(
        segments,
        start=1,
    ):
        if not isinstance(segment, dict):
            raise ValueError(
                f"Segment {segment_index} must be a JSON object."
            )

        missing_segment_fields = (
            required_segment_fields.difference(
                segment.keys()
            )
        )

        if missing_segment_fields:
            raise ValueError(
                f"Segment {segment_index} is missing fields: "
                f"{sorted(missing_segment_fields)}"
            )

        visual_observations = segment.get(
            "visual_observations"
        )
        audit_relevant_tags = segment.get(
            "audit_relevant_tags"
        )
        uncertainties = segment.get(
            "uncertainties"
        )
        key_frames = segment.get(
            "key_frames"
        )

        if not isinstance(visual_observations, list):
            raise ValueError(
                f"Segment {segment_index} "
                "visual_observations must be an array."
            )

        if not isinstance(audit_relevant_tags, list):
            raise ValueError(
                f"Segment {segment_index} "
                "audit_relevant_tags must be an array."
            )

        if not isinstance(uncertainties, list):
            raise ValueError(
                f"Segment {segment_index} "
                "uncertainties must be an array."
            )

        if not isinstance(key_frames, list):
            raise ValueError(
                f"Segment {segment_index} "
                "key_frames must be an array."
            )

        required_key_frame_fields = {
            "timestamp",
            "description",
            "reason_selected",
        }

        for frame_index, key_frame in enumerate(
            key_frames,
            start=1,
        ):
            if not isinstance(key_frame, dict):
                raise ValueError(
                    f"Key frame {frame_index} in segment "
                    f"{segment_index} must be a JSON object."
                )

            missing_key_frame_fields = (
                required_key_frame_fields.difference(
                    key_frame.keys()
                )
            )

            if missing_key_frame_fields:
                raise ValueError(
                    f"Key frame {frame_index} in segment "
                    f"{segment_index} is missing fields: "
                    f"{sorted(missing_key_frame_fields)}"
                )

    return evidence_index


def _upload_evidence_index_to_gcs(
    evidence_index: dict[str, Any],
    output_filename: str,
) -> str:
    """Upload the Evidence Index JSON to Google Cloud Storage."""

    if not output_filename.endswith(".json"):
        output_filename = f"{output_filename}.json"

    blob_path = (
        f"{OUTPUT_FOLDER.strip('/')}/"
        f"{output_filename}"
    )

    storage_client = storage.Client(
        project=PROJECT_ID,
    )

    bucket = storage_client.bucket(
        BUCKET_NAME,
    )

    blob = bucket.blob(
        blob_path,
    )

    blob.upload_from_string(
        data=json.dumps(
            evidence_index,
            indent=2,
            ensure_ascii=False,
        ),
        content_type="application/json",
    )

    return f"gs://{BUCKET_NAME}/{blob_path}"


def run_video_agent(
    video_uri: str,
    audit_job_id: str = "JOB_001",
    output_filename: str = "evidence_index.json",
) -> dict[str, Any]:
    """
    Analyze one GCS facility walkthrough video using Gemini.

    Gemini processes the complete video once and creates a structured
    Evidence Index. This version does not extract JPG files or write
    evidence to a vector database.
    """

    _validate_configuration()

    if not video_uri:
        raise ValueError(
            "video_uri is required."
        )

    if not video_uri.startswith("gs://"):
        raise ValueError(
            "video_uri must be a valid gs:// URI."
        )

    video_id = video_uri.rsplit(
        "/",
        maxsplit=1,
    )[-1]

    instructions = load_instructions_file(
        "agents/video_agent/instructions.txt"
    )

    prompt = f"""
{instructions}

Use these exact metadata values in the final JSON:

audit_job_id: {audit_job_id}
video_id: {video_id}
video_uri: {video_uri}

Important requirements:

- Return one valid JSON object.
- Do not wrap the response in Markdown code fences.
- Do not make final compliance decisions.
- Create segment-level evidence only.
- Include key-frame timestamps and descriptions.
- The frame_uri field may be an empty string because JPG extraction
  is not implemented in this phase.
"""

    print("Starting Agent 1A video analysis.")
    print(f"Project: {PROJECT_ID}")
    print(f"Location: {LOCATION}")
    print(f"Model: {MODEL_NAME}")
    print(f"Video URI: {video_uri}")
    print(f"Audit job ID: {audit_job_id}")

    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_uri(
                file_uri=video_uri,
                mime_type="video/mp4",
            ),
            types.Part.from_text(
                text=prompt,
            ),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    if not response.text:
        raise ValueError(
            "Gemini returned an empty response."
        )

    evidence_index = _parse_json_response(
        response.text
    )

    # Enforce application-controlled metadata.
    evidence_index["audit_job_id"] = audit_job_id
    evidence_index["video_id"] = video_id
    evidence_index["video_uri"] = video_uri

    gcs_uri = _upload_evidence_index_to_gcs(
        evidence_index=evidence_index,
        output_filename=output_filename,
    )

    print("Agent 1A completed successfully.")
    print(f"Evidence Index uploaded to: {gcs_uri}")

    return {
        "evidence_index": evidence_index,
        "gcs_uri": gcs_uri,
    }