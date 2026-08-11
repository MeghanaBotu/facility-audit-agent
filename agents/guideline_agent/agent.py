import json
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.cloud import storage
from google.genai import types
import random
import time

from google.genai import errors

from utils.file_loader import load_instructions_file


load_dotenv()


# ==========================================================
# Environment configuration
# ==========================================================

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")

LOCATION = os.getenv(
    "GOOGLE_CLOUD_LOCATION",
    "us-central1",
)

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "gemini-2.5-flash",
)

GCS_BUCKET = os.getenv("GCS_BUCKET")

GUIDELINE_OUTPUT_FOLDER = os.getenv(
    "GUIDELINE_OUTPUT_FOLDER",
    "output/guideline_criteria",
)


# ==========================================================
# GCS helper functions
# ==========================================================

def _parse_gcs_uri(gcs_uri: str) -> tuple[str, str]:
    """
    Splits a GCS URI into bucket name and object name.

    Example:
        gs://my-bucket/input/questions/questions.json

    Returns:
        ("my-bucket", "input/questions/questions.json")
    """

    if not gcs_uri:
        raise ValueError("GCS URI is required.")

    if not gcs_uri.startswith("gs://"):
        raise ValueError(
            f"Invalid GCS URI: {gcs_uri}"
        )

    path = gcs_uri[5:]

    bucket_name, separator, blob_name = path.partition("/")

    if (
        not separator
        or not bucket_name.strip()
        or not blob_name.strip()
    ):
        raise ValueError(
            "GCS URI must follow the format "
            f"gs://bucket/object. Received: {gcs_uri}"
        )

    return bucket_name, blob_name


def _download_json_from_gcs(
    gcs_uri: str,
) -> dict[str, Any]:
    """
    Downloads and parses a JSON object from Google Cloud Storage.
    """

    bucket_name, blob_name = _parse_gcs_uri(gcs_uri)

    storage_client = storage.Client(
        project=PROJECT_ID,
    )

    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_name)

    if not blob.exists():
        raise FileNotFoundError(
            f"JSON file was not found in GCS: {gcs_uri}"
        )

    json_text = blob.download_as_text(
        encoding="utf-8",
    )

    try:
        json_data = json.loads(json_text)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"File does not contain valid JSON: {gcs_uri}"
        ) from error

    if not isinstance(json_data, dict):
        raise ValueError(
            f"Expected a JSON object in: {gcs_uri}"
        )

    return json_data


# ==========================================================
# Question validation
# ==========================================================

def _extract_questions(
    questions_json: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Extracts and validates the audit questions.

    Supported input formats:

    {
        "questions": [...]
    }

    or:

    {
        "audit_questions": [...]
    }
    """

    questions = questions_json.get("questions")

    if questions is None:
        questions = questions_json.get(
            "audit_questions"
        )

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Questions JSON does not contain a non-empty "
            "'questions' or 'audit_questions' array."
        )

    seen_question_ids: set[str] = set()
    validated_questions: list[dict[str, Any]] = []

    for index, question in enumerate(
        questions,
        start=1,
    ):
        if not isinstance(question, dict):
            raise ValueError(
                f"Question at position {index} "
                "must be a JSON object."
            )

        question_id = question.get("question_id")
        question_text = question.get("question")

        if (
            not isinstance(question_id, str)
            or not question_id.strip()
        ):
            raise ValueError(
                f"Question at position {index} "
                "does not contain a valid question_id."
            )

        if (
            not isinstance(question_text, str)
            or not question_text.strip()
        ):
            raise ValueError(
                f"Question {question_id} does not "
                "contain valid question text."
            )

        normalized_question_id = question_id.strip()
        normalized_question_text = question_text.strip()

        if normalized_question_id in seen_question_ids:
            raise ValueError(
                "Duplicate question_id found: "
                f"{normalized_question_id}"
            )

        seen_question_ids.add(
            normalized_question_id
        )

        validated_questions.append(
            {
                "question_id": normalized_question_id,
                "question": normalized_question_text,
            }
        )

    return validated_questions


# ==========================================================
# Gemini response validation
# ==========================================================

def _validate_guideline_output(
    generated_json: dict[str, Any],
    input_questions: list[dict[str, Any]],
) -> None:
    """
    Validates the structured response generated by Gemini.
    """

    enriched_questions = generated_json.get(
        "enriched_questions"
    )

    if (
        not isinstance(enriched_questions, list)
        or not enriched_questions
    ):
        raise ValueError(
            "Gemini response does not contain a valid "
            "'enriched_questions' array."
        )

    if len(enriched_questions) != len(input_questions):
        raise ValueError(
            "Gemini did not return exactly one enriched "
            "entry for every input question."
        )

    valid_evidence_types = {
        "visual",
        "textual",
        "procedural",
        "mixed",
    }

    for index, (
        input_question,
        output_question,
    ) in enumerate(
        zip(
            input_questions,
            enriched_questions,
        ),
        start=1,
    ):
        if not isinstance(output_question, dict):
            raise ValueError(
                f"Enriched question at position {index} "
                "must be a JSON object."
            )

        expected_question_id = input_question.get(
            "question_id"
        )

        expected_question_text = input_question.get(
            "question"
        )

        actual_question_id = output_question.get(
            "question_id"
        )

        actual_question_text = output_question.get(
            "question"
        )

        if actual_question_id != expected_question_id:
            raise ValueError(
                "Question ID mismatch at position "
                f"{index}. Expected {expected_question_id}, "
                f"received {actual_question_id}."
            )

        if actual_question_text != expected_question_text:
            raise ValueError(
                "Question text was modified for "
                f"{expected_question_id}."
            )

        direct_guideline_match = output_question.get(
            "direct_guideline_match"
        )

        if not isinstance(
            direct_guideline_match,
            bool,
        ):
            raise ValueError(
                f"Question {expected_question_id} must contain "
                "a boolean direct_guideline_match value."
            )

        guideline_references = output_question.get(
            "guideline_references"
        )

        if not isinstance(
            guideline_references,
            list,
        ):
            raise ValueError(
                f"Question {expected_question_id} must contain "
                "a guideline_references array."
            )

        if (
            not direct_guideline_match
            and guideline_references
        ):
            raise ValueError(
                f"Question {expected_question_id} has "
                "direct_guideline_match=false but contains "
                "guideline references."
            )

        evidence_criteria = output_question.get(
            "guideline_evidence_criteria"
        )

        if (
            not isinstance(evidence_criteria, list)
            or not evidence_criteria
        ):
            raise ValueError(
                f"Question {expected_question_id} does not "
                "contain valid guideline evidence criteria."
            )

        for criterion in evidence_criteria:
            if (
                not isinstance(criterion, str)
                or not criterion.strip()
            ):
                raise ValueError(
                    f"Question {expected_question_id} "
                    "contains an invalid evidence criterion."
                )

        expected_evidence_description = (
            output_question.get(
                "expected_evidence_description"
            )
        )

        if (
            not isinstance(
                expected_evidence_description,
                str,
            )
            or not expected_evidence_description.strip()
        ):
            raise ValueError(
                f"Question {expected_question_id} does not "
                "contain a valid "
                "expected_evidence_description."
            )

        evidence_types = output_question.get(
            "evidence_types"
        )

        if (
            not isinstance(evidence_types, list)
            or not evidence_types
        ):
            raise ValueError(
                f"Question {expected_question_id} does not "
                "contain a valid evidence_types array."
            )

        invalid_evidence_types = [
            evidence_type
            for evidence_type in evidence_types
            if evidence_type not in valid_evidence_types
        ]

        if invalid_evidence_types:
            raise ValueError(
                f"Question {expected_question_id} contains "
                "invalid evidence types: "
                f"{invalid_evidence_types}"
            )

        mapping_notes = output_question.get(
            "mapping_notes"
        )

        if (
            not isinstance(mapping_notes, str)
            or not mapping_notes.strip()
        ):
            raise ValueError(
                f"Question {expected_question_id} does not "
                "contain valid mapping_notes."
            )


# ==========================================================
# Main Agent 1B function
# ==========================================================

def run_guideline_agent(
    guide_uri: str,
    questions_uri: str,
    audit_job_id: str,
) -> str:
    """
    Agent 1B: Guideline Decomposition Agent.

    Reads:
        - Audit guideline PDF from GCS
        - Audit questions JSON from GCS

    Produces:
        - Enriched audit questions
        - Question-specific guideline evidence criteria
        - Guideline references
        - Expected evidence descriptions
        - Evidence types
        - Mapping notes

    Uploads the result to:
        GUIDELINE_OUTPUT_FOLDER

    Returns:
        The GCS URI of the uploaded JSON output.
    """

    # ------------------------------------------------------
    # Validate environment configuration
    # ------------------------------------------------------

    if not PROJECT_ID:
        raise ValueError(
            "GOOGLE_CLOUD_PROJECT is missing "
            "from the .env file."
        )

    if not GCS_BUCKET:
        raise ValueError(
            "GCS_BUCKET is missing from the .env file."
        )

    if not MODEL_NAME:
        raise ValueError(
            "MODEL_NAME is missing from the .env file."
        )

    if not GUIDELINE_OUTPUT_FOLDER:
        raise ValueError(
            "GUIDELINE_OUTPUT_FOLDER is missing "
            "from the .env file."
        )

    # ------------------------------------------------------
    # Validate function inputs
    # ------------------------------------------------------

    if not guide_uri:
        raise ValueError("guide_uri is required.")

    if not guide_uri.startswith("gs://"):
        raise ValueError(
            "guide_uri must be a valid gs:// URI."
        )

    if not questions_uri:
        raise ValueError("questions_uri is required.")

    if not questions_uri.startswith("gs://"):
        raise ValueError(
            "questions_uri must be a valid gs:// URI."
        )

    if not audit_job_id:
        raise ValueError("audit_job_id is required.")

    # ------------------------------------------------------
    # Load and validate audit questions
    # ------------------------------------------------------

    questions_json = _download_json_from_gcs(
        questions_uri
    )

    questions = _extract_questions(
        questions_json
    )

    print(
        f"Loaded {len(questions)} audit questions."
    )

    # Send only required fields to Gemini.
    questions_for_prompt = {
        "questions": [
            {
                "question_id": question["question_id"],
                "question": question["question"],
            }
            for question in questions
        ]
    }

    # ------------------------------------------------------
    # Load Agent 1B instructions
    # ------------------------------------------------------

    instructions = load_instructions_file(
        "agents/guideline_agent/instructions.txt"
    )

    prompt = f"""
{instructions}

Use the following metadata in the output.

Audit Job ID:
{audit_job_id}

Guideline URI:
{guide_uri}

Questions URI:
{questions_uri}

Audit Questions JSON:
{json.dumps(
    questions_for_prompt,
    indent=2,
    ensure_ascii=False,
)}
"""

    # ------------------------------------------------------
    # Configure Gemini on Vertex AI
    # ------------------------------------------------------

    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
    )

    # ------------------------------------------------------
    # Send guideline PDF and questions to Gemini
    # ------------------------------------------------------

    print("Sending guideline PDF and questions to Gemini.")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_uri(
                file_uri=guide_uri,
                mime_type="application/pdf",
            ),
            types.Part.from_text(
                text=prompt,
            ),
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )

    if not response.text:
        raise ValueError(
            "Gemini returned an empty response."
        )

    # ------------------------------------------------------
    # Parse Gemini JSON response
    # ------------------------------------------------------

    try:
        guideline_output = json.loads(
            response.text
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            "Gemini did not return valid JSON."
        ) from error

    if not isinstance(guideline_output, dict):
        raise ValueError(
            "Gemini response must be a JSON object."
        )

    # Application-controlled metadata.
    guideline_output["audit_job_id"] = audit_job_id
    guideline_output["guide_uri"] = guide_uri
    guideline_output["questions_uri"] = questions_uri

    # ------------------------------------------------------
    # Validate generated enriched questions
    # ------------------------------------------------------

    _validate_guideline_output(
        generated_json=guideline_output,
        input_questions=questions,
    )

    # ------------------------------------------------------
    # Upload output to GCS
    # ------------------------------------------------------

    storage_client = storage.Client(
        project=PROJECT_ID,
    )

    bucket = storage_client.bucket(
        GCS_BUCKET
    )

    normalized_output_folder = (
        GUIDELINE_OUTPUT_FOLDER.strip("/")
    )

    blob_name = (
        f"{normalized_output_folder}/"
        f"{audit_job_id}_guideline_criteria.json"
    )

    blob = bucket.blob(blob_name)

    blob.upload_from_string(
        json.dumps(
            guideline_output,
            indent=2,
            ensure_ascii=False,
        ),
        content_type="application/json",
    )

    output_uri = (
        f"gs://{GCS_BUCKET}/{blob_name}"
    )

    print(
        "Agent 1B guideline criteria uploaded to: "
        f"{output_uri}"
    )

    return output_uri