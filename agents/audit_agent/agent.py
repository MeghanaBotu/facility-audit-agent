import json
import os
import re
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from google import genai
from google.cloud import storage
from google.genai import types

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

OUTPUT_BUCKET = os.getenv("GCS_BUCKET")

ANSWER_OUTPUT_FOLDER = os.getenv(
    "ANSWER_OUTPUT_FOLDER",
    "output/answers",
)


# ==========================================================
# GCS helper functions
# ==========================================================

def _parse_gcs_uri(
    gcs_uri: str,
) -> tuple[str, str]:
    """
    Converts a GCS URI into bucket name and object path.

    Example:
        gs://bucket-name/folder/file.json

    Returns:
        ("bucket-name", "folder/file.json")
    """

    if not gcs_uri or not gcs_uri.startswith("gs://"):
        raise ValueError(
            f"Invalid GCS URI: {gcs_uri}"
        )

    parsed_uri = urlparse(gcs_uri)

    bucket_name = parsed_uri.netloc
    blob_name = parsed_uri.path.lstrip("/")

    if not bucket_name or not blob_name:
        raise ValueError(
            f"Invalid GCS URI: {gcs_uri}"
        )

    return bucket_name, blob_name


def _download_json_from_gcs(
    gcs_uri: str,
) -> dict[str, Any]:
    """
    Downloads and parses a JSON file from GCS.
    """

    bucket_name, blob_name = _parse_gcs_uri(
        gcs_uri
    )

    storage_client = storage.Client(
        project=PROJECT_ID
    )

    bucket = storage_client.bucket(
        bucket_name
    )

    blob = bucket.blob(
        blob_name
    )

    if not blob.exists():
        raise FileNotFoundError(
            f"JSON file was not found in GCS: {gcs_uri}"
        )

    json_text = blob.download_as_text(
        encoding="utf-8"
    )

    try:
        json_data = json.loads(
            json_text
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            "The GCS file does not contain valid JSON: "
            f"{gcs_uri}"
        ) from error

    if not isinstance(json_data, dict):
        raise ValueError(
            "Expected a JSON object in GCS file: "
            f"{gcs_uri}"
        )

    return json_data


def _upload_json_to_gcs(
    data: dict[str, Any],
    bucket_name: str,
    blob_name: str,
) -> str:
    """
    Uploads a dictionary as formatted JSON to GCS.
    """

    storage_client = storage.Client(
        project=PROJECT_ID
    )

    bucket = storage_client.bucket(
        bucket_name
    )

    blob = bucket.blob(
        blob_name
    )

    json_text = json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
    )

    blob.upload_from_string(
        json_text,
        content_type="application/json",
    )

    return (
        f"gs://{bucket_name}/{blob_name}"
    )


# ==========================================================
# Text and retrieval helper functions
# ==========================================================

def _normalize_text(
    value: Any,
) -> str:
    """
    Converts strings, lists, dictionaries, and other values
    into lowercase searchable text.
    """

    if value is None:
        return ""

    if isinstance(value, str):
        return value.lower()

    if isinstance(value, list):
        return " ".join(
            _normalize_text(item)
            for item in value
        )

    if isinstance(value, dict):
        return " ".join(
            _normalize_text(item)
            for item in value.values()
        )

    return str(value).lower()


def _tokenize(
    text: str,
) -> set[str]:
    """
    Converts text into a unique set of searchable tokens.
    """

    return set(
        re.findall(
            r"[a-zA-Z0-9]+",
            text.lower(),
        )
    )


def _calculate_relevance_score(
    query_text: str,
    evidence_text: str,
) -> float:
    """
    Calculates a token-overlap relevance score.

    This retrieval method can later be replaced with
    pgvector or another vector database.
    """

    query_tokens = _tokenize(
        query_text
    )

    evidence_tokens = _tokenize(
        evidence_text
    )

    if not query_tokens or not evidence_tokens:
        return 0.0

    matching_tokens = query_tokens.intersection(
        evidence_tokens
    )

    return (
        len(matching_tokens)
        / len(query_tokens)
    )


# ==========================================================
# Questions input handling
# ==========================================================

def _get_questions_array(
    questions_json: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Finds the audit questions array in the input JSON.

    Supported fields:
        questions
        audit_questions
        questionsArray
        auditQuestions
    """

    possible_fields = [
        "questions",
        "audit_questions",
        "questionsArray",
        "auditQuestions",
    ]

    for field_name in possible_fields:
        value = questions_json.get(
            field_name
        )

        if isinstance(value, list) and value:
            return value

    available_fields = list(
        questions_json.keys()
    )

    raise ValueError(
        "Questions JSON does not contain a recognized "
        "non-empty questions array. "
        f"Expected one of: {possible_fields}. "
        f"Available fields: {available_fields}"
    )


# ==========================================================
# Agent 1B output handling
# ==========================================================

def _get_guideline_criteria_array(
    guideline_json: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Finds the question-level criteria array in Agent 1B output.

    The current Agent 1B output uses:

    {
        "audit_job_id": "...",
        "guide_uri": "...",
        "questions_uri": "...",
        "enriched_questions": [...]
    }

    Other field names are also supported for compatibility.
    """

    possible_fields = [
        "enriched_questions",
        "guideline_criteria",
        "evidence_criteria",
        "criteria",
        "guidelineEvidenceCriteria",
        "guidelines",
    ]

    for field_name in possible_fields:
        value = guideline_json.get(
            field_name
        )

        if isinstance(value, list) and value:
            return value

    available_fields = list(
        guideline_json.keys()
    )

    raise ValueError(
        "Agent 1B JSON does not contain a recognized "
        "non-empty guideline criteria array. "
        f"Expected one of: {possible_fields}. "
        f"Available fields: {available_fields}"
    )


def _find_matching_guideline_criteria(
    question: dict[str, Any],
    criteria_array: list[dict[str, Any]],
) -> Any:
    """
    Finds the Agent 1B criteria matching an audit question.

    First attempts an exact question_id match.
    If no exact match is available, it uses text similarity.
    """

    question_id = (
        question.get("question_id")
        or question.get("id")
    )

    question_text = _normalize_text(
        question.get("question")
        or question.get("question_text")
        or question.get("description")
    )

    # Exact question_id match.
    if question_id:
        for criterion in criteria_array:
            if not isinstance(criterion, dict):
                continue

            criterion_question_id = (
                criterion.get("question_id")
                or criterion.get("id")
            )

            if criterion_question_id == question_id:
                return (
                    criterion.get(
                        "guideline_evidence_criteria"
                    )
                    or criterion.get(
                        "evidence_criteria"
                    )
                    or criterion.get("criteria")
                    or []
                )

    # Text-similarity fallback.
    best_match: dict[str, Any] | None = None
    best_score = 0.0

    for criterion in criteria_array:
        if not isinstance(criterion, dict):
            continue

        criterion_text = _normalize_text(
            criterion
        )

        score = _calculate_relevance_score(
            query_text=question_text,
            evidence_text=criterion_text,
        )

        if score > best_score:
            best_score = score
            best_match = criterion

    if best_match is None:
        return []

    return (
        best_match.get(
            "guideline_evidence_criteria"
        )
        or best_match.get(
            "evidence_criteria"
        )
        or best_match.get("criteria")
        or []
    )


# ==========================================================
# Evidence retrieval
# ==========================================================

def _build_question_search_text(
    question: dict[str, Any],
    guideline_criteria: Any,
) -> str:
    """
    Builds a retrieval query from an audit question and its
    guideline evidence criteria.
    """

    search_parts = [
        question.get("question"),
        question.get("question_text"),
        question.get("description"),
        guideline_criteria,
    ]

    return _normalize_text(
        search_parts
    )


def _build_segment_search_text(
    segment: dict[str, Any],
) -> str:
    """
    Builds searchable text from one Agent 1A evidence segment.
    """

    searchable_fields = [
        segment.get("facility_area"),
        segment.get("visual_observations"),
        segment.get("audio_commentary"),
        segment.get("audio_visual_alignment"),
        segment.get("audit_relevant_tags"),
        segment.get("key_frames"),
        segment.get("uncertainties"),
    ]

    return _normalize_text(
        searchable_fields
    )


def _extract_best_frame(
    segment: dict[str, Any],
) -> dict[str, Any]:
    """
    Extracts one usable key frame from an Agent 1A segment.

    Prefers a frame with a real GCS URI. If no URI exists,
    it still returns the first key-frame timestamp and
    description.
    """

    key_frames = segment.get(
        "key_frames",
        [],
    )

    if (
        not isinstance(key_frames, list)
        or not key_frames
    ):
        return {
            "frame_uri": None,
            "timestamp": segment.get(
                "start_time"
            ),
            "frame_description": None,
        }

    selected_frame: dict[str, Any] | None = None

    for frame in key_frames:
        if not isinstance(frame, dict):
            continue

        frame_uri = (
            frame.get("frame_uri")
            or frame.get("frame_url")
            or frame.get("image_uri")
        )

        if frame_uri:
            selected_frame = frame
            break

    if selected_frame is None:
        first_frame = key_frames[0]

        if isinstance(first_frame, dict):
            selected_frame = first_frame
        else:
            return {
                "frame_uri": None,
                "timestamp": segment.get(
                    "start_time"
                ),
                "frame_description": None,
            }

    return {
        "frame_uri": (
            selected_frame.get("frame_uri")
            or selected_frame.get("frame_url")
            or selected_frame.get("image_uri")
        ),
        "timestamp": (
            selected_frame.get("timestamp")
            or segment.get("start_time")
        ),
        "frame_description": selected_frame.get(
            "description"
        ),
    }


def _retrieve_top_k_evidence(
    question: dict[str, Any],
    guideline_criteria: Any,
    evidence_index: dict[str, Any],
    top_k: int,
) -> list[dict[str, Any]]:
    """
    Retrieves the Top-K matching evidence segments from
    Agent 1A output.
    """

    query_text = _build_question_search_text(
        question=question,
        guideline_criteria=guideline_criteria,
    )

    segments = evidence_index.get(
        "segments",
        [],
    )

    if not isinstance(segments, list):
        raise ValueError(
            "Agent 1A Evidence Index must contain "
            "a segments array."
        )

    ranked_evidence: list[dict[str, Any]] = []

    for segment in segments:
        if not isinstance(segment, dict):
            continue

        segment_text = _build_segment_search_text(
            segment
        )

        score = _calculate_relevance_score(
            query_text=query_text,
            evidence_text=segment_text,
        )

        frame = _extract_best_frame(
            segment
        )

        ranked_evidence.append(
            {
                "segment_id": segment.get(
                    "segment_id"
                ),
                "facility_area": segment.get(
                    "facility_area"
                ),
                "start_time": segment.get(
                    "start_time"
                ),
                "end_time": segment.get(
                    "end_time"
                ),
                "visual_observations": segment.get(
                    "visual_observations",
                    [],
                ),
                "audio_commentary": segment.get(
                    "audio_commentary"
                ),
                "audio_visual_alignment": segment.get(
                    "audio_visual_alignment"
                ),
                "audit_relevant_tags": segment.get(
                    "audit_relevant_tags",
                    [],
                ),
                "uncertainties": segment.get(
                    "uncertainties",
                    [],
                ),
                "frame_uri": frame.get(
                    "frame_uri"
                ),
                "timestamp": frame.get(
                    "timestamp"
                ),
                "frame_description": frame.get(
                    "frame_description"
                ),
                "retrieval_score": round(
                    score,
                    4,
                ),
            }
        )

    ranked_evidence.sort(
        key=lambda item: item[
            "retrieval_score"
        ],
        reverse=True,
    )

    return ranked_evidence[:top_k]


# ==========================================================
# Gemini response handling
# ==========================================================

def _extract_json_from_response(
    response_text: str,
) -> dict[str, Any]:
    """
    Removes optional Markdown code fences and parses
    Gemini's JSON response.
    """

    cleaned_text = response_text.strip()

    if cleaned_text.startswith("```json"):
        cleaned_text = cleaned_text[7:]

    elif cleaned_text.startswith("```"):
        cleaned_text = cleaned_text[3:]

    if cleaned_text.endswith("```"):
        cleaned_text = cleaned_text[:-3]

    cleaned_text = cleaned_text.strip()

    try:
        parsed_json = json.loads(
            cleaned_text
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            "Gemini returned invalid JSON."
        ) from error

    if not isinstance(parsed_json, dict):
        raise ValueError(
            "Gemini response must be a JSON object."
        )

    return parsed_json


def _validate_answered_output(
    answered_json: dict[str, Any],
    expected_question_count: int,
) -> None:
    """
    Performs basic validation of Agent 2 output.
    """

    possible_fields = [
        "answered_questions",
        "enriched_questions_with_answers",
        "questions",
    ]

    answered_questions = None

    for field_name in possible_fields:
        value = answered_json.get(
            field_name
        )

        if isinstance(value, list):
            answered_questions = value
            break

    if answered_questions is None:
        raise ValueError(
            "Gemini response does not contain an answered "
            "questions array. Expected one of: "
            f"{possible_fields}"
        )

    if len(answered_questions) != expected_question_count:
        raise ValueError(
            "Gemini did not return exactly one answer "
            "for every audit question."
        )

    allowed_answers = {
        "Comply",
        "NotComply",
        "Unknown",
    }

    for index, item in enumerate(
        answered_questions,
        start=1,
    ):
        if not isinstance(item, dict):
            raise ValueError(
                f"Answered question at position {index} "
                "must be a JSON object."
            )

        answer = item.get("answer")

        if answer not in allowed_answers:
            raise ValueError(
                f"Answered question at position {index} "
                f"contains an invalid answer: {answer}. "
                f"Allowed answers: {sorted(allowed_answers)}"
            )

        if answer in {
            "Comply",
            "NotComply",
        }:
            selected_timestamp = (
                item.get("selected_timestamp")
                or item.get("evidence_timestamp")
            )

            selection_reason = (
                item.get("selection_reason")
                or item.get("selectionReasonText")
            )

            if (
                not isinstance(
                    selected_timestamp,
                    str,
                )
                or not selected_timestamp.strip()
            ):
                raise ValueError(
                    f"Answer {answer} at position {index} "
                    "must contain a selected timestamp."
                )

            if (
                not isinstance(
                    selection_reason,
                    str,
                )
                or not selection_reason.strip()
            ):
                raise ValueError(
                    f"Answer {answer} at position {index} "
                    "must contain a selection reason."
                )


# ==========================================================
# Main Agent 2 function
# ==========================================================

def run_audit_answering_agent(
    questions_uri: str,
    guideline_criteria_uri: str,
    evidence_index_uri: str,
    audit_job_id: str,
    top_k: int = 3,
) -> str:
    """
    Runs Agent 2: Audit Question Answering.

    Inputs:
        - Original audit questions JSON
        - Agent 1B enriched guideline criteria JSON
        - Agent 1A Evidence Index JSON
        - Audit job ID

    Processing:
        - Matches each question to Agent 1B criteria
        - Retrieves Top-K matching Agent 1A evidence segments
        - Sends only the retrieved evidence to Gemini
        - Generates Comply, NotComply, or Unknown answers

    Output:
        - Answered audit questions JSON in GCS
    """

    # ------------------------------------------------------
    # Validate environment configuration
    # ------------------------------------------------------

    if not PROJECT_ID:
        raise ValueError(
            "GOOGLE_CLOUD_PROJECT is missing from .env."
        )

    if not OUTPUT_BUCKET:
        raise ValueError(
            "GCS_BUCKET is missing from .env."
        )

    if not MODEL_NAME:
        raise ValueError(
            "MODEL_NAME is missing from .env."
        )

    if not ANSWER_OUTPUT_FOLDER:
        raise ValueError(
            "ANSWER_OUTPUT_FOLDER is missing from .env."
        )

    # ------------------------------------------------------
    # Validate function inputs
    # ------------------------------------------------------

    if not questions_uri:
        raise ValueError(
            "questions_uri is required."
        )

    _parse_gcs_uri(
        questions_uri
    )

    if not guideline_criteria_uri:
        raise ValueError(
            "guideline_criteria_uri is required."
        )

    _parse_gcs_uri(
        guideline_criteria_uri
    )

    if not evidence_index_uri:
        raise ValueError(
            "evidence_index_uri is required."
        )

    _parse_gcs_uri(
        evidence_index_uri
    )

    if not audit_job_id:
        raise ValueError(
            "audit_job_id is required."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    # ------------------------------------------------------
    # Download JSON inputs
    # ------------------------------------------------------

    print("Downloading Agent 2 input files.")

    questions_json = _download_json_from_gcs(
        questions_uri
    )

    guideline_json = _download_json_from_gcs(
        guideline_criteria_uri
    )

    evidence_index = _download_json_from_gcs(
        evidence_index_uri
    )

    # ------------------------------------------------------
    # Read arrays from input files
    # ------------------------------------------------------

    questions = _get_questions_array(
        questions_json
    )

    criteria_array = _get_guideline_criteria_array(
        guideline_json
    )

    print(
        f"Loaded {len(questions)} audit questions."
    )

    print(
        f"Loaded {len(criteria_array)} enriched "
        "guideline question records."
    )

    # ------------------------------------------------------
    # Retrieve evidence for each question
    # ------------------------------------------------------

    questions_with_evidence: list[
        dict[str, Any]
    ] = []

    for question in questions:
        if not isinstance(question, dict):
            raise ValueError(
                "Every audit question must be "
                "a JSON object."
            )

        question_id = (
            question.get("question_id")
            or question.get("id")
        )

        question_text = (
            question.get("question")
            or question.get("question_text")
            or question.get("description")
        )

        if (
            not isinstance(question_id, str)
            or not question_id.strip()
        ):
            raise ValueError(
                "An audit question is missing "
                "a valid question_id."
            )

        if (
            not isinstance(question_text, str)
            or not question_text.strip()
        ):
            raise ValueError(
                f"Question {question_id} is missing "
                "valid question text."
            )

        guideline_criteria = (
            _find_matching_guideline_criteria(
                question=question,
                criteria_array=criteria_array,
            )
        )

        retrieved_evidence = (
            _retrieve_top_k_evidence(
                question=question,
                guideline_criteria=guideline_criteria,
                evidence_index=evidence_index,
                top_k=top_k,
            )
        )

        questions_with_evidence.append(
            {
                "question_id": question_id.strip(),
                "question": question_text.strip(),
                "answer_options": [
                    "Comply",
                    "NotComply",
                    "Unknown",
                ],
                "guideline_evidence_criteria": (
                    guideline_criteria
                ),
                "retrieved_evidence": (
                    retrieved_evidence
                ),
            }
        )

        print(
            f"Retrieved {len(retrieved_evidence)} "
            f"evidence records for {question_id}."
        )

    # ------------------------------------------------------
    # Load Agent 2 instructions
    # ------------------------------------------------------

    instructions = load_instructions_file(
        "agents/audit_agent/instructions.txt"
    )

    prompt_payload = {
        "audit_job_id": audit_job_id,
        "questions": questions_with_evidence,
    }

    prompt = f"""
{instructions}

Audit input JSON:

{json.dumps(
    prompt_payload,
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
    # Generate final audit answers
    # ------------------------------------------------------

    print(
        "Sending retrieved evidence and questions "
        "to Gemini."
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_text(
                text=prompt
            )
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

    answered_json = _extract_json_from_response(
        response.text
    )

    answered_json["audit_job_id"] = (
        audit_job_id
    )

    answered_json["questions_uri"] = (
        questions_uri
    )

    answered_json["guideline_criteria_uri"] = (
        guideline_criteria_uri
    )

    answered_json["evidence_index_uri"] = (
        evidence_index_uri
    )

    # ------------------------------------------------------
    # Validate Agent 2 output
    # ------------------------------------------------------

    _validate_answered_output(
        answered_json=answered_json,
        expected_question_count=len(questions),
    )

    # ------------------------------------------------------
    # Upload final output to GCS
    # ------------------------------------------------------

    normalized_output_folder = (
        ANSWER_OUTPUT_FOLDER.strip("/")
    )

    output_blob_name = (
        f"{normalized_output_folder}/"
        f"{audit_job_id}_answered_questions.json"
    )

    output_uri = _upload_json_to_gcs(
        data=answered_json,
        bucket_name=OUTPUT_BUCKET,
        blob_name=output_blob_name,
    )

    print(
        "Agent 2 answered questions uploaded to: "
        f"{output_uri}"
    )

    return output_uri