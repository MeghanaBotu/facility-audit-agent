import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from utils.file_loader import load_instructions_file


load_dotenv()

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash")


def run_video_agent(video_uri: str, audit_job_id: str = "JOB_001") -> str:
    """
    Sends one GCS video to Gemini and returns the structured
    Evidence Index JSON as text.
    """

    if not video_uri:
        raise ValueError("video_uri is required.")

    if not video_uri.startswith("gs://"):
        raise ValueError("video_uri must be a valid gs:// URI.")

    instructions = load_instructions_file(
        "agents/video_agent/instructions.txt"
    )

    prompt = f"""
{instructions}

Audit job ID:
{audit_job_id}

Source video URI:
{video_uri}

Return only the required JSON object.
Do not wrap the JSON in Markdown code fences.
"""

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
            types.Part.from_text(text=prompt),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text