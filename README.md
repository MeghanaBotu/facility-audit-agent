# AI-Powered Facility Audit Agent

An agentic AI system that analyzes facility walkthrough videos, understands audit guidelines, and generates evidence-based answers to facility audit questions.

The project uses a multi-agent workflow built with Google ADK, Gemini, Vertex AI, Python, and Google Cloud Storage.

## Objective

The goal is to reduce the manual effort involved in facility audits by converting walkthrough videos into structured audit evidence and using that evidence to answer audit questions.

Instead of repeatedly analyzing the same video for every question, the system performs a video understanding pass and creates a structured evidence index that downstream agents can use for reasoning.

## Architecture

```text
                Facility Audit Inputs
        ┌──────────────┬──────────────┐
        │              │              │
      Video        Guidelines      Questions
        │              │              │
        ▼              ▼              │
 ┌──────────────┐ ┌──────────────┐    │
 │   Agent 1A   │ │   Agent 1B   │    │
 │ Video         │ │ Guideline    │    │
 │ Dissector     │ │ Decomposition│    │
 └──────┬───────┘ └──────┬───────┘    │
        │                │             │
        ▼                ▼             │
 Evidence Index    Enriched Questions │
        │                │             │
        └────────┬───────┘             │
                 ▼
          ┌──────────────┐
          │   Agent 2    │
          │ Audit Question│
          │   Answering   │
          └──────┬───────┘
                 │
                 ▼
          Audit Answer JSON


Input:

video: https://storage.googleapis.com/audit-agent-501715-storage/input/video/LivingRoom1.mp4
guidelines: https://storage.googleapis.com/audit-agent-501715-storage/input/guidelines/guidelines.pdf
