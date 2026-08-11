Agent 1B is the Guideline Decomposition Agent.

It receives:

1. An audit guideline document from Google Cloud Storage.
2. An audit questions JSON file from Google Cloud Storage.
3. An audit job ID.

The agent reads the complete guideline document and processes every audit question independently.

For each question, the agent preserves the original question ID and question text and generates guideline evidence criteria that are directly relevant to that specific question.

The generated criteria describe the visual, textual, procedural, or compliance evidence required to answer the question accurately.

The agent must not reuse unrelated criteria from another question, facility area, guideline section, room, or feature.

If the guideline does not contain a directly relevant requirement for a question, the agent must identify that no direct guideline match was found and generate conservative evidence requirements based only on the wording of the question.

This agent does not analyze the facility walkthrough video.

This agent does not access the Agent 1A Evidence Index.

This agent does not produce final Comply, Not Comply, or Unknown decisions.

Its output is an enriched audit questions JSON file that Agent 2 will use together with the Agent 1A Evidence Index.