---
title: RAG Enterprise Intelligence
emoji: 📚
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Hybrid neural RAG with cited answers and refusals
---

# RAG Enterprise Intelligence: live demo

Ask questions over a sample enterprise corpus (HR, banking, legal, insurance,
technical, research, financial). Answers come with citations. When the
documents don't contain the answer, the app refuses instead of guessing.

Try:
- "How many weeks of paid parental leave does a first-year employee get?"
- "What is the enhanced due diligence threshold for international wire transfers?"
- "Who is the CEO of the company?" (not in the documents, so it should refuse)

The Space runs the retrieval and answering pipeline in-process, with only
the bundled sample corpus. Visitors can ask questions; there is nothing to
upload, change or delete.

Source code, benchmarks and design notes:
https://github.com/dushyant0078/rag-enterprise-intelligence

This Space is deployed automatically from that repository's `main` branch
(`.github/workflows/deploy-hf-space.yml`). This README, `app.py`,
`requirements.txt` and `packages.txt` come from `deploy/huggingface/`.
