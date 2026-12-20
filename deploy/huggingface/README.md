---
title: RAG Enterprise Intelligence
emoji: 📚
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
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

The demo key is pre-filled and read-only. Uploading and re-indexing are
disabled for it.

Source code, benchmarks and design notes:
https://github.com/dushyant0078/rag-enterprise-intelligence

This Space is deployed automatically from that repository's `main` branch
(`.github/workflows/deploy-hf-space.yml`); this README and the Dockerfile
come from `deploy/huggingface/`.
