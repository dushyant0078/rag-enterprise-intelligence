# 16 — Public demo on Hugging Face Spaces

## Why it moved

The earlier demo was a Streamlit Community Cloud frontend calling a Render
free-tier API. Three problems:

1. **Visitors could not use it.** Every page needed an API key, and none
   was available to a visitor.
2. **Two cold starts.** Both services sleep when idle, so the first request
   waited for Streamlit to wake, then for Render.
3. **Not enough memory.** The full stack (bge-small + BM25 hybrid +
   cross-encoder) uses ~575 MB, and Render's free plan has 512 MB.

## What runs now

A Hugging Face **Gradio** Space (`deploy/huggingface/app.py`) runs the same
pipeline as the API **in-process**: hybrid retrieval, cross-encoder grounding
scores, the LLM (Groq, from the Space secret `GROQ_API_KEY`), and the
citation validator. It shows each answer with a grounded / refused badge,
the model that produced it (including when the extractive fallback answered),
and a citations table with confidence scores.

Docker Spaces need a paid plan on Hugging Face. Free Gradio Spaces come with
ZeroGPU hardware, which runs ordinary CPU code but refuses to start unless at
least one function is decorated with `@spaces.GPU`. `app.py` therefore
declares one placeholder function that is never called. All models run on
CPU through ONNX Runtime.

The FastAPI app and its auth layer are not exposed in the Space. Visitors
can only ask questions about the bundled sample corpus, so there is nothing
to upload, change or delete. The API's read-only demo key (`API_DEMO_KEY`,
`require_write_access`) remains for self-hosted deployments of the full
API + Streamlit stack.

## Files

- `deploy/huggingface/app.py`: Gradio UI. On first start it generates and
  ingests the sample corpus and downloads the two ONNX models.
- `deploy/huggingface/requirements.txt`: the pipeline's dependencies
  without the FastAPI/uvicorn/Streamlit server stack. The root file pins
  `fastapi==0.112.2`, which conflicts with Gradio 6's own FastAPI and
  OpenTelemetry requirements.
- `deploy/huggingface/packages.txt`: `tesseract-ocr`, for the scanned-PDF
  sample.
- `deploy/huggingface/README.md`: the Space's metadata (`sdk: gradio`,
  `python_version: "3.12"`, `app_file: app.py`) and its landing text.
- `.github/workflows/deploy-hf-space.yml`: on every push to `main`, copies
  the repository plus those four files into a fresh tree and force-pushes it
  to the Space. It skips itself unless the `HF_SPACE` variable is set.

## One-time setup

1. Create a Hugging Face Space: SDK Gradio, Blank template, the free hardware.
2. In the Space's settings, add the secret `GROQ_API_KEY`.
3. In the GitHub repository's Actions settings, add the secret `HF_TOKEN`
   (a Hugging Face token with write access) and the variable `HF_SPACE`
   (`<hf-username>/<space-name>`).
4. Push to `main`, or run the workflow manually.

## Verified locally

In a clean Python 3.12 environment with exactly the Space's install
(`gradio[oauth]==6.34.0`, `spaces`, `deploy/huggingface/requirements.txt`),
`app.py` ingested the corpus, loaded both models and served the UI. Queries
through `gradio_client`:

- the wire-transfer EDD question → grounded, cited answer (citation
  confidence 0.95)
- "Who is the CEO of the company?" → refused, no citations
