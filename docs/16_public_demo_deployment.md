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

The demo now runs as a single Hugging Face Docker Space (free CPU tier:
2 vCPU, 16 GB RAM) with the API and UI in one container.

## How it is built

- `deploy/huggingface/Dockerfile`: installs `requirements.txt`, then at
  **build time** generates and ingests the sample corpus and downloads both
  ONNX models, so visitors never wait for a model download.
- `deploy/huggingface/start.sh`: starts the API on `127.0.0.1:8000`, which
  is not exposed. Once `/health` answers, it starts Streamlit on the public
  port 7860. If either process exits, the container exits and the platform
  restarts it.
- `.github/workflows/deploy-hf-space.yml`: on every push to `main`, copies
  the repository plus the Space's own `Dockerfile` and `README.md` (which
  carries the Space metadata) and force-pushes them to the Space. It skips
  itself unless the `HF_SPACE` variable is set.

## The public demo key

The UI is pre-filled with a demo key (`API_DEMO_KEY` / `RAG_DEMO_API_KEY`) so
visitors can use the app straight away. The key is public by design, so it is:

- **read-only:** `/upload`, `/reindex` and `/evaluate` return 403 for it
  (`api/dependencies.py: require_write_access`, tests in
  `tests/api/test_demo_key.py`)
- **rate-limited** like every key (token bucket, 60 burst, 1 request/s refill)
- **unable to see more than the sample corpus**, because that is all the
  demo has ingested

The admin key comes from the Space secret `API_ADMIN_KEY`, or is random
when unset. The LLM key comes from the Space secret `GROQ_API_KEY`. Neither
appears in the repository.

## One-time setup

1. Create a Hugging Face Docker Space (Blank template, CPU basic).
2. In the Space's settings, add the secret `GROQ_API_KEY`.
3. In the GitHub repository's Actions settings, add the secret `HF_TOKEN`
   (a Hugging Face token with write access) and the variable `HF_SPACE`
   (`<hf-username>/<space-name>`).
4. Push to `main`, or run the workflow manually.

## Verified locally

Docker Hub was unreachable from the development sandbox, so the image itself
was not built there. Instead, the Dockerfile's steps and `start.sh` were run
as-is in a clean copy of the repository (the exact file set the workflow
pushes):

- the API came up and `/health` answered, then the UI served HTTP 200
- the UI pre-filled the demo key and showed the runtime status table
- `POST /chat` with the demo key returned a grounded, cited answer
  (citation confidence 0.95)
- `POST /reindex` with the demo key returned 403

The first real build happens on Hugging Face.
