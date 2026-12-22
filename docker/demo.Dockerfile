# Public demo image: the Gradio app (deploy/huggingface/app.py) running the full
# pipeline in-process. Same app as the Hugging Face Space, packaged for any container
# host; deploy/aws/ runs it on AWS EC2.
#
# The sample corpus and both ONNX models (~200 MB) are baked in at build time, so a
# container starts serving without downloading anything. The LLM key is NOT baked in:
# pass GROQ_API_KEY at run time.
#
# Build:  docker build -f docker/demo.Dockerfile -t rag-demo .
# Run:    docker run -p 8080:7860 -e GROQ_API_KEY=... rag-demo

FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home appuser

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False

COPY deploy/huggingface/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip \
    && pip install "gradio==6.34.0" -r /tmp/requirements.txt

COPY . .
COPY deploy/huggingface/app.py /app/app.py

# Bake in the sample corpus and the models: importing app.py ingests the corpus and
# builds the pipeline (loading both ONNX models) once, at build time.
RUN python -c "import app" \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)"
CMD ["python", "app.py"]
