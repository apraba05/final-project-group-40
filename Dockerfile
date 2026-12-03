# CPU-only image that reruns the evaluation from the committed labels.
FROM python:3.11-slim

# make runs the pipeline; git lets run_info.json record a commit when one is mounted.
RUN apt-get update && apt-get install -y --no-install-recommends make git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install into .venv, where the Makefile expects it. The CPU index keeps the
# CUDA build of torch (several GB) out of the image on x86 machines.
COPY requirements.txt .
RUN python -m venv .venv \
    && .venv/bin/pip install --no-cache-dir \
       --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Download the embedding model now so that `make eval` needs no network.
ENV HF_HOME=/opt/hf
RUN .venv/bin/python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY . .
CMD ["make", "eval"]
