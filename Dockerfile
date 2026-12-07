# One container: Postgres 17 + pgvector, and the Gradio app. Used by the Hugging Face Space.
FROM pgvector/pgvector:pg17

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv python3-pip \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/venv/bin:/usr/lib/postgresql/17/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    OMP_NUM_THREADS=2
WORKDIR /home/user/app

RUN python3 -m venv /home/user/venv
COPY --chown=user requirements.txt .
# The base image's pip is too old to read current wheel metadata, so upgrade it first.
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# Bake the index artifacts and the three vision towers into the image so a cold start
# only has to load them, not download them.
RUN python -c "from rvs.bootstrap import ensure_artifacts; ensure_artifacts()" \
 && python -c "from rvs import config; from rvs.models import Embedder; [Embedder(k, device='cpu') for k in config.MODELS]"

# Everything is in the image now; do not call the Hub at start-up.
ENV HF_HUB_OFFLINE=1

EXPOSE 7860
CMD ["bash", "start.sh"]
