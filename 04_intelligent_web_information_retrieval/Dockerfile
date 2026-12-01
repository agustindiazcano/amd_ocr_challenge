FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/models/model

# Install pure-Python and non-PyTorch dependencies without touching ROCm PyTorch.
RUN pip install --no-cache-dir \
    httpx \
    beautifulsoup4 \
    huggingface_hub \
    safetensors \
    tokenizers \
    jinja2 \
    regex \
    pyyaml \
    tqdm \
    psutil \
    packaging \
    requests

# Install transformers and accelerate with --no-deps so the base ROCm PyTorch stack is never overwritten.
RUN pip install --no-cache-dir --no-deps \
    transformers \
    accelerate

# Verify ROCm PyTorch + runtime dependencies on Python 3.14.
RUN python3 -c "import torch, transformers, accelerate, httpx, bs4, jinja2; print('PyTorch:', torch.__version__, 'HIP:', torch.version.hip)"

# Bake compact instruction model into /models/model and purge download caches in the same layer.
ARG MODEL_ID=Qwen/Qwen2.5-3B-Instruct
RUN mkdir -p /models/model /app/output && \
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${MODEL_ID}', local_dir='/models/model', ignore_patterns=['*.msgpack', '*.h5', '*.ot', '*.onnx'])" && \
    rm -rf /root/.cache/huggingface /models/model/.cache

# Enforce 100% offline execution at evaluation time.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY app/ /app/

CMD ["python3", "/app/daemon.py"]
