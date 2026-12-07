# Container used for all runs in the paper (NVIDIA vLLM image + the packages below).
FROM nvcr.io/nvidia/vllm:25.12.post1-py3
ENV VLLM_USE_V1=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY docker/requirements-container.txt docker/constraints-ngc.txt /tmp/
# The constraints keep the image's own torch / vllm / transformers / flash-attn.
RUN pip install --no-cache-dir -c /tmp/constraints-ngc.txt -r /tmp/requirements-container.txt
