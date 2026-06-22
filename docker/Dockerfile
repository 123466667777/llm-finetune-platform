FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3-pip \
    git wget curl vim \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

WORKDIR /workspace

# Python 依赖（分层缓存）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir flash-attn --no-build-isolation || true

# 应用代码
COPY . .

ENV PYTHONPATH=/workspace
ENV CUDA_VISIBLE_DEVICES=0

CMD ["python", "-m", "src.inference.serve", "--model_path", "/workspace/output/merged", "--port", "8080"]
