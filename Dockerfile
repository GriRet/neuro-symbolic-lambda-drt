ARG PYTORCH_IMAGE=pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime
FROM ${PYTORCH_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    VIRTUAL_ENV=/opt/venv \
    LAMBDA_DRT_CKPT_ROOT=/workspace/artifacts/lambda_drt_runtime/cache \
    HF_HOME=/workspace/artifacts/lambda_drt_runtime/hf \
    TORCH_HOME=/workspace/artifacts/lambda_drt_runtime/torch \
    PATH=/opt/venv/bin:$PATH

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        python3-venv \
        rsync \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /tmp/lambda_drt_requirements.txt
RUN python -m venv --system-site-packages ${VIRTUAL_ENV} \
    && ${VIRTUAL_ENV}/bin/python -m pip install --upgrade pip setuptools wheel \
    && ${VIRTUAL_ENV}/bin/python -m pip install -r /tmp/lambda_drt_requirements.txt \
    && ${VIRTUAL_ENV}/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    && ${VIRTUAL_ENV}/bin/python -c "import transformers, datasets, peft, wandb; print('deps ok', transformers.__version__)"

COPY . /workspace
RUN mkdir -p \
    /workspace/artifacts/lambda_drt_runtime/cache \
    /workspace/artifacts/lambda_drt_runtime/hf \
    /workspace/artifacts/lambda_drt_runtime/torch

CMD ["bash"]
