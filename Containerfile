FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY gpulabelshark /gpuLabelSHARK/gpulabelshark
COPY pyproject.toml /gpuLabelSHARK/pyproject.toml

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir /gpuLabelSHARK
