FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY labelSHARK /gpuLabelSHARK/labelSHARK
COPY pyproject.toml /gpuLabelSHARK/pyproject.toml
COPY infer.py /gpuLabelSHARK/infer.py

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir /gpuLabelSHARK
