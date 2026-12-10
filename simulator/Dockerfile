# syntax=docker/dockerfile:1.7
# База закреплена по digest (python:3.13-slim, Python 3.13.18).
ARG PYTHON_IMAGE=python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

FROM ${PYTHON_IMAGE} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --upgrade pip \
 && pip install "aiokafka==0.15.0"


FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY simulator/ ./simulator/

RUN useradd --create-home --shell /bin/bash --uid 10003 simulator \
 && chown -R simulator:simulator /app
USER simulator

# Воркер без HTTP-порта: живость проверяет docker compose через restart: unless-stopped.
CMD ["python", "simulator/worker.py"]
