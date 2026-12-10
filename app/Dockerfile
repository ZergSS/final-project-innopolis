# syntax=docker/dockerfile:1.7
# База закреплена по digest (python:3.13-slim, Python 3.13.18).
ARG PYTHON_IMAGE=python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

FROM ${PYTHON_IMAGE} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /build

# requirements.txt — полный lock-файл (uv export), поэтому ставим с --no-deps:
# версии транзитивных зависимостей уже зафиксированы.
# torch ставится отдельно CPU-сборкой: версия из PyPI тянет nvidia-* и triton (+4 GB, CUDA не нужна).
COPY requirements.txt ./
RUN grep -Ev '^(torch|triton|nvidia)' requirements.txt > requirements-runtime.txt \
 && pip install --upgrade pip \
 && pip install --no-deps -r requirements-runtime.txt \
 && pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"


FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"

# libgomp1 нужен lightgbm и scikit-learn (OpenMP)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

COPY app/ ./app/
COPY ml/ ./ml/
COPY feature_store/ ./feature_store/
COPY etl/ ./etl/
COPY sql/ ./sql/
COPY alembic/ ./alembic/
COPY alembic.ini ./

RUN useradd --create-home --shell /bin/bash --uid 10001 appuser \
 && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
