# syntax=docker/dockerfile:1.7
# База закреплена по digest (python:3.13-slim, Python 3.13.18).
ARG PYTHON_IMAGE=python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

FROM ${PYTHON_IMAGE} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Версии совпадают с requirements.txt (lock uv), чтобы UI и API не разъезжались.
RUN pip install --upgrade pip \
 && pip install \
        "streamlit==1.67.0" \
        "httpx==0.29.0" \
        "pandas==3.1.1" \
        "plotly==7.1.0"


FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY ui/ ./ui/

RUN useradd --create-home --shell /bin/bash --uid 10002 ui \
 && chown -R ui:ui /app
USER ui

EXPOSE 7860

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=3)"

CMD ["streamlit", "run", "ui/app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
