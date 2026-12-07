
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --upgrade pip && \
    pip install \
        "streamlit>=1.67.0" \
        "httpx>=0.29.0" \
        "pandas>=3.1.1" \
        "plotly>=7.1.0"

COPY ui/ ./ui/

RUN useradd --create-home --shell /bin/bash ui && chown -R ui:ui /app
USER ui

EXPOSE 7860

CMD ["streamlit", "run", "ui/app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
