FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --upgrade pip && pip install "aiokafka>=0.15.0"

COPY simulator/ ./simulator/

RUN useradd --create-home --shell /bin/bash simulator && chown -R simulator:simulator /app
USER simulator

CMD ["python", "-m", "simulator.worker"]
