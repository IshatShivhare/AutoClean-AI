# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AUTOCLEAN_DATA_DIR=/data

WORKDIR /app
RUN useradd --create-home --uid 10001 autoclean \
    && mkdir -p /data \
    && chown autoclean:autoclean /data

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

USER autoclean
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/healthz', timeout=4)"

CMD ["python", "-m", "autoclean", "serve", "--host", "0.0.0.0"]
