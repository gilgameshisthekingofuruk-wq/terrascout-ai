# ══════════════════════════════════════════════════════════════
# TerraScout AI — Container image
# ══════════════════════════════════════════════════════════════
# Build:  docker build -t terrascout-ai .
# Run:    docker run --rm -p 8501:8501 --env-file .env terrascout-ai
# ──────────────────────────────────────────────────────────────

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Geospatial system libraries — match packages.txt for parity with Streamlit Cloud
RUN apt-get update && apt-get install -y --no-install-recommends \
        gdal-bin \
        libgdal-dev \
        libproj-dev \
        libgeos-dev \
        libspatialindex-dev \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Copy application code
COPY app.py ./
COPY src/ ./src/
COPY .streamlit/ ./.streamlit/

# Drop privileges
RUN useradd --create-home --uid 1000 terrascout \
    && chown -R terrascout:terrascout /app
USER terrascout

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py"]
