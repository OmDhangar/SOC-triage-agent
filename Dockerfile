FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# ── Dependencies first (cached layer) ───────────────────────────────────────
# Copy only requirements so this layer is not invalidated by code changes.
COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ─────────────────────────────────────────────────────────
# Order: models → scenarios → engine → app server
COPY models.py .
COPY scenarios/ ./scenarios/
COPY server/soc_environment.py .
COPY server/app.py .

# Hugging Face Spaces requires port 7860.
EXPOSE 7860

# ── Liveness probe ────────────────────────────────────────────────────────────
# HF Spaces polls /health; if it fails 3 times the Space restarts.
# Using urllib (stdlib) — no extra dependency needed.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

# ── Start server ──────────────────────────────────────────────────────────────
# Single worker — the environment is stateful and not thread-safe across
# multiple workers.  uvicorn handles async I/O efficiently within one process.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", \
     "--workers", "1", "--log-level", "info"]