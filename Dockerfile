# Keep It Calibrated: Streamlit app for Cloud Run.
#
# Build & run locally (use --platform on Apple Silicon; Cloud Run is amd64):
#   docker build --platform linux/amd64 -t keep-calibrated .
#   docker run --rm -p 8080:8080 --env-file .env keep-calibrated
#
# Deploy (Cloud Build uses this Dockerfile automatically):
#   gcloud run deploy keep-calibrated --source . --region asia-southeast1 \
#     --allow-unauthenticated --set-secrets GEMINI_API_KEY=gemini-key:latest \
#     --memory 1Gi --timeout 3600 --min-instances 1

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=8080

WORKDIR /srv

# Dependencies first so code changes don't bust the pip layer.
# All pinned packages ship manylinux wheels for 3.12: no compiler needed.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Unprivileged user; it owns runs/ so live runs can be written at runtime.
RUN useradd --create-home --uid 1000 app

COPY --chown=app:app procedures.md ./
COPY --chown=app:app profiles/ profiles/
COPY --chown=app:app app/ app/
# Saved runs, results.csv and the demo cache ship inside the image (AGENT.md).
COPY --chown=app:app runs/ runs/

USER app

EXPOSE 8080

# JSON form with `exec`: $PORT (set by Cloud Run) is expanded by sh, and exec
# makes Streamlit PID 1 so it receives SIGTERM and shuts down cleanly.
CMD ["sh", "-c", "exec streamlit run app/app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true --server.fileWatcherType=none --browser.gatherUsageStats=false"]
