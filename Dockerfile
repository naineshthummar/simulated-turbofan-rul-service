FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install . && useradd --create-home --uid 10001 app && mkdir -p /app/artifacts /app/data && chown -R app:app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "predictive_intelligence.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
