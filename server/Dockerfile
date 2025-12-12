FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
WORKDIR /app

# System deps (optional minimal build tooling)
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# Bring in shared common/ (available on PYTHONPATH)
COPY common /app/common

# Copy and install server package
COPY server/pyproject.toml server/README.md /app/
RUN pip install .

# Copy application code
COPY server/app /app/app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]


