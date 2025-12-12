FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# Bring in shared common/ (available on PYTHONPATH)
COPY common /app/common
RUN pip install --upgrade pip

# Copy and install client package
COPY client/pyproject.toml /app/
RUN pip install .

# Copy application code
COPY client/client.py /app/client.py

# Defaults for local override
ENV SERVER_URL=http://host.docker.internal:8000
ENV CLIENT_ID=client_container

CMD ["python", "client.py", "--rounds", "5", "--sleep", "3"]


