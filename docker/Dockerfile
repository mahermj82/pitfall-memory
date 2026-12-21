# Fully qualified image name: works with Docker and Podman.
FROM docker.io/library/python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres,api]" "litellm[proxy]>=1.50"
COPY docker/litellm_config.yaml ./docker/litellm_config.yaml

EXPOSE 4000 8001
