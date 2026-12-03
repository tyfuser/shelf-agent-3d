FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY docs/ ./docs/

ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

EXPOSE 8090
CMD ["python", "-m", "shelf_agent.server", "--host", "0.0.0.0", "--port", "8090"]
