FROM python:3.11-slim

WORKDIR /app

# Copy dependency definition first for better caching
COPY pyproject.toml .

# Copy the rest of the project (needed for install -e .)
COPY . .

# Install uv and project dependencies
RUN pip install uv && uv pip install --system -e .

EXPOSE 7860

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
