FROM python:3.11-slim

WORKDIR /app

# Copy dependency definition first for better caching
COPY pyproject.toml .

# Install uv and project dependencies
RUN pip install uv && uv pip install --system -e .

# Copy the rest of the project
COPY . .

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
