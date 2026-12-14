FROM python:3.10-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential swig \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PATH="/app/.venv/bin:${PATH}"
ENV UV_LINK_MODE=copy

# Keep dependency installation cached when only application code changes.
COPY pyproject.toml uv.lock LICENSE.txt ./
COPY lighthouse/__init__.py ./lighthouse/__init__.py
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --python /usr/local/bin/python --no-install-project

COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --python /usr/local/bin/python

EXPOSE 8050

CMD ["lighthouse", "--config", "configs/docker.py"]
