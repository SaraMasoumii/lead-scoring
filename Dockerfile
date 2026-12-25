# Both images can be replaced, for networks where Docker Hub or PyPI is not reachable.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm
# hadolint ignore=DL3006
FROM ${PYTHON_IMAGE} AS runtime

# Empty: install from PyPI. Set: install the same locked versions and hashes from a mirror.
ARG PIP_INDEX_URL=
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    MPLCONFIGDIR=/tmp/matplotlib \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app

RUN pip install --no-cache-dir uv==0.14.0

# Dependencies first: code changes then do not reinstall them.
COPY pyproject.toml uv.lock install-locked.sh ./
RUN sh install-locked.sh --no-dev

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
COPY src ./src
RUN mkdir -p artifacts reports charts && chown 1000:1000 artifacts reports charts

# Starts as root only to drop to the owner of the output folders.
ENTRYPOINT ["sh", "/usr/local/bin/docker-entrypoint.sh"]
CMD ["run-all"]

FROM runtime AS test
RUN sh install-locked.sh
COPY tests ./tests
USER 1000:1000
ENTRYPOINT ["python", "-m", "pytest", "-p", "no:cacheprovider"]
CMD []
