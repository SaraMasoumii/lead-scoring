#!/bin/sh
# Install exactly what uv.lock says. Extra arguments go to uv, for example --no-dev.
set -e
if [ -z "$PIP_INDEX_URL" ]; then
    exec uv sync --locked --no-install-project "$@"
fi
# uv.lock names PyPI as the source, so a mirror cannot be used with `uv sync`. Same versions and
# same hashes, from another place.
uv export --frozen --no-emit-project --quiet "$@" -o /tmp/locked.txt
[ -d "$UV_PROJECT_ENVIRONMENT" ] || uv venv "$UV_PROJECT_ENVIRONMENT"
uv pip install --python "$UV_PROJECT_ENVIRONMENT" --require-hashes \
    --index-url "$PIP_INDEX_URL" -r /tmp/locked.txt
rm /tmp/locked.txt
