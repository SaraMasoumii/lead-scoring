#!/bin/sh
# Run as the owner of the mounted output folders, so that charts and reports belong to
# whoever started Compose. No user ID has to be configured.
set -e
if [ "$(id -u)" = "0" ]; then
    owner=$(stat -c %u charts)
    group=$(stat -c %g charts)
    exec setpriv --reuid "$owner" --regid "$group" --clear-groups python -m lead_scoring "$@"
fi
exec python -m lead_scoring "$@"
