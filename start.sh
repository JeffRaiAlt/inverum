#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "${1:-cpu}" in
    cpu) set -- -f compose.yaml ;;
    gpu) set -- -f compose.yaml -f compose.gpu.yaml ;;
    *) echo "Usage: sh start.sh [cpu|gpu]" >&2; exit 2 ;;
esac
docker compose "$@" up -d --build --wait --wait-timeout 1800
url="http://$(docker compose "$@" port inverum 8000)/ui/"
echo "$url"
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null; then
    xdg-open "$url" || true
fi
