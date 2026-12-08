#!/usr/bin/env bash
# Run a command against a PR worktree inside a throwaway rootless container:
# no network, no capabilities, the worktree is the only writable mount, the Mojo
# toolchain is read-only, nothing else of the host is visible (no ~/.ssh, no gh token).
#   run.sh <worktree> <command...>
#
# The toolchain is a uv venv built from uv.lock with the fixtures group (mojo,
# max-core, numpy, gguf), outside every repo so a PR cannot write to it:
#   UV_PROJECT_ENVIRONMENT=$VENV uv sync --frozen --group fixtures --project <main checkout>
# Its scripts carry absolute shebangs, so the venv and uv's CPython are mounted
# at their host paths.
set -uo pipefail
WT="$(cd "$1" && pwd)" || exit 2; shift
VENV="${MOJO_SANDBOX_VENV:-$HOME/.local/share/mojo-dllm-sandbox/venv}"
[ -x "$VENV/bin/mojo" ] || { echo "!! toolchain not found at $VENV" >&2; exit 2; }
PYHOME="$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")"
[ -d "$PYHOME" ] || { echo "!! uv python not found for $VENV" >&2; exit 2; }
exec podman run --rm --network=none --userns=keep-id --cap-drop=all \
  --security-opt no-new-privileges --pids-limit=2048 --memory=12g --cpus=6 \
  --tmpfs /tmp:exec,size=4g -e HOME=/tmp/home \
  -e VIRTUAL_ENV="$VENV" \
  -e MODULAR_CACHE_DIR=/tmp/mcache \
  -e MOJO=mojo \
  -e PATH="$VENV/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  -v "$VENV:$VENV:ro" -v "$PYHOME:$PYHOME:ro" -v "$WT:/work:rw" -w /work \
  localhost/mojo-sandbox:1 bash -c 'mkdir -p /tmp/home; exec "$@"' _ "$@"
