#!/usr/bin/env bash
# Train from ready, distill a teacher, or evaluate a policy on development seeds.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-/home/yys_server/emb/so101-pick-place-rl/.venv/bin/python}"

case "${1:-}" in
  teacher)
    shift
    exec "$PY" -m pure_rl.train --obs-mode privileged "$@"
    ;;
  distill|phase1)
    shift
    exec "$PY" -m pure_rl.distill "$@"
    ;;
  gates)
    shift
    exec "$PY" -m pure_rl.evaluate --gates 0,1,2,3,4 "$@"
    ;;
  *)
    printf 'Usage: %s {teacher|distill|gates} [options]\n' "$0" >&2
    exit 2
    ;;
esac
