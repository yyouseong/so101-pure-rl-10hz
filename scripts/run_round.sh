#!/usr/bin/env bash
# Train from ready, distill a teacher, or evaluate a policy on development seeds.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-/home/yys_server/emb/so101-pick-place-rl/.venv/bin/python}"

train_teachers() {
  local -a seeds=() options=() pids=() defaults=()
  local prefix config="" manual_offset="" n_envs="" i offset pid status=0
  prefix="teacher_$(date +%Y%m%d_%H%M%S)"
  while (( $# )); do
    case "$1" in
      --seed|--run-name|--config|--val-offset|--n-envs)
        if (( $# < 2 )); then
          printf '%s requires an argument\n' "$1" >&2
          return 2
        fi
        case "$1" in
          --seed) seeds+=("$2") ;;
          --run-name) prefix="$2" ;;
          --config) config="$2"; options+=("$1" "$2") ;;
          --n-envs) n_envs="$2"; options+=("$1" "$2") ;;
          --val-offset) manual_offset="$2" ;;
        esac
        shift 2
        ;;
      --seed=*|--run-name=*|--config=*|--val-offset=*|--n-envs=*)
        set -- "${1%%=*}" "${1#*=}" "${@:2}"
        ;;
      -h|--help)
        printf 'Teacher launches the configured number of runs, or one run per repeated --seed. --run-name sets the group prefix.\n'
        exec "$PY" -m pure_rl.train --help
        ;;
      *) options+=("$1"); shift ;;
    esac
  done

  local settings
  settings="$("$PY" -c 'import sys; from pure_rl.env import load_config
training = load_config(sys.argv[1] or None)["training"]
workers = int(sys.argv[2] or training["n_envs"])
if workers <= 0:
    sys.exit("--n-envs must be positive")
# SAC seeds the vector environments consecutively, so each run gets a disjoint block.
seeds = (training["seed"] + i * workers for i in range(training.get("teacher_runs", 1)))
print(training["validation_interval"], *seeds)' "$config" "$n_envs")"
  read -ra defaults <<< "$settings"
  if (( ${#seeds[@]} == 0 )); then
    seeds=("${defaults[@]:1}")
  fi
  if (( ${#seeds[@]} == 1 )); then
    exec "$PY" -m pure_rl.train "${options[@]}" --obs-mode privileged \
      --seed "${seeds[0]}" --run-name "$prefix" --val-offset "${manual_offset:-${defaults[0]}}"
  fi
  if [[ -n "$manual_offset" ]]; then
    printf 'Multiple teacher runs calculate their own --val-offset values\n' >&2
    return 2
  fi

  for i in "${!seeds[@]}"; do
    offset=$(( (i + 1) * defaults[0] / ${#seeds[@]} ))
    "$PY" -m pure_rl.train "${options[@]}" --obs-mode privileged \
      --seed "${seeds[i]}" --run-name "${prefix}_s${seeds[i]}" --val-offset "$offset" &
    pids+=("$!")
  done
  trap 'kill "${pids[@]}" 2>/dev/null || true; wait; exit 130' INT
  trap 'kill "${pids[@]}" 2>/dev/null || true; wait; exit 143' TERM
  for pid in "${pids[@]}"; do
    wait "$pid" || status=$?
  done
  return "$status"
}

case "${1:-}" in
  teacher)
    shift
    train_teachers "$@"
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
