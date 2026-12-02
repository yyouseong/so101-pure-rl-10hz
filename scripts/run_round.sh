#!/usr/bin/env bash
# One improvement round, phase by phase (each phase launches its runs in parallel and waits).
#
#   scripts/run_round.sh teacher R               # 91D privileged ready-start teachers (L4 -> L6), 2 seeds
#   scripts/run_round.sh phase0                  # re-evaluate the current best students (Gate 0-4)
#   scripts/run_round.sh phase1 R                # DAgger: 4 variants x 2 seeds (CPU-bound, 8 parallel)
#   scripts/run_round.sh gates  RUN [RUN ...]    # Gate 0-4 of policy_best.zip of the given runs (2 parallel)
#
# Flow: teacher -> phase1 (DAgger students from $TEACHER) -> gates. Override the teacher with
# TEACHER=outputs/<run>/policy_best.zip. Every run name is prefixed with the round (rN_).
# Evaluation uses DEV seeds 100..129 only; sealed Seed 0..9 are never touched here.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-/home/yys_server/emb/so101-pick-place-rl/.venv/bin/python}"
CFG="pure_rl/config.yaml"
TEACHER="${TEACHER:-outputs/planb_teacher_91d_polish/policy_final.zip}"
OUT="outputs"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

launch() {  # launch NAME CMD... -> background, log to outputs/NAME.log
  local name="$1"; shift
  if [[ -e "$OUT/$name" ]]; then log "skip $name (exists)"; return 0; fi
  log "start $name"
  "$@" > "$OUT/$name.log" 2>&1 &
}

teacher() {  # teacher NAME SEED EXTRA...
  local name="$1" seed="$2"; shift 2
  launch "$name" "$PY" -m pure_rl.train --config "$CFG" --run-name "$name" --obs-mode privileged \
    --steps 1000000 --n-envs 48 --eval-workers 15 --no-early-stop --seed "$seed" "$@"
}

dagger() {  # dagger NAME SEED EXTRA...
  local name="$1" seed="$2"; shift 2
  launch "$name" "$PY" -m pure_rl.distill --teacher "$TEACHER" --config "$CFG" --run-name "$name" \
    --iterations 12 --episodes-per-iter 200 --epochs-per-iter 40 --batch-size 512 --lr 3e-4 \
    --beta-start 0.9 --beta-end 0.2 --keep-failed-steps 100 --dr-mode polish_mix \
    --n-envs 24 --eval-workers 8 --net-arch 512,512 --max-steps 200 --max-dataset 600000 \
    --collision-weight 4 --seed "$seed" "$@"
}

gates() {  # gates RUN... (2 at a time; EGL loopback inside a process is sequential)
  local n=0
  for run in "$@"; do
    # Keep the previous results: evaluate.py overwrites evaluation_final/ in place.
    if [[ -d "$OUT/$run/evaluation_final" && ! -e "$OUT/$run/evaluation_final.prev" ]]; then
      cp -a "$OUT/$run/evaluation_final" "$OUT/$run/evaluation_final.prev"
    fi
    log "gates $run"
    "$PY" -m pure_rl.evaluate --run "$run" --model best --gates 0,1,2,3,4 --eval-workers 16 \
      > "$OUT/$run.gates.log" 2>&1 &
    n=$((n + 1))
    if (( n % 2 == 0 )); then wait; fi
  done
  wait
}

phase="${1:-}"; shift || true
case "$phase" in
  teacher)
    R="$1"
    # train.py rewrites outputs/latest_run.txt at the end of every run: restore it afterwards.
    saved="$(cat "$OUT/latest_run.txt" 2>/dev/null || true)"
    for seed in 42 43; do
      teacher "r${R}_teacher_91d_s${seed}" "$seed"
    done
    wait
    [[ -n "$saved" ]] && printf '%s' "$saved" > "$OUT/latest_run.txt"
    ;;
  phase0)
    gates student_66d_dagger_v2 student_66d_512_dagger_v1
    ;;
  phase1)
    R="$1"
    [[ -f "$TEACHER" ]] || { echo "missing teacher $TEACHER" >&2; exit 2; }
    for seed in 42 43; do
      dagger "r${R}_dag_A_s${seed}" "$seed"
      dagger "r${R}_dag_B_s${seed}" "$seed" --lift-weight 3
      dagger "r${R}_dag_C_s${seed}" "$seed" --smooth-coef 0.5 --phase-c-latency-ms 40,100
      dagger "r${R}_dag_D_s${seed}" "$seed" --lift-weight 3 --smooth-coef 0.5 --phase-c-latency-ms 40,100
    done
    wait
    ;;
  gates)
    gates "$@"
    ;;
  *)
    sed -n '2,11p' "$0"; exit 1
    ;;
esac
log "done: $phase"
