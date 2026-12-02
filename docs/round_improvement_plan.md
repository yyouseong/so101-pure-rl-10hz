# 라운드 기반 개선 계획서 (DAgger 개선 → 학생 RL 미세조정 → Gate 평가 반복)

> **목적**: 현재 최고 성능 66D 학생 정책이 Gate 2~4를 통과하지 못하는 원인을 단계별로 해소하기 위해, **병렬 실행되는 라운드(Phase 0~3)**를 정해진 종료 조건까지 반복한다.
> 실행 스크립트: [`scripts/run_round.sh`](../scripts/run_round.sh) · 상위 계획: [swarm_optimization_plan.md](swarm_optimization_plan.md)

---

## 1. 출발점 (2026-12-02 기준)

### 1.1 현재 모델 상태 (DEV seed 100~129, 각 30 에피소드)

| 모델 | Clean 성공 / 충돌 | Std 성공 / 충돌 | Hard 성공 | 50 ms loopback 성공 / 충돌 | Gate 3 |
|---|---|---|---|---|---|
| 교사 `planb_teacher_91d_polish` (91D, 정답 xy) | 100% / 0% | 100% / 0% | 73% | — | — |
| 학생 `student_66d_512_dagger_v1` (best, iter 10) | 86.7% / 3.3% | 90% / 6.7% | 23% | 53% / 53% | 1/9 |
| 학생 `student_66d_dagger_v2` (best) | 80% / 0% | 83% / 0% | 23% | 60% / 27% | 0/9 |
| 교사 `honest_teacher_91d_gentle` (91D, xy 마스킹) | 60% / 0% | 63% / 3.3% | 3% | — | — |

- 학생 모델은 모두 Gate 0·1만 통과하고 Gate 2·3·4는 실패한다.
- 정답 xy를 가린 교사(honest)는 학생이 따라 하기 쉬운 대신 교사 성능 자체가 크게 떨어진다.

### 1.2 확인된 병목

1. **학생이 교사를 끝까지 따라가지 못한다.** clean·std 실패 중 가장 많은 것은 "잡은 뒤 유효 인양 실패"와 "인양 후 놓기 전 실패"다.
2. **끌어서 넣기(drag-in).** 큐브를 들지 않고 바닥에서 끌어 목표 안에 넣는 실패다. 판정 규칙상 유효 인양(2스텝)이 없으면 Hold가 시작되지 않아 30초 시간 초과로 끝난다. **학생에게서만 나타나고 교사 8개 run에서는 0건**이다. 지연·강체(rigid-q5) 조건에서 늘어난다(dagger_v2 rigid-q5: 실패 7건 중 3건).
3. **학생 RL 미세조정 붕괴.** 지금까지 6회 시도(`polish_v1~v3`, `ramp_v1`, `anchor_v1`, `joint_polish_v1`)가 모두 붕괴했다.
   - 원인: actor 고정을 풀면 Adam 상태가 비어 있어 첫 업데이트들이 부호 기반(sign-SGD)처럼 크게 움직이고, 학생 행동 분포 밖에서 틀린 critic의 dQ/da가 행동을 한 방향으로 일관되게 민다.
   - gradient 12회 만에 행동이 평균 0.065 이동하고, 성공률이 80%에서 10%로 떨어지는 것을 재현했다.
   - BC를 별도 optimizer로 당기는 기존 anchor로는 막지 못한다.
4. **지연·부드러움(Gate 4).** 학생 RMS(Δa)가 0.27~0.38로 기준(< 0.25)을 넘고, 50·80 ms loopback에서 충돌이 크다.
5. **평가 기록 혼선.** gate 없이 다시 평가하면 예전 `gates.json`이 그대로 남아, 같은 폴더 안에서 파일마다 다른 policy를 평가한 상태가 된다.

---

## 2. 불변 제약 (모든 단계 공통)

- `models/`, `models_pick_place/` 수정 금지.
- **Seed 0~9 봉인**: 개발·선정·중간 평가는 DEV seed 100~129만 사용한다. Gate 5(봉인 평가)는 최종 1회, 사용자 승인 후에만 실행한다.
- 순수 10 Hz RL만 허용한다. 스크립트 제어나 Residual 제어는 금지한다.
- 최종 산출물은 평범한 SB3 `SAC("MlpPolicy")` `.zip`이며, 66D 관측, `SAC.load(..., device="cpu")`, `custom_objects=None`으로 로드되어야 한다.
- `environment_version = "pure_rl_6dof_10hz_obs66_v1"`과 66D 관측 분포는 변경하지 않는다.
- 성공·충돌 판정과 Gate 2 기준은 변경하지 않는다. 이번에 추가한 평가 항목은 **로그 전용**이다.

---

## 3. 이번에 추가한 기능 (기본값은 모두 기존 동작과 동일)

| 대상 | 옵션 / 기능 | 목적 |
|---|---|---|
| `evaluate.py` | `evaluation_meta.json`: 결과 파일별로 평가한 policy 경로·크기·시각, best/final 구분, seed 범위 기록 | 평가 기록 혼선 제거 |
| `evaluate.py` | `failure_category` 열: success / collision / no_grasp / **drag_in** / grasp_no_lift / lift_no_release / release_no_hold | 실패 유형 자동 집계 (판정에는 쓰지 않음) |
| `distill.py` | `--lift-weight W` | 잡기→인양 구간(stage ≥ 1, 아직 인양 전) 데이터를 W배로 샘플링 |
| `distill.py` | `--smooth-coef C` | 같은 에피소드의 연속 스텝에 대해 `C · mean((a_{t+1} − a_t)^2)` 페널티 (Gate 4 RMS(Δa) 대응) |
| `distill.py` | `--collision-weight W` | best iteration 선택 점수에서 충돌 가중치 (기본 2.0 = 기존 점수) |
| `distill.py` | `--phase-c-latency-ms LO,HI` | Phase C rollout의 지연 범위 지정 |
| `train.py` | `--qbc-alpha α` (`QBCActorCallback`) | TD3+BC 방식: SB3 actor 업데이트는 끄고 `−α·Q/mean|Q| + MSE(a, a_start)` 단일 loss로 actor를 업데이트 |
| `train.py` | `--rollback-drop D`, `--max-rollbacks N` | 시작 policy를 기준으로 검증하고, 평균 성공률이 최고치보다 D 넘게 떨어지면 마지막 정상 가중치로 복원 |
| `train.py` | `--max-freeze-steps`, `--plateau-tol`, `--anchor-floor` | critic Q가 안정된 뒤 actor 고정 해제, anchor 하한 유지 (보조 옵션) |

**QBC 사전 시험 결과** (dagger_v2 best에서 시작, 검증 seed 10개):
- α ≥ 1: 즉시 붕괴
- α = 0.3: 3k step 안에 붕괴
- α = 0.1: 약 9k step 동안 시작 성능을 유지하다가 서서히 하락 (자동 되돌리기 작동)

즉 **붕괴를 늦추는 데는 성공했지만 성능 향상은 아직 확인되지 않았다.** Phase 2는 성공이 불확실한 단계이며, Phase 1(DAgger)이 주력이다.

---

## 4. 라운드 구조와 종료 조건

```
[라운드 n]
  Phase 1 (DAgger 4변형 × seed 2개) → 상위 2개 Gate 0–4 평가
  → Phase 2 (QBC α 2가지 × seed 2개, Phase 1 최고 학생에서 시작) → 상위 2개 Gate 0–4 평가
        ↓
  실패 유형 분해 (evaluation_meta.json의 failure_categories, 실패 seed별)
        ↓
  ├─ Gate 0–4 모두 통과 → 종료 (사용자 승인 후 Gate 5 봉인 평가 1회)
  ├─ 이전 라운드보다 개선 → 가장 큰 실패 유형을 겨냥해 설정 수정 → 라운드 n+1
  ├─ 2라운드 연속 개선 없음 → Phase 3 (교사 개선)으로 방향 전환
  └─ 최대 4라운드 도달 → 중단하고 원인·다음 방향 보고
```

- **개선의 정의**: clean+std 합산 60 에피소드 성공률이 **5%p 이상 상승**하거나 충돌률이 감소한 경우. 반드시 **seed 2개 모두**에서 확인한다.
- 30 에피소드 평가는 오차가 약 ±9%p이므로, 단일 seed·단일 모드 비교로는 결론을 내리지 않는다.

---

## 5. 단계별 실행 명세

### Phase 0 — 기준선 확정 (1회)
```bash
scripts/run_round.sh phase0
```
- `student_66d_dagger_v2`와 `student_66d_512_dagger_v1`의 **best**를 Gate 0–4로 다시 평가한다(2개 동시).
- 기존 `evaluation_final/`은 `evaluation_final.prev/`로 보존한 뒤 덮어쓴다.

### Phase 1 — DAgger 개선
```bash
scripts/run_round.sh phase1 <N>            # r<N>_dag_{A,B,C,D}_s{42,43}, 8개 동시
scripts/run_round.sh gates <상위 2개 run>
```
공통 설정: 교사 `planb_teacher_91d_polish/policy_final.zip`, 512×512, 12 iteration, iteration당 200 에피소드, β 0.9→**0.2**, keep_failed 100, `polish_mix`, `--collision-weight 4`

| 변형 | 추가 옵션 | 겨냥하는 문제 |
|---|---|---|
| A | (공통만) | β 하한 / 충돌 가중 선택 효과 단독 확인 |
| B | `--lift-weight 3` | 잡기→인양 실패, 끌어서 넣기 |
| C | `--smooth-coef 0.5 --phase-c-latency-ms 40,100` | Gate 4 RMS(Δa), 지연 충돌 |
| D | B + C | 결합 효과 |

**목표**: clean·std 성공 90% 이상, 충돌 0%, 50 ms loopback 충돌 10% 이하.

### Phase 2 — 학생 RL 미세조정 (QBC)
```bash
scripts/run_round.sh phase2 <N> <Phase 1 최고 run>   # r<N>_qbc_a{005,010}_s{1,2}, 4개 동시
scripts/run_round.sh gates <상위 2개 run>
```
- 150k step, L6(Phase C DR)에서 시작
- 시작 policy의 transition 20k로 buffer 예열
- 처음 30k step은 critic만 학습(`--qbc-start 30000`)
- α ∈ {0.05, 0.10}, actor lr 3e-5, 업데이트 8회/step
- 자동 되돌리기: `--rollback-drop 0.10`, `--max-rollbacks 3`

**먼저 확인할 것**: QBC 시작 후 검증 성공률이 시작점 대비 10%p 이내로 유지되는지. 실패하면 α를 0.03 이하로 낮추거나 Phase 2를 건너뛰고 Phase 1/3에 집중한다.

### Phase 3 — 교사 개선 (2라운드 연속 정체 시에만, 미구현)
- **인양 높이 여유 보상**: `LIFT_HEIGHT_M` 이상으로 충분히 드는 데 보너스를 준다. 교사가 넉넉하게 들면 학생이 조금 덜 따라 해도 인양 판정을 통과한다(끌어서 넣기 대응).
- **정답 정보 점진 제거**: 정답 xy 대신 카메라 추정값을 넣는 확률 p를 0→1로 올리는 curriculum. 정답을 다 보거나 다 가리는 두 극단의 중간 지점을 찾는다.
- 바뀐 교사로 Phase 1부터 다시 수행한다. `run_round.sh phase3`는 현재 미구현 안내만 출력한다.

### Phase 4 — Gate 3 복구 분석 (병행)
- 잡은 뒤 15 mm 변위가 66D 관측(래칭된 xy, 접촉 없는 그리퍼 상태, 이력 13D×2)으로 감지 가능한지 먼저 분석한다.
- 감지할 수 없다면 Phase 3의 교사 쪽 대응으로 넘긴다.

---

## 6. 병렬 배치와 예상 소요 시간

- **DAgger는 CPU 중심 작업**이라 8개를 동시에 실행한다.
- **SAC/QBC는 GPU 중심 작업**이라 4개까지 동시에 실행한다. 공용 서버에서 GPU 경합이 있으면 3개로 줄인다.
- run 하나의 설정(`n_envs`, `gradient_steps`)은 바꾸지 않는다. 환경 수를 늘리면 UTD가 바뀌어 학습 동작 자체가 달라지므로, **변형 설정과 seed를 동시에 돌리는 방식**으로 자원을 활용한다.

| 단계 | 구성 | 예상 시간 |
|---|---|---|
| Phase 0 | Gate 0–4 × 2 | 약 8분 (1회) |
| Phase 1 | DAgger 8개 동시 | 15–18분 |
| Gate 평가 | 상위 2개 | 약 8분 |
| Phase 2 | QBC 4개 동시, 150k step | 35–40분 |
| Gate 평가 | 상위 2개 | 약 8분 |
| **라운드 1회** | | **약 75–85분** |
| **전체** | 2–3라운드 (최대 4) | **약 2.5–4시간 (최대 약 5.5시간)** |

- Phase 3이 필요해지면 교사 코드 작업과 학습으로 약 1시간 이상이 추가된다.
- 실행 중에는 `nvidia-smi`와 `uptime`으로 사용량을 기록하고, 예상과 다르면 동시 실행 수를 조정한다.

---

## 7. 산출물과 보고

- 라운드마다: 각 run의 `metrics.json`, `distill_history.csv` / `evaluations/history.csv`, Gate 결과 `evaluation_final/{gates.json, evaluation_meta.json}`
- 라운드 종료 보고: Gate 0–4 결과표(이전 라운드 대비), 실패 유형 분해, 다음 라운드 수정 내용과 근거
- 최종: 선정된 `policy_best.zip`, Gate 0–4 전 항목 결과, Gate 5 실행 준비 여부 (실행은 사용자 승인 후)
