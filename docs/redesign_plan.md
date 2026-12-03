# 재설계 계획 (2026-12-03 확정, 같은 날 `a69eee7` 기준으로 갱신)

실행 방법과 최근 실행 메모는 `docs/NEXT_RUN.md`에 있다.

## 0. 원칙
- **제약은 두 가지뿐이다.**
  - `docs/TERM_PROJECT.pdf`
  - 교수님 답변(`docs/KakaoTalk_261202_001003.jpg`): 행동은 관절 상태를 직접 내거나 EE pose 후 IK로 따라간다. 그리퍼도 정책이 정한다. 커리큘럼과 특권정보 증류는 허용된다.
- 수업이 준 값은 **유지**한다. 출처는 제공 MuJoCo 모델, week5–11 자료, PDF다.
- 우리가 정한 값은 **바꾼다**. 대체 출처는 다음 순서로 찾는다.
  1. 수업 값
  2. 수업 값에서 직접 계산한 값
  3. 시뮬레이터 사실(접촉, 가림)
  4. 위 셋이 모두 없으면 기능을 끈다
- 과제 판정과 보상 경계에는 우리가 정한 물리 기준값을 두지 않는다.
- **앞으로의 변경에서 금지하는 것** (사용자 결정, 2026-12-03)
  - 로봇이 알 수 없는 물리값. 예: 실물에서 잴 수 없는 마찰, 질량, 접촉력 같은 값.
  - 학습에 영향을 주는 사전 계산 값. 예: 미리 풀어 둔 파지 자세, 손으로 고른 오프셋이나 기준 거리.
  - 사전 계산 행동. 예: 스크립트 동작, 미리 계산한 궤적, 데모나 웜업 행동.
  - 새 변경을 넣기 전에 이 세 가지에 걸리는지 먼저 확인한다.

## A. 지울 것 (완료, `4a88010`)
| 위치 | 대상 |
|---|---|
| `train.py` | `QBCActorCallback`, `ActorAnchorCallback`, `ActorFreezeCallback`, `collect_policy_warmup`, `warmup_det_count`, `apply_resume_overrides`, rollback, 진척 기반 커리큘럼 콜백, 관련 테스트 |
| 관측 모드 | honest 76D(`privileged_honest`), `--honest-privileged-xy` |
| `distill.py` | critic 증류 전체(`distill_student_critic`, `apply_distilled_critic_to_zip`, `_teacher_q_targets`, `_critic_action_triplet`, `critic_epochs`), 예전 교사 형식 분기 |
| `env.py` | 손으로 만든 중간 시작 리셋 5종, bridge, `_settle_pre_grasp_pose`, `_solve_cube_aligned_pose`, 단계별 horizon(`reset_stage`는 `"ready"`만 남김), 비전 고정 상수(`UNLATCH_DXY_M`, `READY_UNLATCH_*`), pocket 오프셋(`POCKET_C_OFFSET_M`, `POCKET_A_OFFSET_M`), `train_max_steps*` |
| `shield.py` / IK | `shield.py` 전체(`action.ActionInterface`로 대체), 손목 각도 제한, `PITCH_SEARCH_STEP`, 축소 계수, `MAX_TCP_LEAD_M`, `MIN_MONITOR_CLEARANCE_MM`, `min_wrist_z`, 5관절 해석 IK |
| 판정 상수 | `LIFT_HEIGHT_M`, `LIFT_STREAK_REQUIRED`, `PUSH_RESET_BOTTOM_M`, `RELEASE_GRIP_RAD`, `RELEASE_DIST_M`, `RETREAT_DXY_M` 등 거리 기준값 |
| 커리큘럼 | `GatedCurriculum`, `curriculum.py`, `EntropyFloorCallback`과 그 설정·테스트 |
| DR | `rigid_q5` 증강, 빈 그립 섭동, xy 편향·잡음, yaw 편향, 마찰·질량 배율, 속도 배율, 관절 영점 편향 |
| 설정·스크립트 | L0–L3, `config_polish.yaml`, `run_round.sh` phase2/3. `config_ready.yaml`은 `config.yaml`로 합친다 |
| 문서 | `project_plan.md`, `pure_rl_10hz_design.md`, `swarm_optimization_plan.md`, `round_improvement_plan.md` → `docs/archive/` |

손으로 만든 중간 시작 상태는 지웠다. 정책이 스스로 도달한 상태에서 다시 시작하는 방식(E2)은 이것과 다르다. 미리 계산한 자세가 아니기 때문이다.

## B. 수정할 것
### B1. 제어 주기 20 Hz
- 한 스텝은 50 ms(2 ms × 25 substep)이며 week11과 같다.
- substep 안에서 10 ms마다(week6 `arm_driver` 100 Hz) 명령을 목표 쪽으로 속도 제한만큼 옮긴다.
- 에피소드는 학습과 평가 모두 600 step(30 s)이다.
- 2초 유지는 40 step이다.
- `real_controller`의 tick은 50 ms다.
- 환경 버전: 학생 `pure_rl_6dof_20hz_v3`, 교사 `pure_rl_6dof_20hz_teacher_v5`.

### B2. 행동 (week11 구조, `pure_rl/action.py`)
| 성분 | 방식 | 출처 |
|---|---|---|
| x, y, z | `gripperframe` 위치 변화량, 3관절 DLS IK | week11: 8 / 8 / 5 mm, damping 0.015, 45회, 0.12 rad 제한 |
| IK 재시도 | 오차가 크면 이동량을 1, 0.5, 0.25, 0.125배로 줄여 다시 푼다 | week11 `step()` |
| 손목 굽힘·회전, 집게 | 관절 변화량을 직접 출력 | week11 `max_joint_delta_rad` 0.22 |
| 기준 | 측정 관절과 측정 `gripperframe`에 더한다 | week11 |
| 관절 속도 한계 | 시뮬레이터에도 적용 | week6 `arm_driver` 1.0–2.0 rad/s |
| TCP 범위 | x [0.15, 0.40], y ±0.14, z ≥ 0.008, z 상한 없음(IK 도달 범위) | week11 |
| 관절 범위 | MJCF | 모델 |
| 충돌 방지 | 다음 자세를 시뮬레이터로 접촉 예측해 거부하고 이전 목표를 유지한다. 바닥에 닿는 목표도 거부한다 | 숫자 없음 |
| 준비 자세 | 관절 (0, −0.80, 0.60, 1.20, 0), 그리퍼 0.2 rad. 그리퍼가 판 위 106 mm에서 손끝을 아래로 향한다 | week6 lecture.md FK 예시 관절값, week11 초기 그리퍼 값 |

week11 `initial_qpos`는 밀기 과제용이다. 그 자세에서는 TCP가 큐브 높이에서 출발하고 집게가 위아래로 벌어진다. 이전 실행에서 잡기는 나왔지만 lift는 0%였다. 그래서 준비 자세를 week6 값으로 바꿨다(`a69eee7`).

### B3. 관측
- **크기:** 학생 57D(현재 프레임 + 지난 2 step의 관절·행동), 교사 82D(학생 57D + 특권 25D). 학생 관측은 교사 관측의 앞부분과 정확히 같다.
- **정규화:** 관절은 MJCF 범위, 관절 속도는 week6 `max_vel`, 위치는 week11 작업 영역 기준이다. TCP z 상한은 `top_view` 카메라 높이다.
- **삭제:** pitch 칸, `track` 칸.
- **집게 기준점:** 관측에는 week11 `moving_fingertip` site를 쓴다(week11 강의 3.3). 손으로 정한 pocket 오프셋은 지웠다. 보상의 접근 기준점은 B5에 있다.
- **탑 뷰 가시성:** `top_view` 카메라에서 큐브 윗면 중심과 네 모서리로 광선 5개를 쏜다. 점보다 먼저 큐브가 아닌 geom에 맞으면 가려진 것이다.
- **비전 고정 규칙:**
  - 시뮬레이터: 5점이 모두 보이는 스텝에서만 큐브 관측을 갱신하고, 아니면 마지막 값을 유지한다. 90 mm 기준은 지웠다.
  - 실물: YOLO `detected`로 판단한다. 200 px, 80 px 기준은 지웠다.
- **교사 추가 칸(25D):**
  - 실제 큐브 위치·속도·yaw, 큐브–`moving_fingertip` 벡터
  - 두 집게 접촉, 큐브 밑면 높이
  - 판정 상태(들어 올림, 놓임, 해제, 보임), 유지 진행도
  - 보상 기준값(시작 거리, 들어 올린 순간 거리, 잡은 순간 그리퍼 각도, 들어 올린 순간 `gripperframe` 좌표계의 큐브 위치). 이 값이 있어야 Φ가 교사 관측만으로 정해진다(`bc5e65e`).
- **유지:** 시간 정규화 30 s(PDF).

### B4. 판정 (`pure_rl/judge.py`)
접촉은 한 스텝의 25 substep 동안 모은다.

| 판정 | 기준 |
|---|---|
| 들어 올림 | 두 집게로 잡고, 한 스텝 내내 큐브–바닥 접촉 없음 |
| 밀기 리셋 | 들어 올린 뒤 목표 밖에서 큐브–바닥 접촉 |
| 놓임 | 밑면 네 모서리가 목표 안에 있고 바닥과 닿아 있음 |
| 해제 | 한 스텝 내내 로봇–큐브 접촉 없음 |
| 뒤로 이동 | 탑 뷰 5점이 모두 보임 |
| 성공 | 위 조건을 2 s(40 step) 동안 유지 |
| 실패(에피소드 종료) | 로봇이 바닥이 아닌 장애물(모니터, 프레임, 바구니)에 닿음. 큐브가 week11 큐브 작업 영역 밖이나 판 밖으로 나감 |
| 바닥 접촉 | 학습에서는 종료하지 않고 기록하고 감점한다(B5). 검증과 Gate에서는 충돌로 센다 |

바닥 접촉으로 종료하던 때에는 무작위 행동 40회 중 37회가 0.1–2 mm 바닥 침투로 끝났다. 첫 교사 3개(1.55M step)는 한 번도 들어 올리지 못했다. 그래서 학습 중에는 종료하지 않도록 바꿨다(`24dad52`).

`real_controller.py`, `evaluate`, `gates`도 같은 판정 모듈을 쓴다.

### B5. 보상 (`pure_rl/reward.py`, `REWARD_VERSION` v7)
- **형태:** `r = k·(γΦ' − Φ) ± 100 + 놓은 뒤 밀림 감점 + 바닥 접촉 감점`. γ = 0.99, k = 10(week11 `distance_weight`).
- **종료:** 성공 +100, 실패 −100(week11 `reward_common`). 시간 감점은 없다(week11에 없음). 종료 상태의 Φ는 0이다. 시간 초과는 종료가 아니므로 이어서 bootstrap한다(Ng 1999, Grzes 2017).
- **Φ:** 5단계(접근, 파지, 운반, 해제, 후퇴). Φ = 단계 번호 + 0.5 × (단계 안 항의 평균). 0.5는 PDF 큐브 반변 / 목표 반변(12.5 / 25 mm)이다. Φ는 [0, 4.5] 범위다.

| 단계 | 단계 안 항 (각 0–1) |
|---|---|
| 0 접근 | `approach`: 두 집게 site(고정 집게 `gripperframe`, 움직이는 집게 `moving_fingertip`)의 중점과 큐브 중심의 거리 / 에피소드 시작 때 거리. `align`: 집게 닫힘 축이 큐브 옆면 한 쌍의 법선과 평행한 정도(마주 보는 면 파지, Nguyen 1988) |
| 1 파지 | `squeeze`: 잡은 각도에서 MJCF 닫힘 한계 쪽으로 더 닫은 비율 |
| 2 운반 | `carry`: 큐브 중심–놓을 위치 거리 / 들어 올린 순간 거리. `grip_hold`: 들어 올린 뒤 `gripperframe` 좌표계에서 큐브가 순이동한 거리를 `CUBE_HALF`로 나눈 값의 보수 |
| 3 해제 | `opening`: 잡은 각도부터 MJCF 상한까지 집게 열림 비율 |
| 4 후퇴 | `visibility`: 보이는 점 수 / 5. `hold`: 유지 step / 40 |

- 조건을 잃으면 Φ가 저절로 떨어진다.
- **감점** (k = 10, 길이 단위 PDF `CUBE_HALF`, 다른 상수 없음)
  - 놓은 뒤 밀림: 처음 놓임(`resting_inside`)이 된 스텝부터 에피소드 끝까지, 스텝마다 −k·‖Δxy(큐브)‖ / `CUBE_HALF`. 집게를 열 때 밀거나 후퇴하며 건드린 경우를 함께 잡는다.
  - 바닥 접촉: 스텝마다 −k·(바닥에 닿은 로봇 geom의 수평 미끄러짐 + 가장 깊은 침투) / `CUBE_HALF`. 무작위 행동에서 접촉 스텝당 약 −1.6이다.
  - 예전의 미끄러짐 감점은 운반 단계의 `grip_hold` 항으로 옮겼다. 접촉 떨림은 상쇄되고 순이동만 남는다.
  - 감점 크기는 설정 `reward.outcome_penalty_weight`로 바꿀 수 있다(F의 비교 실험용).
  - 두 감점은 보상 내역에 따로 기록한다.

### B6. 실물 코드
- `real_controller.py`
- `real_deploy/hybrid_vision.py`
- `real_deploy/config/real_deploy.yaml`

## C. 그대로 둘 것
- 제공 모델 파일, `gripperframe`, `moving_fingertip`
- `MAX_VEL_NOMINAL`(week6), 시간 30 s
- seed 규칙: seed 0–9는 최종 영상에만 쓴다
- DAgger, `inject_cube_displacement`(진단에서 쓰는 경우만)

## D. 출처가 없던 값 → 수업 값으로
DR은 관측 지연만 남긴다. 나머지 DR 항목과 커리큘럼(`GatedCurriculum`, `EntropyFloorCallback`)은 끄는 것이 아니라 코드에서 지운다.

| 항목 | 예전 | 결정 |
|---|---|---|
| 큐브 질량·마찰 | ±15% / ±35% | MJCF 값으로 고정한다(질량 0.011 kg, 큐브 마찰 1.10, 작업판 0.90). 랜덤화 코드는 지운다 |
| 관측 지연 | 0–100 ms | 수업 발행 주기로 계산한다. 비전은 0–50 ms(week7 `/top_cam` 20 Hz), 관절 상태는 0–20 ms(week6 50 Hz). 주기적으로 받는 값은 최대 한 주기만큼 오래될 수 있기 때문이다. 유일한 DR이며 항상 켠다 |
| 속도 배율 | 0.7–1.0 | week6 `arm_driver` 속도 제한(`max_vel × dt`)을 시뮬레이터에 그대로 적용한다. 배율 랜덤화는 지운다 |
| 관절 영점 편향 | ±0.75° | 수업 값이 없어 지운다 |
| 비전 xy 편향·잡음, yaw 편향 | 6 mm, 1.5 mm, 12° | 수업 값이 없어 지운다 |
| 시작 배치 | — | PDF 배치 오차 ±5 mm를 스폰에 적용한다 |
| 집게 강체 정지 `rigid_q5` | 0.05–0.15 rad, 50% | 지운다. Gate 4의 해당 항목도 없앤다 |
| 빈 그립 섭동 | 15%, 12–18 mm | 지운다. Gate 3은 진단용으로만 둔다 |
| Gate 통과 기준 | 93.3%, Δa 0.25 | PDF 점수 구간 10회 중 8회(80%)를 쓴다. 충돌은 0%를 유지한다. 진동은 비교 수치로만 보고한다 |
| 학습 하이퍼파라미터 | 우리 값 | week11 `config.yaml` 값. 자세한 값은 E |
| 총 step, 버퍼 | — | E 참고 |
| DAgger 설정 | 우리 값 | 수업 값이 없다. 원 논문 기본형을 쓴다(첫 반복 β=1, 이후 β=0, 성능이 더 오르지 않으면 종료) |
| 보상 가중치 | 우리 값 | B5 규칙으로 시작하고 F의 반복 실험으로 확정한다 |

**위험:** DR 대부분을 지우므로 sim-to-real 차이가 실물 시험(30점)에서 드러날 수 있다. 실물 결과가 나쁘면 해당 항목만 실측해 다시 넣는다.

## E. 학습 계획
### E1. 작업 순서
1. A: 새 브랜치에서 동작을 바꾸지 않고 정리한다(완료).
2. B1–B6과 D를 층별로 바꾸고, 테스트를 새로 쓴다(완료, 테스트 77개).
3. smoke run으로 처리 속도를 잰다(완료, gradient 업데이트가 병목. 이 PC는 약 200 step/s, E4).
4. 교사 학습 + F 1회차 → 학생 DAgger → DEV 평가(seed 100–129) → 최종 영상(seed 0–9). **지금 여기다.**

### E2. 교사
- 교사는 특권 관측(`--obs-mode privileged`, 82D)으로 학습한다.
- 첫 교사 학습은 버리는 시험이 아니라 실제 후보다. 목표에 닿은 seed는 그대로 DAgger 교사로 쓴다. 동시에 새 설계의 go/no-go 확인이다.
- 기본 seed 3개를 돌린다.
- **학습 시작 상태(Go-Explore, Ecoffet 2021, `f634114`):**
  - 학습 worker마다 에피소드가 보상 단계에 처음 들어간 순간의 상태를 저장한다. 저장하는 것은 MuJoCo 적분 상태 전체와 에피소드 기록이다.
  - 학습 리셋은 준비 자세와 저장된 단계 중 하나를 균등하게 고르고, 그 단계의 상태 중 하나를 균등하게 고른다. 사람이 고르거나 미리 계산한 상태는 없다.
  - 검증, Gate, 최종 영상은 항상 준비 자세에서 시작한다.
  - 설정은 `pure_rl/config.yaml`의 `training.visited_state_resets: true`다.

| 항목 | 값 | 근거 |
|---|---|---|
| 총 step | seed당 3,000,000 | 10 Hz `ready` 전용 v2.1은 lift 100%까지 약 900k, 1M에서 성공 0%였다. 20 Hz는 같은 경험에 약 2배 step이 든다 |
| 중간 확인 | 300,000 step에서 잡기와 lift가 나오는지 본다 | 이전 실행에서 잡기는 나왔지만 lift가 나오지 않은 문제를 일찍 확인한다 |
| go/no-go | 1,000,000 step에서 검증 lift < 10%면 그 seed를 멈춘다 | 10 Hz 기록은 400k까지 lift ≈ 0, 500k에서 20%였다. 예전 200k 규칙이었다면 나중에 lift 100%에 닿은 run을 죽였다 |
| 조기 종료 | 검증 성공 100%일 때만 | 사용자 결정. 80%는 조기 종료 기준이 아니라 Gate 통과선(10회 중 8회)이다 |

### E3. 하이퍼파라미터 (week11 `config.yaml`)
| 항목 | 값 |
|---|---|
| lr | 3e-4 |
| batch | 256 |
| γ | 0.99 |
| τ | 0.005 |
| `ent_coef` | auto_0.1 |
| 네트워크 | [128, 128] |
| `train_freq` | 1 |
| `learning_starts` | 5000 |
| UTD | 1. 병렬 env이므로 `gradient_steps` = `n_envs`(week11은 env 1개, env step당 gradient 1회) |
| 버퍼 | 총 step과 같게(week11 비율 60k/60k) |

### E4. 자원 (이 PC 기준, 2026-12-03 측정)
- **사양:** i7-12700(20 스레드), WSL 메모리 7.6 GB, GTX 1660 Ti 6 GB.
- **장치:** CPU, 학습 프로세스의 torch 스레드 4개. [128, 128] 네트워크에서는 GPU가 더 느리다. 실제 학습 구간 속도는 다음과 같았다.

  | 설정 | step/s |
  |---|---|
  | CPU, torch 스레드 4 | 204 |
  | CPU, torch 스레드 6 / 8 / 1 | 196 / 189 / 170 |
  | GPU, env 16 / 12 / 8 | 130 / 125 / 120 |

- **env:** run당 `n_envs` 12개. gradient 업데이트가 병목이라 env 수는 속도에 거의 영향이 없다.
- **동시 run:** 1개. 3M 버퍼가 약 2.1 GB라서 2개를 동시에 돌리면 메모리가 넘친다. 교사 seed는 하나씩 차례로 돌린다(`teacher_runs` 1). 교사 하나를 3M step까지 학습하는 데 약 4.7시간이 걸린다(학습 약 4.1시간, 검증 30회 약 35분).
- **검증 worker:** run당 2개(`eval_workers` 2). worker 하나가 약 650 MB를 쓴다. 검증 한 번(DEV 30 seed × 2조건)에 약 70초가 걸린다.
- **최대 메모리 추정:** env 8개와 검증 worker 2개로 검증까지 돈 측정이 OS 포함 3.1 GB였다. 여기에 3M 버퍼 2.1 GB와 env 4개분 0.6 GB를 더하면 약 5.8 GB다.
- **메모리 절약 (동작은 같음):**
  - env는 MJCF를 매번 컴파일하지 않고, 한 번 컴파일한 바이너리(`outputs/model_cache/`)를 읽는다(`pure_rl/model_cache.py`). env 프로세스 메모리가 534 MB에서 156 MB로 줄었다. 같은 seed와 행동으로 돌린 결과는 비트 단위로 같다.
  - 학습 env worker는 fork로 만든다. torch를 다시 import하지 않으므로 worker 하나가 650 MB에서 140 MB로 줄었다.
- **독립 평가와 DAgger:** 독립 평가 worker 6개(`evaluation.eval_workers`). DAgger는 rollout worker 4개와 평가 worker 2개다(`distill.n_envs`, `distill.eval_workers`).
- 검증은 100,000 step마다 DEV seed 100–129에서 두 조건(clean, latency DR)으로 한다.
- 동시 run이 여러 개면 검증 시작을 엇갈리게 둔다(`--val-offset`). N개 중 i번째 run은 (i+1)·interval/N 에서 검증한다. 이 PC는 run이 1개라 offset은 interval(100,000 step)이다.
- seed: 학습 ≥ 20000, 검증 DEV 100–129, 최종 영상 0–9.
- 학습 seed는 `n_envs`(12) 간격으로 준다(예: 20000, 20012, 20024). 20000과 20001처럼 붙여 주면 env seed가 겹친다.
- 이전 서버(CPU 128 코어, RAM 755 GB, RTX A6000)에서는 run당 env 24개와 검증 worker 4개로 약 5개를 동시에 돌렸다.

## F. 파라미터 반복 실험
- 가중치와 하이퍼파라미터는 한 번 정하고 끝내지 않는다. 여러 번 시도한다.
- 1회차는 기본 seed 3개와 함께 돌린다. 가장 불확실한 값만 한 번에 하나씩 바꾼다. 각 변형은 seed 2개 이상이다.
- 변형 설정은 기본 설정과 바꾼 값 하나만 달라야 한다.

| 변형 | 기본 | 비교 | 설정 |
|---|---|---|---|
| 보상 배율 k | 10(week11) | 예: 5, 20 | — |
| 결과 기반 감점 크기 k | 10(week11) | 5, 20 | `pure_rl/sweeps/pen5.yaml`(k = 5) |
| `ent_coef` 초기값 | auto_0.1 | auto_0.2(예전 사용값) | — |
| UTD | 1 | 0.5 | — |

- 정확한 변형 목록은 smoke run으로 처리 속도를 잰 뒤 확정한다.
- 비교 시점: 1M과 마지막.
- 비교 지표: 검증 lift·성공률, 첫 성공 step, 잡은 깊이, 놓을 때 큐브 변위, 바닥 접촉 비율.
- 개선 폭이 seed 간 차이보다 클 때만 채택한다.
- 결과는 이 문서에 표로 남긴다. 이 실험은 PDF "비교실험"(10점)으로도 쓴다.

| 회차 | 변형 | seed | 1M lift / 성공 | 최종 lift / 성공 | 첫 성공 step | 잡은 깊이 | 놓을 때 변위 | 채택 |
|---|---|---|---|---|---|---|---|---|
| 1 | — | — | — | — | — | — | — | — |

### 지금까지의 실행 기록 (F 표에 넣기 전 설계 확인용)
| 시점 | 설계 | 관찰 | 이어진 변경 |
|---|---|---|---|
| 첫 교사 3개, 1.55M step | 바닥 접촉 시 종료 | 한 번도 들어 올리지 못함. 무작위 행동 40회 중 37회가 바닥 침투로 종료 | 바닥 접촉은 기록과 감점만 한다(`24dad52`, `99b32b3`) |
| 바닥 감점 도입 후 | week11 준비 자세 | 검증 바닥 접촉 50–90% → 7–33%. 잡기는 나왔지만 lift 0% | week6 준비 자세, 집게 중점 접근, 옆면 정렬 항(`a69eee7`) |

## G. 역할 분담
| 담당 | 일 |
|---|---|
| Codex (gpt-6.2-sol, reasoning high, `codex exec --yolo`) | 저장소 수정, 터미널 작업 |
| Claude Opus (medium) | 작업 문서와 제출물(계획, README, 보고서 초안) |
| Claude 메인 세션 | 조율, 검토, 검증, 사용자 보고 |
