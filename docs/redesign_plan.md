# 재설계 계획 (2026-12-03 확정)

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

## A. 지울 것
| 위치 | 대상 |
|---|---|
| `train.py` | `QBCActorCallback`, `ActorAnchorCallback`, `ActorFreezeCallback`, `collect_policy_warmup`, `warmup_det_count`, `apply_resume_overrides`, rollback, 진척 기반 커리큘럼 콜백, 관련 테스트 |
| 관측 모드 | honest 76D(`privileged_honest`), `--honest-privileged-xy` |
| `distill.py` | critic 증류 전체(`distill_student_critic`, `apply_distilled_critic_to_zip`, `_teacher_q_targets`, `_critic_action_triplet`, `critic_epochs`), 예전 교사 형식 분기 |
| `env.py` | 중간 시작 리셋 5종, bridge, `_settle_pre_grasp_pose`, `_solve_cube_aligned_pose`, 단계별 horizon(`reset_stage`는 `"ready"`만 남김), 비전 고정 상수, pocket 오프셋 |
| `shield.py` / IK | 손목 각도 제한, `PITCH_SEARCH_STEP`, 축소 계수, `MAX_TCP_LEAD_M`, `MIN_MONITOR_CLEARANCE_MM`, `min_wrist_z`, 5관절 해석 IK |
| 설정·스크립트 | L0–L3, `config_polish.yaml`, `run_round.sh` phase2/3. `config_ready.yaml`은 `config.yaml`로 합친다 |
| DR 단계 커리큘럼 | D에서 DR이 대부분 꺼지므로 Phase B/C 구분이 필요 없다. `GatedCurriculum`과 `EntropyFloorCallback`은 삭제 후보이며 B 작업 때 확정한다 |
| 문서 | `project_plan.md`, `pure_rl_10hz_design.md`, `swarm_optimization_plan.md`, `round_improvement_plan.md` → `docs/archive/` |

## B. 수정할 것
### B1. 제어 주기 20 Hz
- 한 스텝은 50 ms(2 ms × 25 substep)이며 week11과 같다.
- 30초 에피소드는 600 step이다.
- 2초 유지는 40 step이다.
- `real_controller`의 tick은 50 ms다.
- 환경 버전 문자열을 새로 붙인다.

### B2. 행동 (week11 구조)
| 성분 | 방식 | 출처 |
|---|---|---|
| x, y, z | `gripperframe` 위치 변화량, 3관절 DLS IK | week11: 8 / 8 / 5 mm, damping 0.015, 45회, 0.12 rad 제한 |
| 손목 굽힘·회전, 집게 | 관절 변화량을 직접 출력 | week11 `max_joint_delta_rad` 0.22 |
| 관절 속도 한계 | 시뮬레이터에도 적용 | week6 `arm_driver` 1.0–2.0 rad/s |
| TCP 범위 | x [0.15, 0.40], y ±0.14, z ≥ 0.008, z 상한 없음(IK 도달 범위) | week11 |
| 관절 범위 | MJCF | 모델 |
| 충돌 방지 | 다음 자세를 시뮬레이터로 접촉 예측해 거부 | 숫자 없음 |
| 준비 자세 | week11 `initial_qpos` | week11 |

### B3. 관측 (새 버전)
- **정규화:** 위치는 week11 작업 영역 기준, 관절은 MJCF 범위 기준이다. `MAX_VEL_NOMINAL`(week6)은 유지한다.
- **삭제:** pitch 칸, `track` 칸.
- **비전 고정 규칙:**
  - 시뮬레이터: 탑 뷰 raycast로 큐브 윗면이 모두 보일 때만 갱신한다.
  - 실물: YOLO `detected`로 판단한다. 90 mm, 200 px, 80 px 기준은 지운다.
- **91D 추가 칸:** 범위는 작업 영역과 행동 크기에서 계산한다. 집게 기준점은 두 손가락 패드의 중간점이다(`moving_fingertip` site + 고정 손가락 geom).
- **유지:** 시간 정규화 30 s(PDF).

### B4. 판정
| 판정 | 기준 |
|---|---|
| 들어 올림 | 두 집게로 잡고, 한 스텝 내내 큐브–바닥 접촉 없음 |
| 밀기 리셋 | 들어 올린 뒤 목표 밖에서 큐브–바닥 접촉 |
| 놓임 | 밑면 네 모서리가 목표 안에 있고 바닥과 닿아 있음 |
| 해제 | 한 스텝 내내 로봇–큐브 접촉 없음 |
| 뒤로 이동 | 탑 뷰에서 큐브가 가려지지 않음 |
| 성공 | 위 조건을 2 s(40 step) 동안 유지 |

`real_controller.py`의 판정도 같이 바꾼다.

### B5. 보상
- **단계 구성:** 새 판정에 맞춰 짜고, 정수 바닥값과 단계 안 균등 분배를 쓰며, 조건 검증 테스트를 둔다.
- **거리 정규화:** 시작 거리, `CUBE_HALF`, 목표 여유, 집게 범위를 쓴다.
- **접근·파지:** 집게 기준점(두 손가락 패드 중간점)과 큐브 중심 사이의 거리를 쓴다. 이는 robosuite, ManiSkill, Meta-World와 같은 방식이다. 잡기 여부는 `both_jaws` 접촉으로 판정한다.
- **비교실험:** 결과 기반(들고 있는 동안 미끄러짐·놓을 때 밀림 감점)을 개선안으로 둔다.

### B6. 실물 코드
- `real_controller.py`
- `real_deploy/hybrid_vision.py`
- `real_deploy/config/real_deploy.yaml`

## C. 그대로 둘 것
- 제공 모델 파일, `gripperframe`, `moving_fingertip`
- `MAX_VEL_NOMINAL`(week6), 시간 30 s
- seed 규칙: seed 0–9는 최종 영상에만 쓴다
- DAgger, `inject_cube_displacement`(진단용)

## D. 출처가 없던 값 → 수업 값으로
| 항목 | 지금 | 결정 |
|---|---|---|
| 큐브 질량·마찰 | ±15% / ±35% | MJCF 값으로 고정한다(질량 0.011 kg, 큐브 마찰 1.10, 작업판 0.90). 랜덤화하지 않는다 |
| 관측 지연 | 0–100 ms | 수업 발행 주기로 계산한다. 비전은 0–50 ms(week7 `/top_cam` 20 Hz), 관절 상태는 0–20 ms(week6 50 Hz). 주기적으로 받는 값은 최대 한 주기만큼 오래될 수 있기 때문이다 |
| 속도 배율 | 0.7–1.0 | week6 `arm_driver` 속도 제한(`max_vel × dt`)을 시뮬레이터에 그대로 적용한다. 배율은 랜덤화하지 않는다 |
| 관절 영점 편향 | ±0.75° | 수업 값이 없어 끈다 |
| 비전 xy 편향·잡음, yaw 편향 | 6 mm, 1.5 mm, 12° | 수업 값이 없어 끈다 |
| 시작 배치 | — | PDF 배치 오차 ±5 mm를 스폰에 적용한다 |
| 집게 강체 정지 `rigid_q5` | 0.05–0.15 rad, 50% | 끈다. Gate 4의 해당 항목도 없앤다 |
| 빈 그립 섭동 | 15%, 12–18 mm | 끈다. Gate 3은 진단용으로만 둔다 |
| Gate 통과 기준 | 93.3%, Δa 0.25 | PDF 점수 구간 10회 중 8회(80%)를 쓴다. 충돌은 0%를 유지한다. 진동은 비교 수치로만 보고한다 |
| 학습 하이퍼파라미터 | 우리 값 | week11 `config.yaml`: lr 3e-4, batch 256, γ 0.99, τ 0.005, `ent_coef` auto_0.1, [128, 128], `train_freq` 1 |
| 총 step, 버퍼 | — | 학습 곡선이 평탄해지면 종료한다(week11 값 60k는 밀기 과제용이라 쓰지 않음) |
| DAgger 설정 | 우리 값 | 수업 값이 없다. 원 논문 기본형을 쓴다(첫 반복 β=1, 이후 β=0, 성능이 더 오르지 않으면 종료) |
| 보상 가중치 | 우리 값 | 규칙으로 정하고, 나중에 실험으로 확정한다 |

**위험:** DR 대부분을 끄므로 sim-to-real 차이가 실물 시험(30점)에서 드러날 수 있다. 실물 결과가 나쁘면 해당 항목만 실측해 다시 켠다.

## E. 작업 순서
1. 지금 변경(깊게 잡기 보상)을 커밋한다.
2. A: 새 브랜치에서 동작을 바꾸지 않고 정리한다. 테스트가 통과해야 한다.
3. B1–B6과 D를 한 번에 바꾸고, 테스트를 새로 쓴다.
4. 교사 학습(`ready` 전용) → 학생 DAgger → DEV 평가(seed 100–129) → 최종 영상(seed 0–9).
5. 비교실험: 집게 거리 보상 vs 결과 기반 보상.
