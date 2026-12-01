# 100% 순수 연속 RL (10 Hz 6-DOF Pick-and-Place) 설계서 — Week 11 표준 SAC 기준

> **목표**: [docs/week11/lecture.md](week11/lecture.md) · [docs/week11/practice.md](week11/practice.md)와 **완전히 동일한 표준 Stable-Baselines3 `SAC("MlpPolicy", ...)` 학습 구조·API·실행 절차**를 따르면서, 추론 시 하드코딩된 4단계 상태머신·사전 물리 오프셋·스크립트 재파지를 **0%**로 제거하고 [TERM_PROJECT.pdf](TERM_PROJECT.pdf) Advanced 6-DOF Pick-and-Place 과제에서 **데모·BC·커스텀 SAC 없이 시뮬 95~100% · 실물 STS3215 무진동 안정 수행**을 달성하는 아키텍처 및 실행 명세서.

---

## 1. 설계 철학 및 Week 11 기준 구조 비교

### 1.1 핵심 전환 요약 (왜 Week 11 표준 `SAC("MlpPolicy")`인가?)
- **알고리즘·API 단순화 및 진정성 100% 확보**: 데모 파일(`*.npz`), BC 사전학습, Critic Warmup, Q-Filtered BC, 커스텀 `DemoMixAsymLayerNormSAC`, 커스텀 `AsymmetricLayerNormSACPolicy`를 **모두 제거**하고, 수업 11주차와 100% 동일한 `from stable_baselines3 import SAC` + `"MlpPolicy"` + `model.learn()` + `model.save()` + `SAC.load(..., device="cpu")` + `model.predict(..., deterministic=True)` 5대 표준 API만 사용합니다.
- **성능 극대화 전략 (알고리즘 무수정, 환경·설정 측 해결)**: 표준 `SAC("MlpPolicy")`로 6-DOF Pick-and-Place의 탐색 절벽을 돌파하기 위해 다음 4가지 환경 측 장치를 결합합니다.
  1. **6-DOF Δ-Pose + 공용 6단계 `SafetyShield` (`pure_rl/shield.py`)**: IK 불가·관절 과속·모니터 충돌을 물리 안전 방패로 차단(과제 로직 0%).
  2. **100% 실물 센서 단일 1D `66D` 정규화 관측 (`pure_rl/observation.py`)**: 현재 프레임 40D + 2-Step 히스토리 26D(복제 패딩)로 속도·지연·래칭·접촉 변화를 1D `Box` 벡터 하나로 표현 → `MlpPolicy` 직결, `custom_objects` 0개.
  3. **6단계 단조 잠재함수 차분 밀집 보상 (`pure_rl/reward.py`)**: Week 11의 `(reward, terms)` 분해 반환과 `config.yaml` 가중치 구조를 유지하면서 $\Phi(s) \in [0, 6]$ + 1회 마일스톤 + 품질 + 안전 + CAPS 평활화로 매 스텝 명확한 학습 신호 제공.
  4. **환경 내장 Mixed-Stage Reverse Reset 커리큘럼 + 점진적 DR 램프업**: `CurriculumCallback`이 표준 `model.learn()` 1회 호출 안에서 시작 스테이지 비율과 DR 강도를 연속 조절(평가 환경은 항상 100% 정상 `ready` 비접촉 리셋 고정).
- **병렬 GPU 고속 학습 + CPU 100% 호환 배포**: 학습은 `--device auto`와 병렬 환경(`SubprocVecEnv`)으로 빠르게 수행하고, 저장된 표준 SB3 `.zip` 정책은 `custom_objects` 없이 어느 CPU 환경에서도 `SAC.load(..., env=env, device="cpu")`로 즉시 로드·평가·시각화합니다. (`--n-envs 1 --device cpu --threads 1` 옵션으로 단일 CPU 학습도 동일 명령으로 호환)

### 1.2 구조 비교표

| 항목 | Week 11 기준 (`week11_sac/`) | 기존 4-Step 스킬 RL (이전 방식) | **신규 Week 11 기준 100% 순수 연속 RL (`pure_rl/`)** |
|---|---|---|---|
| **알고리즘 / 정책** | 표준 SB3 `SAC("MlpPolicy")` | 커스텀 `AsymmetricLayerNormSACPolicy` | **표준 SB3 `SAC("MlpPolicy")`** (`custom_objects` 0개) |
| **데모 / BC / 스크립트** | 없음 (0개) | 4단계 물리 Prior 80~90% + RL 잔차 | **없음 (데모 0개, BC 0%, 하드코딩 시퀀스 0%)** |
| **`ZeroAction (a = 0)`** | 0.0% | Clean 100% (Prior 의존) | **0.0% (제자리 정지 — RL 필수성 100% 입증)** |
| **Observation Space** | `Box(-inf, inf, (15,), float32)` | `Dict(actor=24D, critic=33D)` | **단일 1D `Box(-1.0, 1.0, (66,), float32)`** (100% 실물 센서) |
| **Action Space** | `Box(-1, 1, (3,))` (20 Hz XYZ) | 4-Step 6D 잔차 파라미터 | **`Box(-1, 1, (6,))` (10 Hz 6D Δ-Pose + Δgrip)** |
| **설정·산출물 체계** | `config.yaml`, `outputs/<run>/` | CLI 인자 분산 | **Week 11 동일 `config.yaml` + `outputs/<run>/` + `latest_run.txt`** |
| **학습·검증 흐름** | `inspect` → `smoke` → `baseline` → `evaluate` → `visualize` | 커스텀 3-Stage 수동 전환 | **Week 11 `practice.md` 1:1 동일 5단계 흐름** |
| **탐색 돌파 전략** | 고정 배치 거리 비용 | 좁은 Prior 주변 탐색 | **환경 내장 Mixed-Stage Reverse Reset + $\Phi \in [0,6]$ 잠재함수** |
| **학습 / 평가 장치** | CPU 단일 / CPU 평가 | 병렬 GPU / CPU 포터블 | **학습 `--device auto` 병렬 / 평가·배포 CPU `SAC.load` 100% 호환** |

---

## 2. 규정 준수 및 무결성 제약 (`TERM_PROJECT.pdf` 엄격 반영)

1. **제공 모델 무수정**:
   - `models/`(Week 11 기본 푸시 씬) 및 `models_pick_place/`(Pick-and-Place용 `robot.xml`, `physicai_arm.xml`, `pick_place_scene.xml`, `assets/`)의 원본 XML·메쉬·물리 파라미터(`forcerange ±3.35 N·m`, `kp=998.22`, `kv=2.731`, 기본 solver/friction/mass) **절대 수정 금지** (학습 DR에서만 메모리상 마찰·질량 임시 섭동, 평가 Clean은 100% 명목값).
2. **좌표·스폰·목표·시간 규정 고정**:
   - 큐브 `25 × 25 × 25 mm` (`CUBE_HALF = 0.0125 m`), `SURFACE_Z = -0.0048495945 m`, 초기 중심 높이 `CUBE_CENTER_Z = SURFACE_Z + CUBE_HALF + 0.0005 m`.
   - 스폰 `X ∈ [0.270, 0.330] m`, `Y ∈ [-0.060, 0.060] m`, `yaw ∈ [-π, π]` (독립 `self._rng = np.random.default_rng(seed)`로 DR RNG와 완전 분리).
   - 목표 `(0.390, 0.000) m` 중심 `50 × 50 mm` (`TARGET_HALF = 0.025 m`).
   - 정상 시작(`ready`): 빈 그리퍼 비접촉 `(0.23, 0.0, 0.14)`, `pitch = 55°`, `q4 = 0.0 rad`, `grip = 0.50 rad`. 영점 오차 DR(`joint_zero_bias`) 활성 시 `qpos_init = clip(q_ready + joint_zero_bias, lo, hi)`, `ctrl_init = qpos_init`으로 초기화해 시작 시 `q_meas == q_ready` 유지 및 1스텝 점프 방지. 리셋 후 `assert not contacts["robot_cube"]` 검사, 0.1 s(50 substeps) 안정화 후 `data.time = 0.0` 초기화.
   - 시간 상한: 물리 시간 `30.0 s` (`max_steps = 300`, `frame_skip = 50`, `dt_physics = 0.002 s`).
3. **무허점(Zero-Loophole) 성공 판정 및 서브스텝 검사 주기**:
   - **매 서브스텝 (`k = 1..50`)**: 접촉 검사로 `any_robot_cube_in_step`, `any_robot_obstacle_in_step`, `any_robot_floor_in_step`, `any_monitor_hit_in_step` 누적.
   - **밀기/끌기 우회 차단 리셋 (`k = 1..50`)**: `self._has_lifted == True` AND `c["cube_floor"]`인 서브스텝에서 `cube_bottom_above_surface <= 0.002` AND `target_margin_mm < 0.0`이면 즉시 `self._has_lifted = False`, `self._lift_streak = 0`, `self._lift_reset_count += 1`.
   - **모니터 여유 검사 (`k ∈ {25, 50}`)**: 스텝당 2회 `min_monitor_clearance_mm` 측정 → `step_min_mon_clr_mm`, `min_monitor_clear_mm` 갱신.
   - **유효 인양 (`_has_lifted`, `k = 50`)**: `c_end["fixed"] and c_end["moving"]` AND `h_bottom >= 0.025`이면 `self._lift_streak += 1`, 아니면 `0`. `self._lift_streak >= 2` (연속 `0.20 s`) 시 `self._has_lifted = True`.
   - **밑면 전체 안착 (`resting_inside`, `k = 50`)**: `target_margin_mm >= 0.0` AND `resting_on_floor` (`max(bottom_z) - SURFACE_Z <= 0.002 m` AND `c_end["cube_floor"]` AND `cube_speed < 0.02 m/s`).
   - **완전 해제 (`fully_released`, `k = 50`)**: `(not any_robot_cube_in_step)` AND `data.qpos[qadr_grip] >= 0.25` AND `||TCP_gt - cube_gt||_2 >= 0.035`.
   - **비가림 이격 (`retreated`, `k = 50`)**: `d_xy(TCP_gt[:2], cube_gt[:2]) >= 0.090` (탑뷰 비가림 조건 — 시뮬 성공 = 실물 비전 종료 판정 1:1 정합).
   - **2.00초 연속 유지**: `_has_lifted and resting_inside and fully_released and retreated` 충족 시 `hold_steps += 1`, 아니면 `0`. **`hold_steps >= 21`** (`(21 - 1) × 0.10 s = 2.00 s`) AND `data.time <= 30.0 + 1e-9`일 때 `is_success = True`, `terminated = True`.
   - **규정 원문 판정 병기 (`is_success_rule`)**: `retreated` 제외 기준(`hold_steps_rule >= 21`)도 `info`에 함께 기록(`is_success ⇒ is_success_rule`).
   - **실패·절단 신호 (Week 11 `Monitor`·`evaluation_episodes.csv` 규격 정합)**:
     - 큐브 작업영역 이탈(`cube_x ∉ [0.15, 0.45]` OR `cube_y ∉ [-0.15, 0.15]` OR `cube_z < SURFACE_Z - 0.01`): `terminated = True`, `truncated = False`, `info["failure_reason"] = "out_of_workspace"`.
     - 성공 종료: `terminated = True`, `truncated = False`, `info["failure_reason"] = ""`.
     - 시간 제한(`300 steps`): `terminated = False`, `truncated = True`, `info["failure_reason"] = ""`.
4. **시드 완전 분리 및 환경 버전 고정**:
   - 온라인 학습: `seed >= 20000` (워커 `rank`별 `seed_base + rank * 1000`).
   - 개발 검증·모델 선정(`ValidationCallback` & 기본 `evaluate`): **`DEV_SEEDS = 100..129`** (30회 × Clean / Standard-Stress / Hard-Stress).
   - 공식 최종 평가: **`Seed 0..9`** (10회, Clean DR OFF, `--official-seeds` 명시 플래그로 최종 1회만 개봉; 개발·학습 경로에서 `assert all(s >= 100)` 강제 차단).
   - **`environment_version = "pure_rl_6dof_10hz_obs66_v1"`**: Week 11과 동일하게 학습 시 `model.environment_version`에 기록하고 `evaluate.py`·`visualize.py` 로드 시 불일치하면 `ValueError`를 발생시켜 호환되지 않는 정책 사용을 차단.

---

## 3. MDP 설계 (`PureRLPickPlace10HzEnv`)

### 3.1 제어 주기: **10 Hz (`dt = 0.10 s`, `frame_skip = 50`)**
- 성공까지 약 `55~85 steps` (`5.5~8.5 s`), 최대 `300 steps` (`30.0 s`)로 20 Hz 대비 신용 할당(credit assignment) 길이를 절반으로 단축.
- 실물 STS3215(`arm_driver`, ROS 발행 `50 Hz`, 0.10 s당 5틱) 하위 루프에서 선형 보간 시 무진동 구동 가능.

### 3.2 Action 공간: 6D 연속 Δ-Pose + 그리퍼 (`Box(-1.0, 1.0, (6,), float32)`)

매 0.10 s마다 현재 명령 상태 `(tcp_cmd, pitch_cmd, q4_cmd, grip_cmd)`에 대한 증분(Delta)을 출력합니다.

| 인덱스 | 의미 | 스텝당 최대 변화량 (`ACTION_SCALE`, `dt = 0.10 s`) | 물리 안전 클램프 (과제 로직 0%) |
|---|---|---|---|
| `a[0]` | `Δx` | `±0.015 m` (`±150 mm/s`) | `x ∈ [0.15, 0.44] m` |
| `a[1]` | `Δy` | `±0.015 m` (`±150 mm/s`) | `y ∈ [-0.14, 0.14] m` |
| `a[2]` | `Δz` | `±0.015 m` (`±150 mm/s`) | `z ∈ [SURFACE_Z + 0.009, SURFACE_Z + 0.20] m` |
| `a[3]` | `Δpitch` | `±8.0°` (`±0.139626 rad`, `±1.40 rad/s`) | `pitch ∈ [30°, 82°]` (`[0.5236, 1.4312] rad`) |
| `a[4]` | `Δq4` (`Δwrist_roll`) | `±11.5°` (`±0.200 rad`, `±2.00 rad/s`) | `q4 ∈ [-1.80, +1.80] rad` (턱 뒤집힘·데드존 원천 차단) |
| `a[5]` | `Δgrip` | `±0.20 rad` (`±2.00 rad/s`) | `grip ∈ [0.00, 0.65] rad` |

- **공용 안전 방패 (`pure_rl/shield.py` — 장비 보호 전용, 시뮬·실물 1:1 동일 1~6단계)**:
  1. **범위 클램프**: `(tcp_next, pitch_next, q4_next, grip_next)`를 위 박스 범위로 클램프.
  2. **목표 리드 제한**: `tcp_meas = FK_gripperframe(q_meas)` (특권 `data.site_xpos` 금지) 기준 반경 `30 mm` 구면 투영.
  3. **IK 가능성 투영 (`solve_nearest`, pitch 우선, `None` 불가 보장)**: 두 elbow 분기(`±1`) 중 `q_cmd[:5]`에 L2 최소 해 선택. 실패 시 `ik_projected = True`, `tcp_next` 유지하며 `[30°, 82°]` 내 `±2°` 간격(작은 pitch 우선) 탐색 → 불가 시 병진 `Δtcp`를 `α ∈ {0.5, 0.25, 0.0}` 축소하며 동일 탐색 → 최후 `q_cmd[:5]` 유지.
  4. **관절 속도 제한 (방향 보존 균일 스케일)**: `MAX_VEL_NOMINAL = [1.0, 1.0, 1.0, 1.5, 2.0, 2.0] rad/s`, `s_vel = min(1.0, min_i(MAX_VEL_NOMINAL[i] * 0.10 / max(|Δq_i|, 1e-12)))`, `q_vel = q_cmd + s_vel * Δq`.
  5. **모니터 여유 검사**: 스크래치 `MjData`에서 `min_monitor_clearance_mm() < 18.0 mm`이면 `monitor_clamped = True`, `m ∈ {0.5, 0.25, 0.0}` 축소로 `>= 18.0 mm` 보장.
  6. **명령 적분기 FK 재동기화**: `q_cmd ← q_next`, `tcp_cmd ← FK_gripperframe(q_cmd)`, `pitch_cmd ← q_cmd[1]+q_cmd[2]+q_cmd[3]`, `q4_cmd ← q_cmd[4]`, `grip_cmd ← q_cmd[5]`.
- **서브스텝 보간 & 제어 파이프라인 (50 substeps = `0.10 s`, 시뮬 ↔ 실물 `arm_driver` 정합)**:
  ```text
  q_interp(k) = q_cmd_prev + (k / 50) * (q_cmd_next - q_cmd_prev)   (선형 보간, min-jerk 금지)
      → 지연 큐 (delay_steps = round(latency_ms / 2 ms))
      → vel_scale 서브스텝 레이트 리미터 (max_step = vel_scale * MAX_VEL_NOMINAL * 0.002)
      → (+ joint_zero_bias, 관절 범위 클립)
      → data.ctrl → mj_step()
  ```
- **ZeroAction 불변식**: `a = zeros(6)` 입력 시 `max |q_cmd_next - q_cmd_prev| < 1e-9` (시작 `ready` 자세 완전 정지 → **성공률 0.0%**).

---

## 3.3 단일 1D `Box` Observation 공간 (`pure_rl/observation.py`, `66D`, `float32`, `[-1, 1]`)

Week 11의 `ObservationBuilder` 구조를 그대로 계승하여 **단일 1D `float32` 벡터(`Box(-1.0, 1.0, (66,), float32)`)**만 반환합니다.
- **표준 `SAC("MlpPolicy")` 100% 직결**: Dict 관측·커스텀 Feature Extractor·특권 Critic 분기 없이 Actor와 Critic 모두 동일한 100% 실물 센서 관측 `66D`를 입력받으므로 **특권 정보 누출 가능성이 구조적으로 0%**이며, `SAC.load()`에 `custom_objects`가 전혀 필요 없습니다.
- **비대칭 Critic 없이 고성능을 유지하는 근거**: 현재 프레임 `40D`의 `dq_meas`(엔코더 속도)·`cmd_track_err`(명령 추종 오차)·`latch_flag`(가림 상태)와 최근 2-Step 히스토리 `26D`가 지연·마찰·접촉·미끄러짐 역학을 정책·가치함수 모두에 직접 노출하며, §4.2의 Mixed-Stage Reverse Reset과 대용량 `buffer_size=500,000` / `batch_size=512`가 DR 하 TD 분산을 안정적으로 억제합니다.

공통 선형 정규화:
$$\text{lin\_norm}(x, lo, hi) = \text{clip}\!\left(2 \cdot \frac{x - lo}{\max(hi - lo, 10^{-9})} - 1,\ -1,\ 1\right)$$
`WS_LO = [0.15, -0.15, SURFACE_Z]`, `WS_HI = [0.45, +0.15, SURFACE_Z + 0.22]`.

#### ① 현재 프레임 (`40D`, 인덱스 `0..39`, 100% 실물 센서 전용)

| 인덱스 | 그룹 | 차원 | 정규화·클리핑 식 | 실물 출처 |
|---|---|---:|---|---|
| `0:6` | `q_meas` | 6 | `lin_norm(q_meas, ik.ranges[:, 0], ik.ranges[:, 1])` | STS3215 엔코더 |
| `6:12` | `dq_meas` | 6 | `clip(((q_meas_t - q_meas_{t-1}) / 0.10) / MAX_VEL_NOMINAL, -1, 1)` (`t=0` 시 `0`) | 엔코더 차분 |
| `12:15` | `tcp_xyz` | 3 | `tcp_meas = FK_gripperframe(q_meas)` → `lin_norm(tcp_meas, WS_LO, WS_HI)` | FK(`q_meas`) |
| `15:18` | `ee_orient` | 3 | `pitch_meas = q_meas[1]+q_meas[2]+q_meas[3]` → `lin_norm(pitch, 30°, 82°)`, `[cos(ψ_ee), sin(ψ_ee)]` (`closing_axis_world`) | FK(`q_meas`) |
| `18:21` | `cmd_track_err` | 3 | `clip((tcp_cmd - tcp_meas) / 0.030, -1, 1)` | 내부 명령 - FK |
| `21:22` | `grip_cmd` | 1 | `lin_norm(q_cmd[5], 0.00, 0.65)` | 내부 명령 |
| `22:24` | `latched_cube_xy` | 2 | `lin_norm(latched_xy, WS_LO[:2], WS_HI[:2])` | `/top_cam` + 호모그래피 |
| `24:26` | `latched_cube_yaw4` | 2 | `[cos(4 · latched_yaw), sin(4 · latched_yaw)]` (90° 정사각 대칭) | `minAreaRect` |
| `26:28` | `rel_cube_tcp_xy` | 2 | `clip((latched_xy - tcp_meas[:2]) / 0.20, -1, 1)` | 계산값 |
| `28:30` | `rel_tgt_cube_xy` | 2 | `clip((TARGET_XY - latched_xy) / 0.20, -1, 1)` | 계산값 |
| `30:32` | `rel_tgt_tcp_xy` | 2 | `clip((TARGET_XY - tcp_meas[:2]) / 0.20, -1, 1)` | 계산값 |
| `32:33` | `latch_flag` | 1 | `+1.0` (래칭 중) / `-1.0` (실시간 갱신 중) | 비전 상태 |
| `33:39` | `prev_action` | 6 | `clip(a_{t-1}, -1, 1)` (`t = 0` 시 `zeros(6)`) | 내부 상태 |
| `39:40` | `elapsed_time` | 1 | `clip(2.0 * (elapsed_time_s / 30.0) - 1.0, -1, 1)` | 타이머 |

#### ② 단기 히스토리 (`26D`, 인덱스 `40..65`) & 복제 패딩 규칙
- 스냅샷 `snap(k)` (`13D`): `[q_meas_norm(k) (6D), grip_cmd_norm(k) (1D), a_{k-1} (6D)]` (`a_{-1} = zeros(6)`).
- 배치: `obs[40:53] = snap(t-1)`, `obs[53:66] = snap(t-2)` → 총 **`40 + 26 = 66D`**.
- `reset()` (`t = 0`) 시 `[snap(0), snap(0)]`으로 **복제 패딩**(0-패딩 금지), 매 `step(a_t)` 진입 시 `history = [snap(t), history[0]]`으로 갱신(시뮬·실물 1:1 동일).

#### ③ 비전 래칭·언래칭 및 강체 파지 관측 정합
- **시뮬 (`PureRLPickPlace10HzEnv`)**:
  - `reset()` 직후 1회 강제 갱신(`is_latched = False`). *(단, Mixed-Stage 학습 리셋 중 `grasped_lifted` / `above_target` / `soft_drop_release`는 이미 파지 후 상태이므로 리셋 시점의 스폰/직전 큐브 좌표를 래칭하고 `is_latched = True`로 초기화해 실제 운반 중 관측 분포와 일치시킴)*
  - 매 10 Hz 스텝 종료 시 `d_xy = ||tcp_meas[:2] - gt_xy||_2`, `can_update = (d_xy >= 0.090) OR (tcp_meas[0] <= 0.235 and tcp_meas[2] >= 0.120)`. 충족 시 노이즈·바이어스 포함 갱신(`is_latched = False`), 미충족 시 유지(`is_latched = True`).
- **실물 & Gate 4 EGL 루프백**:
  - `ready` 초기 5프레임 중앙값(`init_det`)으로 적응형 면적 임계치 1회 교정:
    $$\text{effective\_min\_area\_px} = \text{clip}(0.70 \times \text{init\_det.contour\_area\_px},\ 110.0,\ 200.0)$$
  - `in_ready_unlatch = (tcp_meas[0] <= 0.235) and (tcp_meas[2] >= 0.120)`, `area_ok = det.detected and (det.contour_area_px >= effective_min_area_px)`, `vision.update_latch(det, tcp_meas[:2], force=(in_ready_unlatch and area_ok))`.
- **실물 강체 파지 `q_meas[5]` 증강**: 원본 XML(`kp=998.22`) 시뮬과 실물 강체 정지(`+0.08 rad`) 격차를 해소하기 위해 `grip_err`는 관측에서 제외하고, Phase C 학습 시 `both_jaws` 접촉 구간에서 50% 확률로 `q_obs[5] = max(q_meas[5], q_rigid_stop)` (`q_rigid_stop ~ U(0.05, 0.15) rad`, Clean 평가 OFF) 증강을 적용.

---

### 3.4 보상 함수 (`pure_rl/reward.py`, Week 11 `(reward, terms)` 인터페이스 준수)

Week 11의 `reward.py`와 동일하게 **모든 가중치를 `config.yaml`의 `reward:` 섹션에서 읽어 계산**하고, `(reward, terms)` 튜플을 반환하며 **`abs(sum(terms.values()) - reward) < 1e-12`** 불변식을 만족합니다 (`info["reward_terms"] = terms`, `info["phi_prev"]` / `info["phi_next_eff"]`는 별도 키로 분리).

#### ① 연속 단조 진행도 잠재함수 $\Phi(s) \in [0, 6]$ (상호배타적 `if/elif`, Stage 5 → 0 순)

| 우선순위 | 구간 | 결정적 조건 (`if/elif`) | 잠재함수 $\Phi(s)$ | 상한 |
|---:|---|---|---|---:|
| 1 | **Stage 5** `[5, 6]` | `if has_lifted and resting_inside and fully_released` | $5.0 + 0.40 \cdot \text{clip}(d_{xy,\text{eef,cube}} / 0.090, 0, 1) + 0.60 \cdot \text{clip}(\text{hold\_steps} / 21.0, 0, 1)$ | `6.00` |
| 2 | **Stage 4** `[4, 5)` | `elif has_lifted and resting_inside` | $4.0 + 0.55 \cdot \text{clip}((q_{\text{grip}} - 0.05)/0.20, 0, 1) + 0.35 \cdot \mathbb{I}[q_{\text{grip}} \ge 0.20] \cdot \text{clip}((\|\text{TCP}-\text{cube}\|_3 - 0.015)/0.020, 0, 1)$ | `4.90` |
| 3 | **Stage 3** `[3, 4)` | `elif has_lifted and bottom_xy_inside` | $3.0 + 0.70 \exp(-30 \max(0, h_{\text{bottom}} - 0.010)) + 0.20 \cdot \text{clip}(\text{margin\_mm} / 12.5, 0, 1)$ | `3.90` |
| 4 | **Stage 2** `[2, 3)` | `elif has_lifted` | $2.0 + 0.65 \exp(-10\, d_{xy,\text{cube,tgt}}) + 0.25 \cdot \frac{1+\cos(4\psi_{\text{cube}})}{2}$ | `2.90` |
| 5 | **Stage 1** `[1, 2)` | `elif both_jaws` | $1.0 + 0.90 \cdot \text{clip}(h_{\text{bottom}} / 0.030, 0, 1)$ | `1.90` |
| 6 | **Stage 0** `[0, 1)` | `else` (미파지 접근) | $0.55 \exp(-8\, d_{3,\text{eef,cube}}) + 0.25 \cdot \frac{1+\cos(4(\psi_{\text{ee}} - \psi_{\text{cube}}))}{2} + 0.15 \cdot \mathbb{I}[q_{\text{grip}} > 0.35 \text{ or } d_{3,\text{eef,cube}} < 0.030]$ | `0.95` |

#### ② 스텝 보상 분해 (`terms` 11개 항목의 정확 합 = `reward`, `O(1)` 스케일)

| `terms` 키 | 계산식 (`gamma = 0.99`, `config.yaml` 기본 계수) | 역할 |
|---|---|---|
| `prog` | `4.0 * (0.99 * phi_next_eff - phi_prev)` (`out_of_workspace` 시 `phi_next_eff = 0.0`) | 단조 진행도 유도 & 정지 시 암묵적 시간 압박 |
| `milestone` | 최초 `has_lifted`: `+2.0` (1회 한정) / `has_lifted` 리셋 에지: `-3.0` | 인양 확정 보상 + 낙하·밀기 파밍 차단 |
| `quality` | 성공 스텝 1회: `+0.20 * clip(margin_mm, 0, 12.5) + 0.80 * cos(4 * final_yaw)` | 중앙 안착 & 90° 정사각 정렬 최적화 |
| `collision` | `any_robot_obstacle_in_step` 시 `-1.5` | 바닥·모니터·장애물 충돌 차단 |
| `monitor` | `step_min_mon_clr_mm < 25 mm` 시 `-0.5 * (25 - clr) / 25` | 모니터 안전 여유 유지 |
| `push` | `not has_lifted and not both_jaws` 시 `-0.03 * max(0, disp_mm - 0.5)` | 파지 전 큐브 밀림 억제 |
| `shield` | `-0.05 * float(shield_hard) - 0.03 * (1.0 - shield_vel_scale)` | IK 불가·과속 영역 회피 |
| `time` | `-0.015` / 스텝 | 빠른 완료 유도 |
| `smooth_diff` | `-0.06 * ||a_t - a_{t-1}||_2^2` | CAPS 시간 평활화 (실물 STS3215 무진동) |
| `smooth_mag` | `-0.01 * ||a_t||_2^2` | 행동 크기 정규화 |
| `terminal` | `is_success`: `+15.0` / `out_of_workspace`: `-2.0` | 성공 완료 & 이탈 실패 신호 |

---

## 4. Week 11 기준 학습 엔진 및 고성능 커리큘럼

### 4.1 표준 SB3 5대 API 1:1 매핑 ([lecture.md](week11/lecture.md) §2.7~2.14 완전 준수)

`pure_rl/train.py`와 `pure_rl/evaluate.py`는 Week 11의 `week11_sac/train.py` · `evaluate.py`와 **동일한 SB3 표준 API 호출 패턴**을 그대로 사용합니다.

```python
# pure_rl/train.py (핵심 흐름 — Week 11 train.py와 1:1 동일)
model = SAC(
    "MlpPolicy",
    environment,                                              # SubprocVecEnv(n_envs)+VecMonitor 또는 단일 Monitor(env)
    learning_rate=float(training["learning_rate"]),
    buffer_size=int(training["buffer_size"]),
    learning_starts=int(training["learning_starts"]),
    batch_size=int(training["batch_size"]),
    gamma=float(training["gamma"]),
    tau=float(training["tau"]),
    ent_coef=training["ent_coef"],
    target_entropy=training.get("target_entropy", "auto"),
    train_freq=int(training["train_freq"]),
    gradient_steps=effective_gradient_steps,                  # 병렬 시 UTD 0.5 비율, n_envs=1 시 1
    policy_kwargs={
        "net_arch": [int(size) for size in training["network_architecture"]],
        "n_critics": int(training.get("n_critics", 2)),
    },
    tensorboard_log=str(tensorboard),
    seed=seed,
    device=device,
    verbose=1,
)
model.environment_version = raw_environment_version           # "pure_rl_6dof_10hz_obs66_v1"
model.learn(
    total_timesteps=total_steps,
    callback=callbacks,                                       # Curriculum + Progress + Validation + Checkpoint
    log_interval=int(training["log_interval"]),
    tb_log_name="sac_pick_place",
)
model.save(str(run_directory / "policy_final"))

# pure_rl/evaluate.py (핵심 흐름 — Week 11 evaluate.py와 1:1 동일, custom_objects 없음)
model = SAC.load(str(policy_path), env=environment, device="cpu")
if getattr(model, "environment_version", None) != environment.environment_version:
    raise ValueError(f"Incompatible environment_version; expected {environment.environment_version}")
action, _ = model.predict(observation, deterministic=True)
```

> **구조적 장점**:
> - 커스텀 알고리즘·커스텀 정책 클래스·데모 파일이 전혀 없어, 수업 11주차 `SAC("MlpPolicy")` 구조와 1:1로 대응되고 `TERM_PROJECT.pdf`의 "RL 정책 로딩 → 추론 → 명령 연결" 요건을 가장 투명하게 충족합니다.
> - `model.save()`로 저장된 `.zip`에 커스텀 Python 클래스 참조가 없으므로 어느 CPU PC에서도 `SAC.load(..., device="cpu")`로 즉시 복원됩니다.

### 4.2 환경 내장 Mixed-Stage Reverse Reset 커리큘럼 + 점진적 DR 램프업

데모·BC 없이 순수 온라인 `SAC("MlpPolicy")`로 9단계 연쇄 6-DOF Pick-and-Place를 정복하기 위한 핵심 장치입니다. **모든 커리큘럼은 `PureRLPickPlace10HzEnv.reset()` 내부와 `CurriculumCallback`에서만 동작**하며, `SAC` 알고리즘 자체는 수정하지 않습니다.

#### ① 5개 학습 리셋 스테이지 (평가 환경 `eval_mode=True`는 항상 **100% `ready`** 고정)

| 스테이지 | 리셋 물리 상태 (모두 리셋 시 비충돌·IK 가능성 검증 통과 후 시작) | 초기 `has_lifted` / `lift_milestone_paid` | 초기 `is_latched` | 학습 역할 |
|---|---|---|---|---|
| `ready` | 규정 비접촉 준비 자세 `(0.23, 0.0, 0.14)`, `p=55°, q4=0, g=0.50` | `False` / `False` | `False` | 전체 시퀀스 End-to-End 통합 |
| `pre_grasp` | 큐브 위 `grasp_tcp - 0.040 * a_pick` (`±5 mm, ±5°` 지터), `p=75°, g=0.50` | `False` / `False` | `False` | 정밀 하강·닫기·인양 탐색 가속 |
| `grasped_lifted` | 턱 사이 큐브 파지 + 높이 `h_bottom ∈ [0.040, 0.065] m` 안정화(20 substeps, `both_jaws` 확인) | `True` / `True` | `True` | 목표 운반·회전 정렬·`75°→50°` 전환 |
| `above_target` | 목표 `(0.39, 0.0) ± 8 mm` 상공 `h_bottom ∈ [0.025, 0.055] m`, `p≈50.5°`, 파지 안정화 | `True` / `True` | `True` | 저고도 소프트-드롭·중앙 마진 극대화 |
| `soft_drop_release` | 목표 내부 큐브 안착 직전/직후(`h_bottom ≤ 0.008 m`), 턱 개방 직전 | `True` / `True` | `True` | 개방·`-a` 후퇴·비가림 2.00 s 유지 완성 |

> **공짜 보상 차단 불변식**: `grasped_lifted`·`above_target`·`soft_drop_release`로 리셋할 때는 반드시 `lift_milestone_paid = True` 및 `phi_prev = compute_potential(reset_state)`로 초기화해 리셋만으로 가짜 `+2.0` 마일스톤이나 가짜 진행도 차분을 얻지 못하도록 봉쇄합니다.

#### ② 글로벌 진행률 `p = num_timesteps / total_timesteps` 기반 3-Phase 연속 스케줄

| 구간 (`p` 범위) | 기본 스텝 (`600k` 기준) | 리셋 확률 `(ready / pre_grasp / lifted / above_tgt / release)` | Domain Randomization 강도 |
|---|---:|---|---|
| **Phase A** (`0.00 ≤ p < 0.25`) | `0 → 150,000` | `0.30 / 0.20 / 0.20 / 0.15 / 0.15` 고정 | **Clean (DR OFF, `dr_scale = 0.0`)** — 전 구간 성공 보상 `+15.0` 빠른 역전파 |
| **Phase B** (`0.25 ≤ p < 0.60`) | `150,000 → 360,000` | `ready`: `0.30 → 1.00` 선형 증가 (나머지 4개 비례 축소 → `0.00`) | **Train DR 선형 램프업 (`dr_scale: 0.0 → 1.0`)**: `±5 mm` bias, `1.0 mm` jitter, `±10°` yaw, `±30%` fric, `±15%` mass, `0~80 ms` delay, `vel_scale ∈ [0.7, 1.0]` |
| **Phase C** (`0.60 ≤ p ≤ 1.00`) | `360,000 → 600,000` | **`1.00 / 0.00 / 0.00 / 0.00 / 0.00`** (100% 정상 `ready`) | **Extended Stress DR**: `±6 mm` bias, `1.5 mm` jitter, `±12°` yaw, `±35%` fric, `±15%` mass, `±0.75°` zero bias, `0~100 ms` delay, `vel_scale ∈ [0.7, 1.0]`, **빈 그립 섭동 15%**, **강체 `q_meas[5]` 증강 50%** |

- `CurriculumCallback._on_step()`이 매 `1,000` 글로벌 스텝마다 `vec_env.env_method("set_curriculum_state", p)`를 호출하여 모든 병렬 워커에 동일 Phase/비율/DR 스케일을 전파합니다.

### 4.3 단일 설정 파일 명세 (`pure_rl/config.yaml`)

Week 11 `config.yaml`의 최상위 키 구조를 유지하면서 6-DOF Pick-and-Place·커리큘럼·병렬 학습 파라미터를 선언합니다.

```yaml
environment_version: pure_rl_6dof_10hz_obs66_v1

task:
  model_xml: models_pick_place/pick_place_scene.xml
  surface_z_m: -0.0048495945
  cube_half_size_m: 0.0125
  spawn:
    x_m: [0.270, 0.330]
    y_m: [-0.060, 0.060]
    yaw_rad: [-3.141592653589793, 3.141592653589793]
  target:
    xy_m: [0.390, 0.000]
    half_size_m: 0.025
  ready_pose:
    tcp_m: [0.230, 0.000, 0.140]
    pitch_deg: 55.0
    q4_rad: 0.0
    grip_rad: 0.50
  control:
    dt_s: 0.10
    frame_skip: 50
    action_scale: [0.015, 0.015, 0.015, 0.13962634, 0.200, 0.200]
    max_vel_nominal_rad_s: [1.0, 1.0, 1.0, 1.5, 2.0, 2.0]
    max_tcp_lead_m: 0.030
    min_monitor_clearance_mm: 18.0
    tcp_bounds_lo: [0.15, -0.14, 0.0041504055]   # SURFACE_Z + 0.009
    tcp_bounds_hi: [0.44, 0.14, 0.1951504055]    # SURFACE_Z + 0.200
    pitch_bounds_deg: [30.0, 82.0]
    q4_bounds_rad: [-1.80, 1.80]
    grip_bounds_rad: [0.00, 0.65]
  episode:
    max_steps: 300
    time_limit_s: 30.0
    lift_height_m: 0.025
    lift_streak_required: 2
    release_grip_rad: 0.25
    release_dist_m: 0.035
    retreat_dxy_m: 0.090
    hold_steps_required: 21

reward:
  gamma: 0.99
  prog_scale: 4.0
  lift_milestone: 2.0
  lift_reset_penalty: -3.0
  quality_margin_coef: 0.20
  quality_margin_cap_mm: 12.5
  quality_yaw_coef: 0.80
  collision_penalty: -1.5
  monitor_soft_mm: 25.0
  monitor_soft_coef: 0.5
  push_coef: 0.03
  push_deadzone_mm: 0.5
  shield_hard_penalty: 0.05
  shield_vel_coef: 0.03
  time_penalty: -0.015
  smooth_diff_coef: 0.06
  smooth_mag_coef: 0.01
  success_bonus: 15.0
  out_of_ws_penalty: -2.0

curriculum:
  enabled: true
  update_interval_steps: 1000
  phase_a_end: 0.25
  phase_b_end: 0.60
  phase_a_probs:
    ready: 0.30
    pre_grasp: 0.20
    grasped_lifted: 0.20
    above_target: 0.15
    soft_drop_release: 0.15
  phase_c_zero_bias_deg: 0.75
  phase_c_empty_grip_prob: 0.15
  phase_c_rigid_q5_aug_prob: 0.50

training:
  total_timesteps: 600000
  seed: 42
  train_seed_base: 20000
  device: auto               # 사용 가능한 가속기 자동 선택 (--device cpu로 단일 CPU 호환)
  n_envs: 16                 # 병렬 환경 수 (--n-envs 1로 단일 환경 호환)
  threads: 1                 # PyTorch CPU 연산 스레드 수 제한
  learning_rate: 0.0003
  buffer_size: 500000
  learning_starts: 5000      # practice.md 5,200 Step smoke 확인 학습과 숫자까지 100% 호환
  batch_size: 512            # 병렬 학습 기본값 (단일 CPU 모드에서는 256 선택 가능)
  gamma: 0.99
  tau: 0.005
  ent_coef: auto_0.1
  target_entropy: -6.0
  train_freq: 1
  gradient_steps: 8          # n_envs=16 기준 UTD=0.5 (n_envs=1일 때는 자동으로 1)
  network_architecture: [256, 256]
  n_critics: 2               # 선택적 보강 시 config에서 3으로 변경 가능 (표준 SB3 인자)
  log_interval: 20
  progress_interval: 10000
  checkpoint_frequency: 50000
  validation_interval: 25000 # 25k 글로벌 스텝마다 DEV_SEEDS(100..129) Clean+Stress 듀얼 검증
  validation_seeds: [100, 130]  # range(100, 130), 30개 (Seed 0..9 절대 배제)
  early_stop_after_progress: 0.75
  early_stop_clean_success: 0.967
  early_stop_stress_success: 0.933
  early_stop_max_collision: 0.0

evaluation:
  dev_seeds: [100, 130]      # 기본 평가 30회 (Seed 100..129)
  official_seeds: [0, 10]    # --official-seeds 명시 시에만 사용 (최종 1회 봉인 평가)
  default_mode: clean        # clean | std_stress | hard_stress | dual | all
```

### 4.4 Callback 구성, 텐서보드 스테이지 모니터링 및 산출물 (`outputs/<run_name>/`, Week 11 1:1 호환)

- **`CurriculumCallback`**: 글로벌 `num_timesteps / total_timesteps`에 따라 병렬 환경의 리셋 분포·DR 스케일 갱신 및 텐서보드 `curriculum/progress`, `curriculum/ready_prob`, `curriculum/dr_scale` 기록.
- **`StageMonitorCallback` (텐서보드 스테이지별 도달률 모니터링)**: 매 에피소드 종료 시 `info`의 `max_stage_reached` (`0..5`), `reset_stage`, `reached_grasp` (Stage ≥ 1), `reached_lift` (Stage ≥ 2), `reached_place` (Stage ≥ 3), `reached_release` (Stage ≥ 5), `is_success`를 최근 100에피소드 이동평균으로 집계하여 텐서보드에 기록:
  - 전체 학습 에피소드: `stage/max_stage_mean`, `stage/grasp_rate`, `stage/lift_rate`, `stage/place_rate`, `stage/release_rate`, `stage/success_rate`
  - 정상 `ready` 시작 에피소드 전용: `stage_ready/max_stage_mean`, `stage_ready/grasp_rate`, `stage_ready/lift_rate`, `stage_ready/success_rate` → 어느 관문(`Stage 0→1` 파지, `1→2` 인양, `2→3` 운반, `3→4` 안착, `4→5` 해제)에서 병목이 생기는지 실시간 진단.
- **`ProgressCallback`**: `progress_interval`마다 `Progress N/Total (%) | elapsed ... | ETA ... | phase ... | ready_p ... | dr ... | ready_stage ... | lift ...%` 출력.
- **`ValidationCallback`**: 매 `validation_interval` 글로벌 스텝마다 단일 공유 평가 환경(`eval_mode=True`, 100% `ready`)으로 `DEV_SEEDS (100..129)` Clean(30) + Std-Stress(30) 평가, `evaluations/history.csv` 기록, 텐서보드 `eval/{clean,stress}_{success,collision,margin_mm,max_stage,lift_rate,rms_da}` 기록, 사전식 스코어 갱신 시 **`policy_best.zip`** 저장:
  ```python
  score = (
      round(c_succ + s_succ - 2.0 * (c_col + s_col), 4),          # 1순위: 성공률 합 - 2 × 충돌률 합
      round(-(c_col + s_col), 4),                                  # 2순위: 0% 충돌 우선
      round(
          0.5 * (c_margin + s_margin)
          - 0.1 * (c_yaw + s_yaw)
          - 2.0 * (c_rms_da + s_rms_da),
          3,
      ),                                                           # 3순위: 마진↑ · 정렬↑ · 떨림↓
  )
  ```
  Phase C 후반(`p >= 0.75`)에서 `c_succ >= 0.967`, `s_succ >= 0.933`, `c_col == s_col == 0.0`을 충족하면 **`policy_converged.zip`** 저장 및 조기 종료 가능(`--no-early-stop`으로 전 예산 완주 가능).
- **`CheckpointCallback`**: `save_freq = max(1, checkpoint_frequency // n_envs)`로 `checkpoints/sac_pick_place_*_steps.zip` 저장.
- **실행 폴더 산출물 (`outputs/<run_name>/`, Week 11과 완전 동일 체계)**:
  - `policy_final.zip` (학습 종료 시 최종 정책)
  - `policy_best.zip` (검증 최고 스코어 정책)
  - `policy_converged.zip` (조기 종료 시 생성)
  - `run_config.yaml` (적용된 전체 설정 + `effective` 실행 파라미터)
  - `metrics.json` (`run_name`, `total_timesteps`, `steps_completed`, `training_seconds`, `pure_training_seconds`, `validation_seconds`, `steps_per_second`, `gradient_updates`, `stopped_early`, `stop_step`, `policy_best`, `policy_final`)
  - `training.monitor.csv` (단일 환경 시 `Monitor`, 병렬 시 `VecMonitor`)
  - `evaluations/history.csv`
  - `checkpoints/`, `tensorboard/`
  - `outputs/latest_run.txt` (최종 정책 저장 완료된 최근 실행 이름)
  - `evaluation_final/{evaluation_summary.json, evaluation_episodes.csv}`

### 4.5 성능 미달 시 보강 전략 (Plan B: 특권정보 Teacher → 66D Student 증류 포함) 및 CPU 이식성

1. **1차 보강 (설정·예산 조정, 알고리즘 무수정)**:
   - 스텝 예산 확대 (`--steps 1000000`, Phase A/B/C 비율 유지)
   - `n_critics: 3` (`config.yaml` 내장 `policy_kwargs` — Q 과대추정 억제)
   - Phase A `pre_grasp` 비율 확대 또는 Phase C DR(`phase_c_zero_bias_deg: 1.0`, `phase_c_empty_grip_prob: 0.25`) 조정
2. **Plan B — 특권정보 전문가 증류 학습 (Privileged Teacher → 66D Student Distillation)**:
   - **발동 기준**: 1차 순수 66D 온라인 학습에서 Phase A/B 진행 중 텐서보드 `stage_ready/lift_rate < 30%`로 정체되거나, Phase C 종료 시 `eval/clean_success < 80%`로 66D 부분관측·래칭 탐색이 병목임이 확인될 때 적용.
   - **Step B-1 (특권 Teacher 학습)**: 동일한 `PureRLPickPlace10HzEnv(obs_mode="privileged")`에서 `66D + 특권 25D = 91D`(정확 큐브 3D 좌표·속도·밑면 높이·마진·접촉 4종·인양/유지 상태·DR 파라미터·영점 오차)를 입력받는 **표준 SB3 `SAC("MlpPolicy")` Teacher**를 학습하여 매 10 Hz 스텝 6D EE pose + 그리퍼 행동을 직접 출력하는 고성능 전문가(`teacher_best.zip`) 확보.
   - **Step B-2 (66D Student 증류 → 온라인 DR SAC 파인튜닝)**:
     - 실물 센서 전용 `66D`만 보는 **표준 SB3 `SAC("MlpPolicy")` Student**가 Teacher의 결정적 행동 $\pi_{\text{teacher}}(o_{\text{priv}})$를 **DAgger(온라인 롤아웃 + 전문가 라벨링)**로 증류(모방)하여 `ready → grasp → lift → place → release` 초기 정책을 즉시 확보.
     - 이어서 증류된 Student를 일반 `PureRLPickPlace10HzEnv(obs_mode="actor_66d")`의 Extended Stress DR 환경에서 표준 `SAC.learn()`으로 온라인 파인튜닝해 비전 래칭·노이즈·빈 그립 복구에 완전 적응시킴.
   - **추론 순수성**: 최종 산출물(`policy_best.zip`)은 **특권 정보 0%, Teacher 의존 0%, 스크립트 0%**의 순수 66D 표준 `SAC("MlpPolicy")` 1개이며, `SAC.load(..., device="cpu")` + `model.predict(obs_66d, deterministic=True)`로 동일하게 평가·실물 배포됩니다.
- **크로스-환경 CPU 이식성 수칙**:
  - 저장된 `policy_best.zip` / `policy_final.zip`은 커스텀 클래스가 없는 순수 SB3 `SACPolicy`이므로 `SAC.load(str(policy_path), env=environment, device="cpu")`로 즉시 로드됩니다.
  - 서로 다른 Python/NumPy 버전 간 피클 메타데이터 차이가 발생할 경우 `evaluate.py`의 로더는 기본 `SAC.load(..., device="cpu")` 호출 후 필요 시 `custom_objects={"observation_space": env.observation_space, "action_space": env.action_space}` 폴백을 제공하며, 배포 환경은 `requirements.txt`(`numpy==1.26.4`) 기준 버전 일치를 권장합니다.

---

## 5. `practice.md` 방식 단계별 학습 시작·검증 가이드

[docs/week11/practice.md](week11/practice.md)의 실행 순서와 검증 체크포인트를 그대로 따릅니다.

```text
환경·패키지 확인 → 소스·API·한 Step·보상 검사 (inspect_environment)
→ 5,200 Step 짧은 확인 학습 (smoke) & 평가 연결 확인
→ 600,000 Step 본 학습 (baseline, 병렬 가속)
→ DEV 30회 + Gate 0~4 평가 (CPU SAC.load) → Viewer 확인 → 공식 Seed 0~9 봉인 평가
```

### 5.1 Step 1 — 가상환경 확인 및 소스·API·보상 검사 (`practice.md` §1~§4 대응)

```bash
cd /home/yys_server/emb/so101-pure-rl-10hz
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# 1) 패키지 및 가속기 확인
python3 - <<'PY'
import torch, mujoco, gymnasium, stable_baselines3, numpy
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
print('sb3:', stable_baselines3.__version__, 'mujoco:', mujoco.__version__,
      'gymnasium:', gymnasium.__version__, 'numpy:', numpy.__version__)
print('Packages OK')
PY

# 2) Week 11 기본 환경 기준선 확인 (선택)
python3 -m week11_sac.inspect_environment

# 3) Pick-and-Place 소스 문법·API·초기 자세·한 Step·보상 합 불변식 검사
python3 -m pure_rl.inspect_environment
```

**기대 출력 확인 항목**:
- `observation: Box(-1.0, 1.0, (66,), float32)` / `action: Box(-1.0, 1.0, (6,), float32)`
- `check_env(environment, skip_render_check=True)` 통과 (`Gymnasium API OK`)
- `ZeroAction (a = 0)` 1-Step 이동 오차 `< 1e-9` 및 테스트 액션 요청/실측 Δ-Pose 출력
- `abs(sum(info["reward_terms"].values()) - reward) < 1e-12` (`Reward check OK`)
- `pytest tests/test_pure_rl_10hz.py` 단위 테스트 100% 통과

### 5.2 Step 2 — 짧은 확인 학습 (`smoke`, `practice.md` §5.1 동일 방식)

재시도 시 `outputs/smoke`만 삭제해 다른 본 학습 결과를 보존합니다. `learning_starts=5000` 이후 가중치 갱신(`gradient_updates > 0`)과 정책 저장·불러오기·평가 파이프라인을 빠르게 검증합니다.

```bash
rm -rf outputs/smoke
python3 -m pure_rl.train --run-name smoke --steps 5200 --n-envs 4 --device auto --threads 1

python3 - <<'PY'
import json
from pathlib import Path
directory = Path('outputs/smoke')
metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
assert metrics['steps_completed'] >= 5200
assert metrics['gradient_updates'] > 0
assert (directory / 'policy_final.zip').is_file()
print('Training/save OK | steps:', metrics['steps_completed'],
      'updates:', metrics['gradient_updates'])
PY

python3 -m pure_rl.evaluate --run smoke --model final --episodes 2
```

*(단일 CPU 환경 확인 시에는 `--n-envs 1 --device cpu --threads 1`로 동일 명령 실행)*

### 5.3 Step 3 — 본 학습 시작 (`baseline`, `practice.md` §5.2 동일 방식)

```bash
python3 -m pure_rl.train --run-name baseline --steps 600000 --n-envs 16 --device auto --threads 1
```

- **실시간 모니터링**: `Progress`, `rollout/ep_rew_mean`, `rollout/success_rate`, `train/actor_loss`, `train/critic_loss`, 주기적 `[VAL]`의 Clean/Std-Stress 성공률·충돌률·마진·`RMS(Δa)` 관찰 (TensorBoard: `tensorboard --logdir outputs/baseline/tensorboard`).
- **학습 종료 확인**: `Saved: .../outputs/baseline/policy_best.zip`, `Saved: .../outputs/baseline/policy_final.zip`, `outputs/baseline/metrics.json`, `outputs/latest_run.txt` 생성 확인.

### 5.4 Step 4 — 최종 평가 (`practice.md` §6.1 동일 방식 + CPU 포터블 검증)

```bash
# 1) DEV_SEEDS (100..129) 30회 Clean + Std-Stress + Hard-Stress 평가 (항상 CPU SAC.load)
python3 -m pure_rl.evaluate --run baseline --model best --mode all

python3 - <<'PY'
import json
from pathlib import Path
directory = Path('outputs/baseline')
metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
summary = json.loads((directory / 'evaluation_final/evaluation_summary.json').read_text(encoding='utf-8'))
assert metrics['gradient_updates'] > 0
print('steps:', metrics['steps_completed'], 'time(s):', round(metrics['training_seconds'], 1))
for mode, item in summary.items():
    if isinstance(item, dict) and 'success_rate' in item:
        print(f"{mode:12s}: success={item['successes']}/{item['episodes']} "
              f"({100*item['success_rate']:.1f}%), margin={item['mean_margin_mm']:+.2f} mm, "
              f"col={100*item['collision_rate']:.1f}%")
print('Evaluation OK')
PY

# 2) Gate 0~4 종합 검증 (ZeroAction, CPU/GPU 일치, 자율 복구, 실물 EGL 루프백)
python3 -m pure_rl.evaluate --run baseline --model best --gates 0,1,2,3,4
```

### 5.5 Step 5 — 학습한 정책 시각화 및 공식 봉인 평가 (`practice.md` §6.2 + 제출 영상)

```bash
# 1) 인터랙티브 Viewer (MuJoCo 자유 시점 + Top/Front, R=리셋, Space=일시정지, Q=종료)
python3 -m pure_rl.visualize --run baseline --model best

# 2) [최종 1회 한정] 공식 봉인 평가 Seed 0..9 + 1.0x 무편집 제출용 MP4 녹화
python3 -m pure_rl.evaluate --run baseline --model best --official-seeds \
    --record-mp4 outputs/baseline/official_seed0_9.mp4
```

### 5.6 CLI 옵션 ↔ SB3 API 매핑 ([lecture.md](week11/lecture.md) §2.13 대응)

| CLI 옵션 | 연결되는 위치 | 기본값 / 예시 |
|---|---|---|
| `train --run-name` | 저장 폴더 `outputs/<이름>/` (기존 폴더 보호) | `--run-name smoke` / `baseline` |
| `train --steps` | `model.learn(total_timesteps=...)` | `config.yaml` (`600000`), smoke `5200` |
| `train --seed` | `SAC(seed=...)` + 학습 환경 시드 오프셋 | `42` (환경 시드 `20000+`) |
| `train --device` | `SAC(device=...)` | `auto`, CPU 시 `cpu` |
| `train --n-envs` | `SubprocVecEnv(n_envs)` (`1`이면 단일 `Monitor`) | `16` (병렬), `1` (단일) |
| `train --threads` | `torch.set_num_threads(...)` | `1` |
| `train --no-early-stop` | `ValidationCallback` 조기 종료 비활성화 | 플래그 |
| `evaluate --run` | 정책 탐색 실행 폴더 (`latest` = `latest_run.txt`) | `--run baseline` |
| `evaluate --model` | `policy_best.zip` / `policy_final.zip` 선택 | 기본 `best` (없으면 `final` 안내) |
| `evaluate --policy` | 불러올 `.zip` 직접 경로 지정 (최우선) | `--policy outputs/.../policy_best.zip` |
| `evaluate --mode` | `clean` / `std_stress` / `hard_stress` / `dual` / `all` | `all` |
| `evaluate --episodes` | `DEV_SEEDS` 앞 N개 회차 실행 | `30` (smoke 시 `2`) |
| `evaluate --official-seeds` | 봉인 시드 `Seed 0..9` 공식 평가 개봉 | 최종 1회 전용 |
| `visualize --run / --model / --policy` | Viewer에서 실행할 정책 지정 (생략 시 초기 장면 확인) | `--run baseline --model best` |

---

## 6. 실물 ROS 2 배포 연동 (`pure_rl/real_controller.py`)

기존 실물 비전·ROS 2 어댑터(`HomographyCalibrator`, `HybridCubeVision`, `ROS2RobotBackend`, `MuJoCoStretchedTopCam`)와 연동하되, 정책 추론은 Week 11과 동일한 **표준 `SAC.load(..., device="cpu")` + `model.predict(obs_66d, deterministic=True)`** 한 줄로 연결합니다.

```text
[Ready Pose] → 5프레임 중앙값 초기 비전 관측 + 적응형 면적 임계치 교정 (0.70 × init_area, [110, 200] px)
     │
     ▼ (매 0.10 s = 10 Hz 데드라인 고정 루프, 최대 30.0 s)
  1. ROS 2 `/joint_states` (`arm_driver`, 비상 시 `/real/joint_states`) 수신 + 워치독 검사 (0.5 s)
  2. 비전 갱신:
     - `tcp_meas = FK_gripperframe(q_meas)`
     - `in_ready = (tcp_meas[0] <= 0.235 and tcp_meas[2] >= 0.120)`
     - `area_ok = det.detected and (det.contour_area_px >= effective_min_area_px)`
     - `vision.update_latch(det, tcp_meas[:2], force=(in_ready and area_ok))`
  3. 단일 1D `66D` 관측 구성 (`pure_rl/observation.py`, 시뮬과 1:1 동일)
  4. `action, _ = model.predict(obs_66d, deterministic=True)` → 6D 행동 `a_t ∈ [-1, 1]^6`
  5. 공용 안전 방패 `pure_rl/shield.py` (1~6단계) → `q_next`
  6. 0.10 s 동안 `arm_driver` 발행 주기(50 Hz = 5틱, 0.02 s 간격) 선형 보간 발행 (min-jerk 금지)
  7. 종료 판정 (시뮬 `is_success`와 1:1 정합 + 1프레임 비전 지터 일시정지 허용):
     - `retreated (d_xy >= 0.090)` AND `q_meas[5] >= 0.25` AND `vision.check_cube_in_target()` AND 프레임 이동 `< 3.0 mm`
     - `hold_steps >= 21` (검증된 2.00 s 유지) OR `elapsed_time_s >= 30.0 s` 시 종료
```

- **실물 운영 규격**:
  - 하드코딩된 빈 그립 재시도 `if` 문 **0개** (Phase C 빈 그립 섭동 학습으로 비전 언래칭 후 정책 스스로 자율 재파지).
  - 기본 드라이버: `--driver arm_driver` (`50 Hz`, `max_vel = [1.0, 1.0, 1.0, 1.5, 2.0, 2.0] rad/s`). `arm_io`는 `max_vel` 상향 설정 시에만 허용(기본 `0.35 rad/s` 기동 거부).
  - 당일 조 배정 색상은 `--color` CLI 또는 설정 YAML로 지정.

---

## 7. 제출용 시뮬레이션 영상 및 검증 게이트

### 7.1 제출 영상 규격 (`pure_rl/evaluate.py --record-mp4`)
1. **외부 고정 3/4 시점 + 탑뷰 듀얼 렌더링**: `MjvCamera(lookat=[0.31, 0.0, 0.08], distance=0.72, azimuth=140, elevation=-28)` + `top_view` 조합으로 준비 자세·인양 높이·완전 해제·밑면 안착을 육안 검증.
2. **규정 필수 HUD & 요약 화면**: 1.0× 무편집·무배속, 매 프레임 `Trial # / Seed / 경과 시간(s) / Hold 0.00~2.00s` (`hold_s = max(0, hold_steps - 1) * 0.10`), 영상 말미 10회 요약 카드(`is_success`, `is_success_rule`, 종료 원인, 전체 성공률) 삽입.

### 7.2 필수 통과 검증 게이트 (Acceptance Criteria)

행동 평활도 지표(차원당 RMS):
$$\text{RMS}(\Delta a) = \sqrt{\frac{1}{6(T-1)} \sum_{t=1}^{T-1} \|a_t - a_{t-1}\|_2^2}$$

| 게이트 | 검증 항목 | 통과 기준 |
|---|---|---|
| **Gate 0 (RL 진정성)** | `ZeroAction (a = 0)` 및 `RandomAction` (`Seed 100~129`) | **성공률 0.0% (0/30)**, `ZeroAction` 300스텝 `max |Δq_cmd| < 1e-9` |
| **Gate 1 (표준 SB3 CPU 이식성)** | `SAC.load(path, env=env, device="cpu")` (`custom_objects=None`) + `environment_version` 검증 + CPU vs GPU 추론 비교 | **로드 성공 & 버전 일치**, 1D `66D` 실물 센서 전용 확인, CPU/GPU 행동 차 `< 1e-5`, 3회 반복 비트 일치 |
| **Gate 2 (개발 성능)** | `Seed 100~129` (30회 × 3단계 스트레스) | Clean **≥ 96.7%** (29/30) / Std-Stress **≥ 93.3%** (28/30) / Hard-Stress **≥ 83.3%** (25/30), **Clean·Std 충돌 0% & 전 단계 모니터 충돌 0%**, Clean·Std 평균 마진 **≥ +6.0 mm** |
| **Gate 3 (자율 복구)** | 고정 9시드 `[100, 103, 106, 109, 112, 115, 118, 121, 124]` — 래칭 후 하강 시 큐브 `15 mm` 강제 이동 (스크립트 재시도 OFF) | **성공 ≥ 6/9 (≥ 66.7%, 원거리 `X > 0.30` ≥ 2회 포함)**, 30초 이내, 비정상 충돌 **0%** |
| **Gate 4 (실물 루프백 & 강체 민감도)** | ① `PureRLLoopbackBackend` (16:9→4:3 EGL 조명 ±20%, σ=8 + 적응형 임계치 + 지연 50/80 ms + `vel_scale=0.7`)<br>② 강체 정지 모사(`both_jaws` 시 `q_obs[5] = max(q_meas[5], 0.13)`) | ① 50 ms·80 ms 모두 `Seed 100~129` **≥ 93.3%** (28/30), 충돌 **0%**, **`RMS(Δa) < 0.25`**<br>② 강체 정지 모사 **≥ 90.0%** (저하 ≤ 3.3%p) |
| **Gate 5 (공식 봉인 평가)** | **`Seed 0~9` (10회, Clean DR OFF)** + 1.0× 무편집 MP4 | **8~10/10 (목표 10/10)** (`is_success`, `is_success_rule` 병기), 전 회차 30초 이내·무충돌 |

---

## 8. 파일 구조 및 구현 로드맵 (Week 11 구조 1:1 정렬)

Week 11 기본 패키지(`week11_sac/`, `config.yaml`, `models/`)를 기준선으로 보존하면서, Pick-and-Place용 `pure_rl/` 패키지를 `week11_sac/`와 1:1 대응되는 모듈 구조로 구현합니다.

```text
so101-pure-rl-10hz/
├── config.yaml                 # Week 11 기본 설정
├── requirements.txt            # Week 11 기준 의존성
├── models/                     # Week 11 원본 푸시 씬·로봇 모델 (무수정)
├── models_pick_place/          # Advanced Pick-and-Place 원본 씬·그리퍼 충돌 메쉬 모델 (무수정)
├── week11_sac/                 # Week 11 기본 SAC 패키지 (기준선)
├── docs/
│   ├── pure_rl_10hz_design.md  # 본 설계서 (Week 11 기준 100% 순수 연속 RL)
│   ├── project_plan.md         # 텀프로젝트 계획서
│   ├── TERM_PROJECT.pdf        # 텀프로젝트 규정
│   └── week11/                 # Week 11 수업·실습 원문 (lecture.md, practice.md)
├── pure_rl/                    # [구현 대상] 10 Hz 6-DOF Pick-and-Place 순수 SAC 패키지
│   ├── __init__.py
│   ├── config.yaml             # 단일 YAML 설정 (task, reward, curriculum, training, evaluation)
│   ├── kinematics.py           # 6-DOF 해석적 IK 및 SceneMonitor
│   ├── shield.py               # 공용 안전 방패 1~6단계 (시뮬·실물 공용)
│   ├── observation.py          # ObservationBuilder — 단일 1D Box(-1, 1, (66,), float32)
│   ├── reward.py               # Φ(s) ∈ [0, 6] 단조 잠재함수 차분 + 마일스톤 + 품질 + 안전 + CAPS
│   ├── env.py                  # PureRLPickPlace10HzEnv (6D Δ-Pose, 66D obs, 무허점 판정, Mixed-Stage 커리큘럼)
│   ├── inspect_environment.py  # Week 11 대응: check_env + 초기 배치 + 한 Step + ZeroAction + reward terms 합 검사
│   ├── train.py                # Week 11 대응: 표준 SB3 SAC("MlpPolicy") + Curriculum/Progress/Validation/Checkpoint 콜백
│   ├── evaluate.py             # Week 11 대응: CPU SAC.load + environment_version 검증 + Gate 0~5 + MP4
│   ├── visualization.py        # Top/Front/3/4 카메라 오버레이 렌더러
│   ├── visualize.py            # Week 11 대응: MuJoCo 자유 시점 + Top/Front Viewer (R/Space/Q)
│   └── real_controller.py      # PureRLRealController (표준 SAC.load CPU 추론 + 실물 ROS 2 연동)
└── tests/
    └── test_pure_rl_10hz.py    # 환경·판정·방패·66D 관측·보상 합·Mixed-Stage 공짜보상 차단·ZeroAction·CPU SAC.load 단위 테스트
```

### 단계별 구현·검증 체크리스트 (`practice.md` §8 완료 체크 대응)
- [ ] **Step 1 (환경·방패·관측·보상 구현)**: `config.yaml`, `kinematics.py`, `shield.py`, `observation.py`, `reward.py`, `env.py`(Mixed-Stage 커리큘럼 포함), `inspect_environment.py` 구현 및 `python3 -m pure_rl.inspect_environment` + `pytest tests/test_pure_rl_10hz.py` 100% 통과.
- [ ] **Step 2 (표준 SAC 학습·평가·시각화 연결)**: `train.py`, `evaluate.py`, `visualization.py`, `visualize.py`, `real_controller.py` 구현 (표준 `SAC("MlpPolicy")` & `SAC.load(..., device="cpu")`).
- [ ] **Step 3 (짧은 확인 학습 `smoke`)**: `python3 -m pure_rl.train --run-name smoke --steps 5200 --n-envs 4 --device auto` 실행 → `metrics.json`(`steps_completed >= 5200`, `gradient_updates > 0`, `policy_final.zip`) 및 `evaluate --run smoke --episodes 2` 통과 확인.
- [ ] **Step 4 (본 학습 `baseline`)**: `python3 -m pure_rl.train --run-name baseline --steps 600000 --n-envs 16 --device auto` 실행 → `policy_best.zip`·`policy_final.zip`·`metrics.json` 확보.
- [ ] **Step 5 (Gate 0~4 및 Viewer 검증)**: `evaluate --run baseline --model best --gates 0,1,2,3,4` 전 항목 통과 및 `visualize --run baseline --model best` 동작 확인.
- [ ] **Step 6 (공식 봉인 평가 & 실물 연동)**: `Seed 0~9` 1회 평가 + 1.0× 무편집 MP4 녹화 및 410호 현장 `arm_driver` 적용.
