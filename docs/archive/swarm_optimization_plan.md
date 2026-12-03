# `/swarm` 기반 10 Hz 순수 연속 RL 최적화·학습·검증 실행 계획서

> **목적**: `/home/yys_server/emb/so101-pure-rl-10hz` 저장소에서 `/swarm` 멀티 에이전트 체제로 **① 최근 Claude CLI 수정사항 확인 → ② 제약 사항 내 성능 최적화 수정(외부 `claude` CLI 전담) → ③ 최적 전략 재학습(Fresh vs Resume 선택) → ④ Gate 0~4 종합 평가 → ⑤ 의도 일치 감사 및 미달 시 원인 분석·개선 루프**를 체계적으로 수행하기 위한 계획서.

---

## 1. 현재 저장소 기준선 (시작 전 현황)

### 1.1 최근 Claude CLI 수정·추가 내역 (미커밋 상태, 우선 확인 대상)
- **수정**: `pure_rl/evaluate.py` (`+134 / -63` — Gate 0~5 통합 및 영상 녹화 연계)
- **신규 추가**:
  - `pure_rl/gates.py` (Gate 0~5 검증 및 설계서 §7.2 통과 기준 구현)
  - `pure_rl/visualization.py`, `pure_rl/visualize.py` (Top/Front/외부 3/4 오버레이·Viewer·MP4)
  - `pure_rl/real_controller.py`, `real_deploy/` (`homography_calib.py`, `hybrid_vision.py`, `ros2_backend.py`, `config/`)
  - `tests/test_gates_and_deploy.py` (Gate·루프백·시각화 단위 테스트)
- **현재 테스트 상태**: `pytest tests/` **15/15 PASS** (`test_pure_rl_10hz.py` 8개 + `test_gates_and_deploy.py` 7개)

### 1.2 1차 학습(`outputs/baseline`, `188,384 steps` 중단) 핵심 진단 요약
- `soft_drop_release`: **95.6% 성공** (`rew = +6.5`, `len = 35.6`)
- `above_target`: **10.3% 성공** (`rew = -52.7`), `grasped_lifted`: **0.0%** (`place 24.2%`, `rew = -51.5`)
- `pre_grasp` / `ready`: **인양 `0.0%`** (`grasp 2.0~3.5%`, `rew = -31.2`)
- **3대 병목 원인**:
  1. **보상 역전**: `ready` 공중 정지(`-31.2`)가 `grasped_lifted`(`-51.5`)·`above_target`(`-52.7`)보다 점수가 높아 Critic이 하강·파지를 회피하도록 학습됨 (`collision -1.5/step` 과도 + 낙하 패널티 누적).
  2. **엔트로피 조기 붕괴**: `soft_drop_release` 빠른 수렴으로 `ent_coef`가 `0.1 → 0.004`로 급락해 앞 단계 탐색 중단.
  3. **긴 실패 호라이즌(`300 steps`)**: `188k` 스텝 동안 완료 에피소드가 `748회`에 불과해 파지 탐색 시도 횟수 절대 부족.

---

## 2. 절대 준수 제약 사항 (전 워커·Claude CLI 공통 불변 규칙)

1. **`TERM_PROJECT.pdf` Advanced 규정**:
   - `models/`, `models_pick_place/` 원본 XML·메쉬·물리 파라미터 **절대 수정 금지** (DR은 메모리상 임시 섭동만 허용, Clean 평가는 100% 명목값).
   - **`Seed 0~9` 절대 봉인**: 개발·튜닝·모델 선정·중간 평가에서는 오직 `DEV_SEEDS (100..129)`만 사용 (`--official-seeds`는 최종 확정 후 사용자 승인 시 단 1회만 개봉).
   - 무허점 판정 유지: 비접촉 `ready` 시작, 유효 인양(2스텝)·밀기 리셋·밑면 전체 `50×50 mm` 안착·완전 해제(`q_grip ≥ 0.25`, 비접촉, `≥ 35 mm`)·비가림 후퇴(`≥ 90 mm`)·2.00초(21스텝) 유지·30.0초 상한.
2. **교수님 지도 기준 ([KakaoTalk_261202_001003.jpg](KakaoTalk_261202_001003.jpg))**:
   - **RL 정책이 매 스텝 직접 `joint state` 또는 `EE pose (+ 그리퍼 개폐)`를 출력하고 IK로 추종하는 방식만 인정.**
   - 전통적 제어 및 전통적 제어 + Residual RL 금지 (`ZeroAction (a = 0)` 성공률 `0.0%` 유지, `SafetyShield` 과제 로직 `0%`, 평가 시 `ik_projected` 비율 최소화 확인).
   - **보조보상 설계·커리큘럼 학습·특권정보 전문가 증류(Privileged Teacher → 66D Student)**는 공식 허용된 전략으로 적극 활용 가능.
3. **Week 11 표준 호환성 ([pure_rl_10hz_design.md](pure_rl_10hz_design.md))**:
   - 최종 배포 정책은 커스텀 정책/알고리즘 클래스가 없는 **표준 SB3 `SAC("MlpPolicy")`** `.zip` 파일 (단일 1D `66D` 실물 센서 전용 관측, CPU `SAC.load(..., device="cpu")` + `model.predict(..., deterministic=True)` 100% 호환, `environment_version` 검증 통과).
4. **코드 수정 위임 원칙 (핵심 운영 규칙)**:
   - **모든 소스코드·설정·테스트 파일 수정은 반드시 외부 `claude` CLI (`/home/yys_server/.local/bin/claude`)에게 위임**합니다 (AGY 내장 모델·워커가 직접 소스 파일을 편집하지 않음).
   - 실행 형식:
     ```bash
     cd /home/yys_server/emb/so101-pure-rl-10hz
     /home/yys_server/.local/bin/claude -p --permission-mode acceptEdits "<구체적 수정 명세 및 제약 조건>"
     ```
   - 파일 충돌 방지를 위해 **동시에 단 1개의 `claude` CLI 작업만 실행**(직렬 수정)하며, 수정 직후 반드시 `git diff` 검토 + `python -m pure_rl.inspect_environment` + `pytest tests/` 통과 확인 후 커밋합니다.

---

## 3. `/swarm` 팀 편성 및 역할 분담

| 워커 이름 | Workspace | 핵심 소유 영역 | 완료 조건 (Done) |
|---|---|---|---|
| **`coordinator`** (메인) | `inherit` | 전체 단계 게이트 판정, Fresh vs Resume / Track 1 vs Plan B 결정, 사용자 최종 보고 | Gate 0~4 목표 달성 또는 원인·개선안 문서화 완료 |
| **`auditor`** | `inherit` | ① 최근 Claude CLI 미커밋 수정사항 정밀 리뷰·의도 검증, ② 매 수정·평가 후 규정/교수님 기준/무허점 판정/CPU 호환 감사 | 감사 리포트(PASS/FAIL + 결함 목록) 보드 보고 |
| **`claude-runner`** | `inherit` | **유일한 코드 수정 게이트키퍼** — 분석/설계 스펙을 외부 `/home/yys_server/.local/bin/claude -p`로 전달해 구현·검증·커밋 | `claude` CLI 실행 완료 + `git diff` 요약 + `inspect_environment` & `pytest` 100% PASS |
| **`trainer`** | `inherit` | `smoke` 확인 → 본 학습(Fresh / Resume / Plan B 증류·파인튜닝) 실행, 중간 로그·텐서보드 감시, 완료 후 Gate 0~4 평가 실행 | 학습 완료(`metrics.json`, `policy_best.zip`) + `Gate 0~4` 결과표 보고 |
| **`analyst`** | `inherit` | `training.monitor.csv` · `evaluations/history.csv` · `evaluation_episodes.csv` 정량 분석, 실패 모드 분류, 다음 개선 스펙 작성 | 실패 원인 분해표 + 구체적 수정 명세서(`claude-runner` 입력용) 작성 |

> **직렬화 락 규칙**: `trainer`가 학습을 실행 중일 때는 `claude-runner`가 소스 파일을 수정하지 않습니다. (`auditor`·`analyst`의 읽기/분석 작업은 병렬 수행 가능)

---

## 4. 단계별 실행 파이프라인 (Phase 1 ~ Phase 5)

### Phase 1 — 최근 Claude CLI 수정사항 확인 및 기준선 커밋
1. `auditor`가 현재 미커밋 파일(`pure_rl/evaluate.py`, `gates.py`, `real_controller.py`, `visualization.py`, `visualize.py`, `real_deploy/`, `tests/test_gates_and_deploy.py`)을 [pure_rl_10hz_design.md](pure_rl_10hz_design.md) 및 규정과 대조 감사:
   - `models/`·`models_pick_place/` 무수정 확인
   - `Seed 0~9` 봉인 강제 및 `environment_version` 엄격 검사 확인
   - `real_controller.py`가 표준 `SAC.load(..., device="cpu")` + `predict(obs_66d, deterministic=True)`만 쓰는지, 하드코딩 재시도 `if`문이 없는지 확인
   - `gates.py`의 Gate 0~5 임계치·판정 로직 검증
2. 결함이 있으면 `claude-runner`가 외부 `claude` CLI로 즉시 보정, 이상 없으면 `pytest tests/` 전체 통과 확인 후 깔끔하게 Git 커밋(기준선 확보).

### Phase 2 — 제약 사항 내 성능 최적화 수정 (`claude` CLI 위임)
`analyst`의 1차 `baseline` 진단 결과를 바탕으로 아래 **최적화 수정 명세**를 `claude-runner`가 외부 `claude` CLI로 구현합니다.

#### ① 공통 필수 개선 (보상 역전·탐색 붕괴·호라이즌 해결)
1. **보상 역전 완전 해소 (`pure_rl/reward.py`, `config.yaml`)**:
   - `robot_floor`(바닥 미세 스침)와 `monitor_hit` / `other_obstacle` 충돌 패널티를 분리: `monitor_hit`은 `-1.5` 유지, `robot_floor`는 학습 초기 파지 하강을 위축시키지 않도록 `-0.20` 수준으로 완화(단, 평가 지표의 `collision_rate`·`robot_floor_rate`는 기존대로 엄격 0% 판정 유지!).
   - 파지·인양·운반·안착 진행 단계의 기대 Return이 `ready` 공중 정지 Return보다 **항상 명백히 높도록** 보상 스케일·종료 보너스 정합 검증(단위 테스트에 "성공 궤적 Return >> 인양 후 실패 Return > 파지 접근 Return > 공중 정지 Return" 불변식 추가).
2. **학습 호라이즌 단축 (`pure_rl/env.py`, `config.yaml`)**:
   - 학습(`eval_mode=False`) 시 리셋 스테이지별 최대 스텝 차등 적용(예: `ready: 140`, `pre_grasp: 90`, `grasped_lifted: 100`, `above_target: 80`, `soft_drop_release: 60`) → 동일 스텝 예산에서 **에피소드 시도 횟수 2.5~3배 확대**.
   - 평가(`eval_mode=True`)는 규정 그대로 **`max_steps = 300` (30.0초)** 유지.
3. **엔트로피 붕괴 방지 + 성과 기반 커리큘럼 (`pure_rl/train.py`, `config.yaml`)**:
   - 자동 엔트로피 하한 보호 또는 `target_entropy` 완화(`-6.0 → -3.5 ~ -4.0`)로 앞 단계 탐색 유지.
   - 고정 스텝 비율로 무작정 `Phase B`로 넘기지 않고, **`StageMonitorCallback`의 스테이지별 성공률 게이트**로 커리큘럼 전진(예: `soft_drop ≥ 80%` → `above_target ≥ 70%` → `grasped_lifted ≥ 70%` → `pre_grasp ≥ 60%` 확인 후 `ready` 비율 확장 및 DR 램프업).

#### ② 고성능 2트랙 전략 (시간 무관, 최고 성능 추구)
- **Track 1 (순수 66D 온라인 표준 SAC)**: 위 ① 개선 적용 후 `200k` 체크포인트까지 `stage_ready/lift_rate` 및 `pre_grasp` 성공률 돌파 여부 확인.
- **Track 2 (교수님 허용 Plan B — 특권정보 Teacher `91D` SAC → 66D Student DAgger 증류 → 온라인 DR SAC 파인튜닝)**:
  - Track 1이 `200k` 시점에서도 `pre_grasp → lift`가 정체(`lift_rate < 30%`)되거나, 더 높은 최종 성능(Clean ≥ 96.7%, Std-Stress ≥ 93.3%, Hard-Stress ≥ 83.3%)이 필요할 경우 `claude` CLI로 Plan B 파이프라인 구현:
    1. `PureRLPickPlace10HzEnv(obs_mode="privileged")` (`91D` = 66D + 정확 큐브 3D 좌표·속도·밑면 높이·마진·접촉 4종·인양/유지 상태·DR 파라미터)로 표준 SB3 `SAC("MlpPolicy")` **Teacher** 학습 (`95~100%` 달성).
    2. 실물 센서 전용 `66D` **표준 SB3 `SAC("MlpPolicy")` Student**에 Teacher 결정적 행동을 **DAgger**(온라인 롤아웃 + Teacher 라벨링)로 증류.
    3. 증류된 Student의 리플레이 버퍼·가중치에서 **이어서(Resume/Fine-tune)** Extended Stress DR 환경 온라인 표준 `SAC.learn()` 수행 → 최종 산출물 `policy_best.zip`은 100% 순수 `66D` 표준 SB3 `SACPolicy`.

### Phase 3 — 학습 진행 (Fresh vs Resume 선택 기준)

| 상황 | 선택 전략 | 이유 |
|---|---|---|
| 보상식·호라이즌·커리큘럼 변경 직후 (1차 `baseline` → 2차 학습) | **처음부터 학습 (Fresh)** | 1차 `baseline`의 Critic Q-함수가 보상 역전(`ready > lifted`)과 붕괴된 `ent_coef=0.004`에 오염되어 있어 이어받으면 성능 저하 |
| 동일 MDP/보상에서 후반 스텝 연장, DR 강화, 또는 Teacher→Student 증류 후 온라인 DR 적응 | **이어서 학습 (Resume / Fine-tune)** | 이미 학습된 파지·운반·해제 정책을 유지하면서 강인성·마진·자율 복구만 끌어올리는 데 최적 |

- 절차: 항상 `smoke` (`5,200 steps`) 통과 확인 → 본 학습 실행(시간 제한 없이 충분한 스텝 예산, `600k ~ 1,200k+`) → `trainer`가 주기적 `[VAL]` 로그를 모니터링해 정체·발산 시 즉시 `analyst`에게 보고.

### Phase 4 — 종합 평가 (Gate 0~4, `Seed 0~9` 봉인 유지)
`trainer`가 완료된 `policy_best.zip`에 대해 `pure_rl/evaluate.py` + `pure_rl/gates.py`로 전 항목 정량 평가 수행:
- **Gate 0**: `ZeroAction` & `RandomAction` `0.0% (0/30)`, `max |Δq_cmd| < 1e-9`
- **Gate 1**: CPU `SAC.load(..., device="cpu")` (`custom_objects=None`), `environment_version` 일치, CPU/GPU 행동 차 `< 1e-5`, 반복 비트 일치
- **Gate 2**: `DEV_SEEDS (100..129)` Clean (목표 `≥ 96.7%`, 충돌 `0%`, 마진 `≥ +6.0 mm`), Std-Stress (`≥ 93.3%`, 충돌 `0%`), Hard-Stress (`≥ 83.3%`, 모니터 충돌 `0%`)
- **Gate 3**: 9시드 빈 그립 자율 복구 (`≥ 6/9`, 원거리 `X > 0.30` ≥ 2회, 비정상 충돌 `0%`)
- **Gate 4**: EGL 16:9→4:3 루프백 50 ms & 80 ms (`≥ 93.3%`, 충돌 `0%`, `RMS(Δa) < 0.25`) + 강체 `q5` 민감도 (`≥ 90.0%`)

### Phase 5 — 의도 일치 검증 + 미달 시 원인 분석·개선 반복 루프
1. **`auditor` 의도·규정 최종 점검**:
   - 코드가 설계 의도대로 작성되었는지(규정 위반·치팅·하드코딩·`ik_projected` 과다 개입·`Seed 0~9` 누출 여부) 최종 체크.
2. **성능 미달 시 반복 루프 (최대 목표 달성까지)**:
   - `analyst`가 `evaluation_episodes.csv`와 `training.monitor.csv`에서 실패 회차별 병목(접근/정렬/파지/인양/운반/소프트드롭/해제/후퇴/충돌, 스폰 X·Y·yaw 분포, `ik_projected`, `rms_da`)을 정량 분해 → 개선안 설계.
   - `coordinator` 승인 → `claude-runner`가 외부 `claude` CLI에 수정 위임 → `pytest` & 커밋 → `trainer` 재학습(Fresh 또는 Resume) → `Gate 0~4` 재평가.
3. **종료 보고**:
   - 최종 결과표(Gate 0~4 전 항목, 이전 회차 대비 개선폭), 적용된 커밋 목록, 감사 통과 여부, 그리고 공식 봉인 평가(`Seed 0~9` + MP4 녹화) 실행 준비 완료 여부를 요약 보고.
