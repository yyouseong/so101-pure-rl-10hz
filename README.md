# SO-101 Advanced Pick-and-Place — 순수 RL (20 Hz)

SO-101 로봇팔로 큐브를 집어 목표 위치에 놓는 텀프로젝트(Advanced Pick-and-Place) 저장소입니다.
스크립트 동작이나 사전 계산 궤적 없이 정책이 모든 행동(EEF xyz 변화량 + 손목·그리퍼 관절 변화량)을 냅니다.

- **제어 주기:** 20 Hz(한 스텝 50 ms, 에피소드 600 step = 30 s). 저장소 이름의 `10hz`는 예전 설계의 흔적이며, 현재 설계는 20 Hz입니다.
- **학습:** week11 하이퍼파라미터의 SB3 `SAC("MlpPolicy")`. 교사는 특권 관측 85D로 학습하고(Go-Explore 방식 방문 상태 리셋, 2단계 저장은 파지 재확인 후), DAgger로 학생(57D, 실물 배포용)에 증류합니다.
- **보상:** 4단계 단계 보상 `L = (단계 + 그 단계 항의 평균) / 4`(매 스텝 ≥ 0)에 성공 +100, 장애물 충돌·작업 영역 이탈 −100을 더합니다. 바닥 접촉은 감점 없이 에피소드만 끝냅니다. 사용하는 버전은 `pure_rl/config.yaml`의 `reward_version`이 정하며 기본값은 **v21**입니다(설정이 없을 때 쓰는 `reward.py`의 `REWARD_VERSION`도 v21입니다). v21은 정식 lift 전 파지를 "두 집게가 큐브에 닿고, 같은 물리 샘플에서 큐브가 집게 쐐기 안에 있는" substep만으로 셉니다. `v20`, `v20-fit`, `v19`, `v18`도 고를 수 있습니다(`REWARD_VERSIONS`). 버전별 내용과 실행 기록은 `docs/NEXT_RUN.md`에 있습니다.
- **학습 장소:** 학습은 사용자의 다른 PC에서 CPU로만 돌립니다(이 128코어 서버가 아님). env worker 고정 코어는 `(seed + rank + core_offset) mod 코어 수`입니다.
- **제약:** `docs/TERM_PROJECT.pdf`와 교수님 답변(`docs/KakaoTalk_261202_001003.jpg`)만 따릅니다. 설계 근거는 `docs/redesign_plan.md`에 있습니다.

## 디렉터리 구조

```text
so101-pure-rl-10hz/
├── pure_rl/                    # 현재 구현 (20 Hz 환경·학습·평가·배포)
│   ├── config.yaml             # 학습·평가·DAgger 설정 (자원 설정 포함)
│   ├── env.py, action.py, observation.py, judge.py, reward.py   # 환경, 행동(IK), 관측, 판정, 보상
│   ├── kinematics.py           # 집게 쐐기·옆면 거리 등 보상·판정 형상 함수
│   ├── diagnose_grasp.py       # 파지 진단 (같은 샘플 감싼 파지, lift 실패 원인)
│   ├── train.py                # 교사/학생 SAC 학습
│   ├── distill.py              # 교사 → 학생 DAgger 증류
│   ├── evaluate.py, gates.py   # DEV 평가, Gate 0–5, 최종 영상
│   ├── visualize.py            # MuJoCo 뷰어로 정책 보기
│   └── real_controller.py      # 실물 실행 / MuJoCo loopback
├── real_deploy/                # 실물 어댑터: ROS 2 backend, 하이브리드 비전(YOLO+HSV), 호모그래피 보정, config/
├── scripts/run_round.sh        # teacher / distill / gates 실행 래퍼
├── tests/                      # pytest
├── week11_sac/                 # week11 기본 SAC 패키지 (기준선, 무수정)
├── config.yaml                 # week11 기준선 설정
├── models/                     # week11 기본 MuJoCo 모델 (무수정)
├── models_pick_place/          # Advanced Pick-and-Place MuJoCo 모델 (무수정)
├── requirements.txt
└── docs/
    ├── TERM_PROJECT.pdf        # 텀프로젝트 규정 (구속 조건)
    ├── KakaoTalk_261202_001003.jpg  # 교수님 답변 (구속 조건)
    ├── redesign_plan.md        # 재설계 원칙과 설계 근거, 학습 계획 (맨 위 상태 메모 참고)
    ├── NEXT_RUN.md             # 현재 실험(v21)과 실행 안내, 이전 실행 기록
    ├── week11/                 # week11 수업·실습 문서 (lecture.md, practice.md)
    └── archive/                # 이전 설계서·계획서 (참고용, 현재 설계와 다름)
```

`outputs/`(학습 결과, 로그, MJCF 캐시)는 git에 포함하지 않습니다.

## 빠른 시작

```bash
pip install -r requirements.txt pytest
MUJOCO_GL=egl PYTHONPATH=. python -m pytest -q tests
python -m pure_rl.inspect_environment           # 관측·행동 공간 확인
```

학습 명령, 자원 설정, 진행 확인 방법, 현재 실험(v21)은 **[docs/NEXT_RUN.md](docs/NEXT_RUN.md)** 를 봅니다. 검증 지표 중 v21의 핵심은 `same_sample_enclosed_grasp_rate`입니다.

## 주요 진입점

| 명령 | 용도 | 주요 옵션 |
|---|---|---|
| `python -m pure_rl.train` | SAC 학습 | `--obs-mode {actor,privileged}`, `--seed`, `--run-name`, `--steps`, `--val-offset`, `--n-envs`, `--threads`, `--core-offset`, `--device`, `--config` |
| `scripts/run_round.sh teacher` | 교사 학습(`--obs-mode privileged`) | `--seed`(반복 가능), `--run-name`, `--config`, `--n-envs`, `--val-offset` |
| `python -m pure_rl.distill` | DAgger 증류 | `--teacher <zip>`(필수), `--run-name`(필수), `--iterations`, `--episodes-per-iter`, `--eval-episodes` |
| `python -m pure_rl.evaluate` | DEV 평가, Gate, 최종 영상 | `--run`, `--model {best,final,converged}`, `--mode {clean,latency,all}`, `--gates 0,1,2,4`, `--official-seeds`, `--record-mp4`, `--config` |
| `python -m pure_rl.diagnose_grasp` | 파지 진단(`grasp_summary.json`, `grasp_episodes.csv`) | `--policy <zip>`(필수), `--out`(필수), `--config`, `--seeds`, `--modes` |
| `python -m pure_rl.visualize` | 정책 보기 | `--run`, `--model`, `--seed`(≥ 100), `--no-gui`, `--save-png` |
| `python -m pure_rl.real_controller` | 실물 실행 | `--sim-loopback`(기본) / `--dry-run` / `--real`, `--run`, `--model`, `--policy` |

`scripts/run_round.sh distill ...`은 `pure_rl.distill`을, `scripts/run_round.sh gates ...`은 `pure_rl.evaluate --gates 0,1,2,4`를 실행합니다.

seed 규칙: 학습 ≥ 20000, 검증 DEV 100–129, seed 0–9는 최종 영상에만 씁니다.

## week11 기준선

```bash
python3 -m week11_sac.inspect_environment
python3 -m week11_sac.train --run-name smoke --steps 5200 --device cpu --threads 1
python3 -m week11_sac.evaluate --run smoke --episodes-per-scenario 2
```
