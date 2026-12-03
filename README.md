# SO-101 Advanced Pick-and-Place — 순수 RL (20 Hz)

SO-101 로봇팔로 큐브를 집어 목표 위치에 놓는 텀프로젝트(Advanced Pick-and-Place) 저장소입니다.
스크립트 동작이나 사전 계산 궤적 없이 정책이 모든 행동(EEF xyz 변화량 + 손목·그리퍼 관절 변화량)을 냅니다.

- **제어 주기:** 20 Hz(한 스텝 50 ms, 에피소드 600 step = 30 s). 저장소 이름의 `10hz`는 예전 설계의 흔적이며, 현재 설계는 20 Hz입니다.
- **학습:** week11 하이퍼파라미터의 SB3 `SAC("MlpPolicy")`. 교사는 특권 관측 85D로 학습하고(Go-Explore 방식 학습 리셋), DAgger로 학생(57D, 실물 배포용)에 증류합니다.
- **보상:** `pure_rl/config.yaml`의 `reward_version` 기본값은 v19입니다. v16 수정판의 접근 항과 정식 lift 전 공중 파지 substep 비율을 사용합니다. 개방 비율을 반영한 접근 실험은 `reward_version: v18`로 선택합니다.
- **제약:** `docs/TERM_PROJECT.pdf`와 교수님 답변(`docs/KakaoTalk_261202_001003.jpg`)만 따릅니다. 설계 근거는 `docs/redesign_plan.md`에 있습니다.

## 디렉터리 구조

```text
so101-pure-rl-10hz/
├── pure_rl/                    # 현재 구현 (20 Hz 환경·학습·평가·배포)
│   ├── config.yaml             # 학습·평가·DAgger 설정 (자원 설정 포함)
│   ├── env.py, action.py, observation.py, judge.py, reward.py   # 환경, 행동(IK), 관측, 판정, 보상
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
    ├── redesign_plan.md        # 현재 설계와 학습 계획, 실행 기록
    ├── NEXT_RUN.md             # 다음 학습 실행 안내 (환경 준비, 명령, 확인 방법)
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

학습 명령, 자원 설정, 진행 확인 방법은 **[docs/NEXT_RUN.md](docs/NEXT_RUN.md)** 를 봅니다.

## 주요 진입점

| 명령 | 용도 | 주요 옵션 |
|---|---|---|
| `python -m pure_rl.train` | SAC 학습 | `--obs-mode {actor,privileged}`, `--seed`, `--run-name`, `--steps`, `--val-offset`, `--n-envs`, `--threads`, `--device`, `--config` |
| `scripts/run_round.sh teacher` | 교사 학습(`--obs-mode privileged`) | `--seed`(반복 가능), `--run-name`, `--config`, `--n-envs`, `--val-offset` |
| `python -m pure_rl.distill` | DAgger 증류 | `--teacher <zip>`(필수), `--run-name`(필수), `--iterations`, `--episodes-per-iter`, `--eval-episodes` |
| `python -m pure_rl.evaluate` | DEV 평가, Gate, 최종 영상 | `--run`, `--model {best,final,converged}`, `--mode {clean,latency,all}`, `--gates 0,1,2,4`, `--official-seeds`, `--record-mp4`, `--config` |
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
