# SO-101 10 Hz Pure RL Pick-and-Place (Week 11 표준 SAC 기반)

Week 11 표준 Stable-Baselines3 `SAC("MlpPolicy")` 구조·실습 흐름을 기반으로 SO-101 Advanced Pick-and-Place 과제를 100% 순수 연속 RL로 구현하기 위한 독립 저장소입니다.

## 디렉터리 구조

```text
so101-pure-rl-10hz/
├── config.yaml                 # Week 11 기본 설정
├── requirements.txt            # Python 패키지 의존성
├── models/                     # Week 11 기본 MuJoCo 모델 (무수정)
├── models_pick_place/          # Advanced Pick-and-Place MuJoCo 모델 (무수정)
├── week11_sac/                 # Week 11 기본 SAC 패키지 (기준선)
└── docs/
    ├── redesign_plan.md        # 현재 재설계 계획
    ├── TERM_PROJECT.pdf        # 텀프로젝트 규정
    ├── archive/                # 이전 설계서·계획서 (pure_rl_10hz_design.md, project_plan.md 등)
    └── week11/                 # Week 11 수업·실습 문서 (lecture.md, practice.md)
```

## 빠른 시작 (Week 11 기준선 확인)

```bash
export PYTHONDONTWRITEBYTECODE=1
python3 -m week11_sac.inspect_environment
python3 -m week11_sac.train --run-name smoke --steps 5200 --device cpu --threads 1
python3 -m week11_sac.evaluate --run smoke --episodes-per-scenario 2
```

이전 `pure_rl/` 설계서는 [docs/archive/pure_rl_10hz_design.md](docs/archive/pure_rl_10hz_design.md), 현재 계획은 [docs/redesign_plan.md](docs/redesign_plan.md)를 참고하세요.
