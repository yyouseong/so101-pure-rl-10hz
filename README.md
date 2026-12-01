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
    ├── pure_rl_10hz_design.md  # Week 11 기준 100% 순수 연속 RL 설계서
    ├── project_plan.md         # 텀프로젝트 계획서
    ├── TERM_PROJECT.pdf        # 텀프로젝트 규정
    └── week11/                 # Week 11 수업·실습 문서 (lecture.md, practice.md)
```

## 빠른 시작 (Week 11 기준선 확인)

```bash
export PYTHONDONTWRITEBYTECODE=1
python3 -m week11_sac.inspect_environment
python3 -m week11_sac.train --run-name smoke --steps 5200 --device cpu --threads 1
python3 -m week11_sac.evaluate --run smoke --episodes-per-scenario 2
```

상세 설계 및 향후 `pure_rl/` 구현·학습 절차는 [docs/pure_rl_10hz_design.md](docs/pure_rl_10hz_design.md)를 참고하세요.
