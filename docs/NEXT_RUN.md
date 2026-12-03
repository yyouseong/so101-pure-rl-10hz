# 다음 학습 실행 안내 (branch `redesign-20hz`)

다른 컴퓨터에서 이어서 학습하기 위한 메모입니다. 설계 전체는 `docs/redesign_plan.md`를 봅니다.

## 지금 상태 (2026-12-03)
- 20 Hz, week11 행동 구조(EEF xyz → week11 IK, 손목·그리퍼 관절 직접), SB3 SAC.
- 교사는 특권 관측(`--obs-mode privileged`, 85D)으로 학습하고, 이후 DAgger로 학생에게 증류합니다.
- 학습 시작: 준비 자세 또는 "정책이 단계에 처음 들어간 순간의 저장 상태"(Go-Explore)에서 균등하게 시작합니다.
  `pure_rl/config.yaml`의 `training.visited_state_resets: true`. 검증·Gate·최종 영상은 항상 준비 자세에서 시작합니다.
- 준비 자세: week6 lecture.md FK 예시 관절값(0, -0.80, 0.60, 1.20, 0)과 week11 그리퍼 0.2 rad.

## 보상 (pure_rl/reward.py, REWARD_VERSION v12)
`r = k·(Φ(s') − Φ(s)) ± 100 + 놓은 뒤 밀림 감점`, k = 10. 진행은 한 번 받고 되갚지 않습니다(PBRS 아님, 이유는 계획서 B5). 로봇이 바닥에 닿으면 실패(−100)로 종료합니다(평가에서 충돌과 같음, v12).

| 단계 | 진행도 항 (각 0~1, 평균 × 0.5) |
|---|---|
| 0 접근 | `approach` = 1 − e / 시작 때 e, e = 큐브 중심에서 두 집게 site를 잇는 선분까지 거리(집게 사이에 있을 때만 0, 0에서 자르지 않음) |
| 1 잡기 | `squeeze` = 잡은 각도에서 닫힘 한계 쪽으로 더 닫은 비율, `align` = 닫힘 축과 가장 가까운 옆면 법선 사이 각 θ의 cos 2θ |
| 2 운반 | `carry` = 목표 지점 거리 감소율, `grip_hold` = 그리퍼 안 큐브 순이동 |
| 3 놓기 | `opening` = 놓인 순간 각도부터 그리퍼 열린 비율 |
| 4 물러나기 | `visibility`, `hold` |

## 이전 실행에서 본 것
- week11 준비 자세에서는 TCP가 큐브 높이에서 출발하고, 집게가 위아래로 벌어지는 방향이었습니다. 잡기는 나왔지만 들 수 없는 자세였고 lift는 0%였습니다.
- 바닥 감점 도입 후 검증 바닥 접촉은 50–90%에서 7–33%로 줄었습니다.
- v10(300k): 접근은 배웠지만(최소 거리 36 mm) 벌린 그리퍼를 바닥에 눕혀 충돌 거부 상태로 멈췄습니다. v11에서 접근 항과 충돌 재시도를 고쳤습니다.
- v11(300k): 그리퍼를 끝까지 벌리고 집게 하나를 바닥에 댄 채 머물렀습니다(검증 충돌 97%). v12에서 접근 항을 선분 거리로 바꾸고 바닥 접촉을 실패로 했습니다.
- 이전 서버에서 학습 속도는 실행당 약 100–150 step/s였고, gradient 업데이트(UTD 1)가 병목입니다.

## 실행 (이 PC: i7-12700, WSL 7.6 GB)
```bash
pip install -r requirements.txt pytest
PYTHONPATH=. python -m pytest -q tests            # 81개 통과 확인
scripts/run_round.sh teacher --seed 20000         # 교사는 한 번에 하나
```
- 실행당 CPU 학습(torch 스레드 4), env 12개, 검증 워커 2개를 씁니다. 약 200 step/s라서 3M step에 검증 포함 약 4.7시간이 걸립니다.
- 3M 버퍼(약 2.1 GB) 때문에 교사는 하나씩 돌립니다. `--seed`를 여러 번 주면 동시에 실행되어 메모리가 넘칩니다.
- 다음 seed는 n_envs(12) 간격으로 줍니다: 20000 → 20012 → 20024.
- 판단 시점: 30만 step(잡기와 lift가 나오는지), 1M step(lift < 10%면 중단). 조기 종료는 검증 성공 100%일 때만 합니다.
- 진행 확인: `grep Progress outputs/<run>.log | tail -1`, 검증은 `outputs/<run>/evaluations/history.csv`.
- 자원 설정의 근거는 `docs/redesign_plan.md` E4에 있습니다.
