# 다음 학습 실행 안내 (branch `redesign-20hz`)

학습 실행 메모입니다. 설계 전체는 `docs/redesign_plan.md`를 봅니다.

## 지금 상태 (2026-12-03)
- 20 Hz, week11 행동 구조(EEF xyz → week11 IK, 손목·그리퍼 관절 직접), SB3 SAC.
- 교사는 특권 관측(`--obs-mode privileged`, 85D)으로 학습하고, 이후 DAgger로 학생에게 증류합니다.
- 학습 시작: 준비 자세 또는 "정책이 단계에 처음 들어간 순간의 저장 상태"(Go-Explore)에서 균등하게 시작합니다.
  `pure_rl/config.yaml`의 `training.visited_state_resets: true`. 검증·Gate·최종 영상은 항상 준비 자세에서 시작합니다.
- 준비 자세: week6 lecture.md FK 예시 관절값(0, -0.80, 0.60, 1.20, 0)과 week11 그리퍼 0.2 rad.
- **실행 중 (128코어 서버, CPU만 사용):**
  - v13 교사 3개 `teacher_v13_s20000`, `_s20012`, `_s20024` (22:40 시작, 코드 `6aa22c5`). 200k에서 성공·lift 0%, 충돌 60–100%라 실패 양상이지만 비교용으로 계속 돌립니다.
  - v14 교사 3개 `teacher_v14_s20036`, `_s20048`, `_s20060` (23:30 시작, 코드 `6d5ebfe`). env worker 코어가 v13(32–67)과 겹치지 않도록 seed를 36 뒤에서 시작했습니다(68–103).
  - 모두 50k step마다 검증합니다(`--val-offset 50000`).

## 보상 (pure_rl/reward.py, REWARD_VERSION v15 = v14 + B7 쐐기 교차)
매 스텝 `r = L ± 100`. L = (단계 번호 + 그 단계 항의 평균) / 4, [0, 1) 안의 값입니다. 뒤 단계의 어떤 상태도 앞 단계의 모든 상태보다 높습니다. 단계는 최고 도달 단계가 아니라 지금 상태와 판정기 래치(`lifted`, `resting_inside`)로 정하므로, 조건을 벗어나면 바로 떨어집니다. 스텝 보상은 항상 0 이상이라 에피소드를 일찍 끝내는 것이 이득이 되지 않습니다. 성공은 +100으로 끝나고(남은 스텝 보상 합 < 1/(1−γ) = 100), 장애물 충돌·작업 영역 이탈은 −100입니다. 바닥 접촉은 −100 없이 종료만 하고(v13과 같음), 바닥에 닿은 에피소드는 성공 보너스가 없습니다. 근거는 계획서 B5에 있습니다.

| 단계 | 조건 | 항 (각 0~1) |
|---|---|---|
| 0 접근 | 큐브 중심이 집게 사이에 들기 전 | `approach` = e₀/(e₀+e), e = 큐브 중심에서 집게 쐐기(움직이는 집게 힌지, `gripperframe`, `moving_fingertip` 삼각형)까지 거리 |
| 1 오므리기 | 큐브 중심이 쐐기 안으로 투영되고, 큐브가 쐐기 삼각형과 교차(v15) | `closing` = MJCF 그리퍼 범위에서 닫은 비율, `align` = cos 2θ |
| 2 운반 | 두 집게가 잡음 또는 `lifted` | `lifted`(0/1), `closeness` = 놓을 자세까지 거리(들어 올린 순간 거리 기준). 바닥에 있으면 둘 다 0 |
| 3 놓기·후퇴 | 들어 올린 큐브가 목표 안에 놓임 | `opening`, `visibility`, `hold` |

v13까지의 진행 보상 k(Φ'−Φ), 놓은 뒤 밀림 감점(지금은 `release_displacement_m` 지표로만 보고), `grip_hold`, `squeeze`, `reward.outcome_penalty_weight`와 `pure_rl/sweeps/pen5.yaml`은 지웠습니다. 교사 관측 85D 배치는 같고, v13의 잡은 각도·들어 올린 순간 좌표계 칸은 항상 0입니다.

## 이전 실행에서 본 것
- week11 준비 자세에서는 TCP가 큐브 높이에서 출발하고, 집게가 위아래로 벌어지는 방향이었습니다. 잡기는 나왔지만 들 수 없는 자세였고 lift는 0%였습니다.
- 바닥 감점 도입 후 검증 바닥 접촉은 50–90%에서 7–33%로 줄었습니다.
- v10(300k): 접근은 배웠지만(최소 거리 36 mm) 벌린 그리퍼를 바닥에 눕혀 충돌 거부 상태로 멈췄습니다. v11에서 접근 항과 충돌 재시도를 고쳤습니다.
- v11(300k): 그리퍼를 끝까지 벌리고 집게 하나를 바닥에 댄 채 머물렀습니다(검증 충돌 97%). v12에서 접근 항을 선분 거리로 바꾸고 바닥 접촉을 실패로 했습니다.
- v12(300k): 바닥은 피했지만(검증 충돌 0%) 바닥 −100이 접근 보상(약 +5)보다 훨씬 커서 큐브에서 약 100 mm 떨어져 머물렀습니다. v13에서 바닥 접촉은 −100 없이 종료만 했습니다.
- v13(200k, 128코어 서버, seed 20000/20012/20024): 검증 성공 0%, lift 0%, 충돌(바닥 포함) 50k에서 47–97%, 200k에서 60–100%로 v11과 같은 실패 양상이었습니다. v14에서 보상을 4단계 단계 수준 보상으로 바꾸고 접근 목표를 집게 쐐기로 바꿨습니다. **v14는 아직 학습하지 않았습니다.**
- 이전 서버에서 학습 속도는 실행당 약 100–150 step/s였고, gradient 업데이트(UTD 1)가 병목입니다.

## 다른 PC에서 시작하기
```bash
git clone https://github.com/yyouseong/so101-pure-rl-10hz.git && cd so101-pure-rl-10hz
git checkout redesign-20hz && git pull
python -m venv .venv && source .venv/bin/activate      # 또는 conda (Python 3.10+)
pip install -r requirements.txt pytest
PYTHONPATH=. python -m pytest -q tests                    # 81개 통과 확인
python -c "import pure_rl.reward as r; print(r.REWARD_VERSION)"   # v14 확인
```
- `outputs/`는 git에 없습니다. MJCF 바이너리 캐시(`outputs/model_cache/`)는 첫 실행 때 자동으로 다시 만듭니다.
- v10–v13 체크포인트는 옮기지 않아도 됩니다. 보상이 바뀌어 이어서 학습하지 않고, v14는 처음부터 학습합니다.

### 자원 맞추기 (`pure_rl/config.yaml`의 `training` 절)
| 항목 | 서버 값(EPYC 9554 128스레드, 755 GB) | i7-12700 PC(7.6 GB)라면 | 정하는 법 |
|---|---|---|---|
| `teacher_runs` | 3 | 1 | run 하나가 약 3.5 GB(3M 버퍼 2.1 GB + 학습기 + env)입니다. 메모리 / 3.5 GB 이하 |
| `device` | cpu | cpu | [128,128] 망은 CPU가 빠릅니다. GPU 하나를 여러 run이 나눠 쓰면 서로 더 느려집니다 |
| `threads` | 1 | 4 | 학습기 torch 스레드. 서버는 1스레드가 가장 빨랐습니다(5.8 ms/update, 4스레드 7.1 ms) |
| `pin_env_workers` | true | true | env worker를 코어 하나에 고정합니다. 학습기가 gradient를 도는 동안 쉬던 worker가 다른 코어에서 깨어나 캐시를 다시 채우는 비용을 없앱니다 |
| `n_envs` | 12 | 12 | gradient가 병목이라 속도 영향은 작습니다. 바꾸면 seed 간격도 같이 바뀝니다 |
| `eval_workers` | 4 | 2 | 검증 worker(각 약 650 MB). 서버에서 검증 한 번 약 20초 |

빠른 속도 측정: `PYTHONPATH=. timeout 180 python -m pure_rl.train --obs-mode privileged --seed 1 --run-name smoke --val-offset 100000`
을 돌린 뒤 `grep Progress outputs/smoke.log | tail -1`의 fps를 봅니다(측정 후 `rm -rf outputs/smoke*`).

### 학습 시작 (v15, 워크트리 `../so101-pure-rl-10hz-b7`, branch `b7-fixes`)
실행 중인 v13(코어 32–67)·v14(68–103)와 env worker 코어가 겹치지 않도록 seed를 20072, 20084, 20096으로 줍니다(코어 104–127, 0–11).
```bash
cd /home/yys_server/emb/so101-pure-rl-10hz-b7 && mkdir -p outputs
for s in 20072 20084 20096; do
  PYTHONPATH=. nohup /home/yys_server/emb/so101-pick-place-rl/.venv/bin/python -m pure_rl.train \
    --obs-mode privileged --seed $s --run-name teacher_v15_s$s --val-offset 50000 \
    > outputs/teacher_v15_s$s.log 2>&1 &
done
```

### 진행 확인
```bash
grep Progress outputs/teacher_v14_s20000.log | tail -1                    # 진행률·속도·남은 시간
column -s, -t < outputs/teacher_v14_s20000/evaluations/history.csv | cut -c1-200   # 50k마다 검증
pgrep -af "run-name teacher_v14_s20000" | head -1                         # 살아 있는지
```

### 300k에서 볼 것 (v14)
- 학습 중 단계 분포(`training.monitor.csv`의 `max_stage_reached`, `reached_grasp`, `reached_lift`): 1단계(집게 사이)와 2단계(잡기)가 나오는지 봅니다. 0단계에만 머물면 접근 항이나 쐐기 조건을 다시 봅니다.
- 검증 충돌(바닥 포함)이 v11·v13처럼 80% 이상이면: step 보상이 0 이상이어도 바닥 근처에 머무는 것을 막지 못한 것입니다.
- 잡기는 나오는데 lift가 0이면: 3단계에서 바닥에 있는 동안 점수가 0이므로 들어 올리는 쪽으로 가야 합니다. 이 경우 `align`과 잡은 깊이(`grasp_depth_m`)를 봅니다.

## 참고: 이 PC에서의 실행 (i7-12700, WSL 7.6 GB)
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
