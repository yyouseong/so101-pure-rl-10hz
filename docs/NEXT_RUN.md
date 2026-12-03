# 다음 학습 실행 안내

학습 실행 메모입니다. 설계 전체는 `docs/redesign_plan.md`를 봅니다.

## v19 파지 후 들어 올리기 실험 (`reward-v19-lift`)

- 대조군은 v16 수정판(`108b797`)이다. 이 브랜치는 2단계에서 정식 lift 전 `lifted` 항 하나를 바꾼다. 각 정책 step에서 **두 집게가 동시에 큐브에 닿고 큐브가 작업판에서 떨어져 있던 물리 substep 수 / `FRAME_SKIP`**를 쓴다. 기존 2단계 평균을 적용하므로 정식 lift 이후 운반 점수와 PDF 판정은 기존 식을 사용한다.
- 근거는 v16 수정판의 lift 후보 2개를 DEV 100–109에서 clean·latency로 평가한 결과다. 40회에서 동시 접촉 substep 5,998개 중 작업판에서 떨어진 것은 161개였다. 잠깐 뜬 장면은 있었지만 정식 lift에 도달하지 못한 회차는 13회였다.
- v18(`37ba2e2`, 원격 `main`의 병합 `a92f31f`)은 v16 수정판의 0단계에서 접근 점수와 그리퍼 개방 비율을 곱한다. v18과 v19는 각각 별도 worktree에서 학습한다.
- 이 코드에서 실험을 재현할 때는 `pure_rl/config.yaml`의 `reward_version`으로 선택한다. 기본값 `v19`는 v16 수정판의 접근 항과 부분 lift 보상을 사용한다. `v18`은 개방을 반영한 접근 항과 기존 lift 보상을 사용한다. 별도 YAML 파일을 쓸 때는 학습과 평가 모두 `--config <파일>`을 전달한다. 선택한 버전은 `run_config.yaml`과 평가 메타데이터에 기록된다.

| 실행 | 코드 | 학습 seed | 확인할 값 |
|---|---|---|---|
| 기존 대조군 | `108b797` | 20036·20048·20060 | 100만 step에서 clean·latency 중 한쪽이라도 lift 10% 미만이면 중단하고 `policy_best_lift.zip`과 체크포인트를 보존 |
| `teacher_v18_pilot_s20060` | `reward-v18` | 20060 | 300k에 1단계 진입과 파지율 |
| `teacher_v19_pilot_s20060` | `reward-v19-lift` | 20060 | 300k에 부분 lift·정식 lift·바닥 접촉률 |

두 pilot은 각 worktree에서 `python -m pure_rl.train --obs-mode privileged --seed 20060 --run-name <실행명> --steps 300000 --val-offset 50000`으로 시작한다. 정책 step당 업데이트 비율과 env 수는 기본 설정을 쓴다. 300k 버퍼는 이 pilot 예산 내에서 데이터를 덮어쓰지 않는다. 서버에서 동시에 실행할 때는 env worker 배치에 맞춰 `--core-offset`을 각각 설정한다.

비교에는 DEV seed 100–129의 `history.csv`에서 동일한 `validation_target`을 사용한다. v19의 `airborne_grasp_rate`는 양쪽으로 잡은 채 잠깐이라도 작업판에서 떨어진 회차 비율이며, `peak_airborne_grasp_frac`는 각 회차에서 가장 길었던 step의 비율을 평균한 값이다. `lift_rate`는 기존 정식 lift 판정으로 비교한다. 공식 seed 0–9는 최종 영상에 사용한다.

## 보상 v17 (`reward-v17`, 5be4b8b)

- 기준은 `v16-judge-diagnostics` 브랜치(`108b797`: PDF substep 유지 판정, 파지를 확인한 뒤 2단계 상태 저장)다. v17은 0단계 점수만 바꾼다.
- **진단:** v16 950k 체크포인트(seed 20036, 20048)를 DEV 100–109 clean으로 돌렸다. 정책은 그리퍼를 끝까지 닫은 채(−0.175 rad, MJCF 하한) 600 step 대부분을 큐브에서 15–40 mm 떨어져 머물렀다. 1단계에는 거의 들어가지 않았다.
- 이 자세에서도 큐브를 사이에 두고 잰 `e_pair`가 15–25 mm여서 접근 항이 약 0.8로 유지됐다(에피소드 평균 0.77–0.84). 1단계에 들어가려고 집게를 벌리면 먼저 점수가 내려간다. 닫힌 집게가 가끔 양쪽으로 닿은 것이 750k 진단의 "파지"였다(접촉 114/180, lift 1/180).
- **변경:** 0단계 점수 `q0 = mean(C(e_pair, e_pair0), opening)`. `opening = (grip − lower) / (upper − lower)`로 MJCF 그리퍼 범위에서 연 비율이다. 손으로 정한 상수는 없다. Meta-World pick-place의 reaching 보상이 감싸기와 함께 그리퍼 개방을 점수에 넣는 것을 참고했다.
- 준비 자세 그리퍼 0.2 rad에서 `opening` ≈ 0.195다. 준비 자세의 0단계 보상은 (0.5 + 0.195) / 2 / 4 ≈ 0.087이다(v16은 0.125). 25 mm 떨어진 닫힌 집게는 같은 거리에서 끝까지 연 집게보다 0단계 구간의 약 절반만큼 낮다.
- **테스트:** 96개 통과. 새 테스트는 닫은 그리퍼로 머무는 상태가 더 멀리 있는 연 그리퍼보다 낮은지, 0단계가 모든 1단계 상태보다 낮은지 확인한다.
- **실행 기록 (2026-12-04 03:40경 시작):** `teacher_v17_s20036`, `_s20048`, `_s20060`. worktree `../so101-pure-rl-10hz-v17`, 코어 104–127, 0–11.

```bash
PYTHONPATH=. nohup /home/yys_server/emb/so101-pick-place-rl/.venv/bin/python -m pure_rl.train --obs-mode privileged --seed $s --run-name teacher_v17_s$s --val-offset 50000 --core-offset 36 > outputs/teacher_v17_s$s.log 2>&1 &
```

- 당시 함께 실행한 버전은 v16(`b8-pair-approach`, 코어 12–47)과 v16ph(`v16-judge-diagnostics`, 코어 68–103)였다. v14(약 1.07M)와 v15(약 1.05M)는 lift 0%로 중단했다.
- **비교:** v17과 v16ph를 같은 seed, 같은 step끼리 비교한다. 다른 것은 0단계 점수뿐이다. 1단계 진입(검증 최고 단계), 양쪽 집게 접촉 substep 비율, 파지, lift를 본다.

## v16 판정·진단 수정판 (`v16-judge-diagnostics`)

- v14와 v16의 같은 750,060-step 체크포인트 3쌍을 수정된 판정기로 비교했다. DEV 100–129의 clean·latency 합계에서 v14는 양쪽 집게 접촉 4/180, lift 0/180이었다. v16은 접촉 114/180, lift 1/180이었다. 양쪽 집게가 닿은 step에서도 접촉은 평균적으로 물리 substep의 약 42% 동안 유지됐다. 두 버전 모두 성공은 0/180이었다. 재평가 기록은 `outputs/dev_pair_750060/`에 있다.
- DEV 100–109의 v16 접촉 추적에서 최초 양쪽 접촉 38회 중 17회는 해당 step이 끝난 자세에서 양쪽 접촉이 끊겨 있었다. 새 학습은 2단계 방문 상태를 저장하기 전에 저장할 자세에서 두 집게의 큐브 접촉을 다시 확인한다. 이 변경의 효과를 따로 비교할 때는 대조군에서 `training.confirm_grasp_at_archive: false`를 사용한다.
- 성공 판정은 큐브 밑면이 목표 안에서 작업판에 닿고 로봇이 큐브와 접촉하지 않는 상태를 2초 연속 확인한다. 20 Hz 제어 중 2 ms 물리 substep을 사용한다. 탑뷰 가시성은 관측과 후퇴 보상에 사용한다. 수정판의 보상 기록은 `v16-pdf-hold`다.
- 새 교사 실행의 DEV `history.csv`에는 파지율, 동시 접촉 substep 비율, 로봇의 작업판 접촉률이 남는다. lift가 관측되면 해당 검증에 사용한 정책을 `policy_best_lift.zip`에 저장한다. clean·latency 중 낮은 lift 비율을 먼저 비교하고, 그다음 두 비율의 합으로 비교한다. `saved_best_lift`와 `best_lift_step`으로 저장 시점을 찾을 수 있다.
- 실물 카메라는 `python -m real_deploy.homography_calib --ros-snapshot`으로 체커를 보정한다. 기본 출력은 `real_deploy/config/homography_real.yaml`이다. 카메라 위치를 base_link 기준으로 측정했다면 `--camera-pos-world X Y Z`를 넣어 큐브 윗면 높이의 시차를 보정한다. 체커 평면만 보정한 경우 시차 보정은 0이다.

## 이전 실행 기록 (2026-12-04)
- 20 Hz, week11 행동 구조(EEF xyz → week11 IK, 손목·그리퍼 관절 직접), SB3 SAC.
- 교사는 특권 관측(`--obs-mode privileged`, 85D)으로 학습하고, 이후 DAgger로 학생에게 증류합니다.
- 학습 시작: 준비 자세 또는 "정책이 단계에 처음 들어간 순간의 저장 상태"(Go-Explore)에서 균등하게 시작합니다.
  `pure_rl/config.yaml`의 `training.visited_state_resets: true`. 검증·Gate·최종 영상은 항상 준비 자세에서 시작합니다.
- 준비 자세: week6 lecture.md FK 예시 관절값(0, -0.80, 0.60, 1.20, 0)과 week11 그리퍼 0.2 rad.
- **기존 실행 (128코어 서버, CPU만 사용):**
  - v13 교사 3개 `teacher_v13_s20000`, `_s20012`, `_s20024` (22:40 시작, 코드 `6aa22c5`). 200k에서 성공·lift 0%, 충돌 60–100%라 실패 양상이지만 비교용으로 계속 돌립니다.
  - v14 교사 3개 `teacher_v14_s20036`, `_s20048`, `_s20060` (23:30 시작, 코드 `6d5ebfe`, main checkout). env worker 코어가 v13(32–67)과 겹치지 않도록 seed를 36 뒤에서 시작했습니다(68–103).
  - v15 교사 3개 `teacher_v15_s20072`, `_s20084`, `_s20096` (12-04 00:20경 시작, `../so101-pure-rl-10hz-b7`, 브랜치 `b7-fixes` `8ad6150`, B7 적용). 코어 104–127, 0–11.
  - v16 교사 3개 `teacher_v16_s20036`, `_s20048`, `_s20060` (12-04 00:45경 시작, `../so101-pure-rl-10hz-b8`, 브랜치 `b8-pair-approach` `695cdf7`, B8 적용). v14와 같은 seed이고 `--core-offset -56`으로 코어 12–47을 씁니다.
  - 모두 50k step마다 DEV seed 100–129에서 clean·latency로 검증합니다(`--val-offset 50000`).
- **v14 300k 확인 완료.** DEV에서 세 교사 모두 lift와 성공이 0%였고, 모든 조건의 평균 최고 단계가 0이었습니다. seed 20036은 clean·latency 둘 다 충돌 0%였습니다. 지금은 v14를 대조군으로 두고 B8(v16)을 비교하고 있습니다.

## 현재 대조군 보상 (`pure_rl/reward.py`, `REWARD_VERSION` v14)

매 스텝 `r = L + b`입니다. 기본 점수 `L`은 `(현재 단계 번호 + 그 단계 항의 평균) / 4`입니다. 현재 상태와 판정기 래치(`lifted`, `resting_inside`)로 단계를 정하므로 조건을 벗어나면 점수도 내려갑니다. 유효한 성공에는 `b = +100`, 장애물 충돌·작업 영역 이탈에는 `b = −100`을 적용합니다. 로봇의 작업판 접촉은 `L`만 받고 종료하며 검증에서는 충돌로 집계합니다. [대조군 보상 B5](redesign_plan.md#b5-대조군-보상-pure_rlrewardpy-reward_version-v14)

| 단계 | 조건 | 항 (각 0~1) |
|---|---|---|
| 0 접근 | 큐브 중심이 집게 사이에 들기 전 | `approach` = e₀/(e₀+e), e = 큐브 중심에서 집게 쐐기(움직이는 집게 힌지, `gripperframe`, `moving_fingertip` 삼각형)까지 거리 |
| 1 오므리기 | 큐브 중심이 쐐기 안, 평면에서 `CUBE_HALF` 이내 | `closing` = MJCF 그리퍼 범위에서 닫은 비율, `align` = cos 2θ |
| 2 운반 | 두 집게가 잡음 또는 `lifted` | `lifted`(0/1), `closeness` = 놓을 자세까지 거리(들어 올린 순간 거리 기준). 바닥에 있으면 둘 다 0 |
| 3 놓기·후퇴 | 들어 올린 큐브가 목표 안에 놓임 | `opening`, `visibility`, `hold` |

**대조 실험 브랜치 `b8-pair-approach`의 v16**은 v14의 0단계 점수를 바꾼 버전입니다. `approach` = `C(e_pair, e_pair0)`이고, `e_pair`는 양쪽 집게 충돌 메시와 마주 보는 큐브 옆면 한 쌍 사이 거리 중 더 먼 쪽입니다. 자세한 내용은 [B8](redesign_plan.md#b8-양쪽-집게-접근-보상-적용-v16-695cdf7)에 있습니다.

v13까지의 진행 보상 k(Φ'−Φ), 놓은 뒤 밀림 감점(지금은 `release_displacement_m` 지표로만 보고), `grip_hold`, `squeeze`, `reward.outcome_penalty_weight`와 `pure_rl/sweeps/pen5.yaml`은 지웠습니다. 교사 관측 85D 배치는 같고, v13의 잡은 각도·들어 올린 순간 좌표계 칸은 항상 0입니다.

## 이전 실행에서 본 것
- week11 준비 자세에서는 TCP가 큐브 높이에서 출발하고, 집게가 위아래로 벌어지는 방향이었습니다. 잡기는 나왔지만 들 수 없는 자세였고 lift는 0%였습니다.
- 바닥 감점 도입 후 검증 바닥 접촉은 50–90%에서 7–33%로 줄었습니다.
- v10(300k): 접근은 배웠지만(최소 거리 36 mm) 벌린 그리퍼를 바닥에 눕혀 충돌 거부 상태로 멈췄습니다. v11에서 접근 항과 충돌 재시도를 고쳤습니다.
- v11(300k): 그리퍼를 끝까지 벌리고 집게 하나를 바닥에 댄 채 머물렀습니다(검증 충돌 97%). v12에서 접근 항을 선분 거리로 바꾸고 바닥 접촉을 실패로 했습니다.
- v12(300k): 바닥은 피했지만(검증 충돌 0%) 바닥 −100이 접근 보상(약 +5)보다 훨씬 커서 큐브에서 약 100 mm 떨어져 머물렀습니다. v13에서 바닥 접촉은 −100 없이 종료만 했습니다.
- v13(200k, 128코어 서버, seed 20000/20012/20024): 검증 성공 0%, lift 0%, 충돌(바닥 포함) 50k에서 47–97%, 200k에서 60–100%로 v11과 같은 실패 양상이었습니다. v14에서 보상을 4단계 단계 수준 보상으로 바꾸고 접근 목표를 집게 쐐기로 바꿨습니다.
- 이전 서버에서 학습 속도는 실행당 약 100–150 step/s였고, gradient 업데이트(UTD 1)가 병목입니다.

## 다른 PC에서 시작하기
```bash
git clone https://github.com/yyouseong/so101-pure-rl-10hz.git && cd so101-pure-rl-10hz
git checkout reward-v19-lift
python -m venv .venv && source .venv/bin/activate      # 또는 conda (Python 3.10+)
pip install -r requirements.txt pytest
MUJOCO_GL=egl PYTHONPATH=. python -m pytest -q tests
python -m pure_rl.inspect_environment                            # 기본 설정의 보상 버전 및 관측 확인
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

빠른 속도 측정은 아래 명령을 사용합니다. `--val-offset 100000`으로 첫 검증을 미룹니다.

```bash
mkdir -p outputs
smoke_run="smoke_$(date +%Y%m%d_%H%M%S)"
PYTHONPATH=. timeout 180 python -m pure_rl.train --obs-mode privileged --seed 20000 \
  --run-name "$smoke_run" --val-offset 100000 > "outputs/$smoke_run.log" 2>&1
grep Progress "outputs/$smoke_run.log" | tail -1
```

### v14 대조군 재현 예시
```bash
mkdir -p outputs
PYTHONPATH=. nohup python -m pure_rl.train --obs-mode privileged --seed 20036 \
  --run-name teacher_v14_repro_s20036 --val-offset 50000 > outputs/teacher_v14_repro_s20036.log 2>&1 &
```
`scripts/run_round.sh teacher --seed 20036 --run-name teacher_v14_repro_s20036`도 같습니다(seed가 하나면 run 이름은 `--run-name` 그대로입니다). 두 방식 모두 터미널을 닫아도 계속 돌도록 `nohup`을 쓰는 것이 좋습니다.

### v16 교사 시작 (b8 worktree, 2026-12-04 00:45경)
```bash
for s in 20036 20048 20060; do
PYTHONPATH=. nohup /home/yys_server/emb/so101-pick-place-rl/.venv/bin/python -m pure_rl.train --obs-mode privileged --seed $s --run-name teacher_v16_s$s --val-offset 50000 --core-offset -56 > outputs/teacher_v16_s$s.log 2>&1 &
done
```
`--core-offset`은 env worker 고정 코어만 옮기고 seed는 그대로 둡니다. v14와 같은 seed를 동시에 돌리므로 코어가 겹치지 않게 12–47로 옮겼습니다.

### 진행 확인
```bash
run=teacher_v14_s20036
grep Progress "outputs/$run.log" | tail -1
column -s, -t < "outputs/$run/evaluations/history.csv"
pgrep -af "[p]ure_rl.train.*--run-name $run" | head -1
```

### 다음 비교와 판단 기준

- [B8 접근 보상](redesign_plan.md#b8-양쪽-집게-접근-보상-적용-v16-695cdf7)은 v16으로 구현했고, v14와 같은 seed `20036`, `20048`, `20060`에서 처음부터 학습하고 있습니다. 첫 비교에서 바꾸는 항은 0단계 접근 거리입니다.
- v16과 v14는 같은 seed끼리 같은 step에서 비교합니다. 300k에는 파지와 첫 lift, 1M과 최종에는 lift와 성공을 봅니다. 바닥 접촉(`robot_floor`) 비율과 `mean_both_jaw_substep_frac`도 함께 봅니다.
- v15(B7)는 B8을 포함하지 않는 별도 변형이고, v16도 B7을 포함하지 않습니다.
- **300k 진단**은 `history.csv`의 DEV 최고 단계·lift·충돌을 clean과 latency로 각각 확인합니다. `training.monitor.csv`를 볼 때는 `reset_stage=ready`와 방문 상태에서 시작한 기록을 구분합니다. 1단계는 집게 사이 진입, 2단계는 양쪽 접촉 또는 lift입니다. 2단계에서 잡기만 하고 아직 들지 않았다면 두 보상 항이 0이므로 기본 점수 `L`은 0.5입니다.
- **1M 판단**은 두 DEV 조건 중 하나라도 lift 10% 미만이면 `go_no_go.flag`를 보고 중단 여부를 결정합니다. 자동 조기 종료는 clean·latency 각 30회가 모두 성공할 때입니다.
- 준비 자세 DEV에서 lift가 반복되면 [B9 운반 항](redesign_plan.md#b9-들어-올림-이후를-포함한-권장-보상식-미적용)을 비교합니다. 목표에 놓기가 반복되면 같은 성공 판정에서 B9 해제 항을 별도로 비교합니다.

## 참고: 이 PC에서의 실행 (i7-12700, WSL 7.6 GB)
```bash
pip install -r requirements.txt pytest
MUJOCO_GL=egl PYTHONPATH=. python -m pytest -q tests
scripts/run_round.sh teacher --seed 20000         # 교사는 한 번에 하나
```
- 실행당 CPU 학습(torch 스레드 4), env 12개, 검증 워커 2개를 씁니다. 약 200 step/s라서 3M step에 검증 포함 약 4.7시간이 걸립니다.
- 3M 버퍼(약 2.1 GB) 때문에 교사는 하나씩 돌립니다. `--seed`를 여러 번 주면 동시에 실행되어 메모리가 넘칩니다.
- 다음 seed는 n_envs(12) 간격으로 줍니다: 20000 → 20012 → 20024.
- 판단 시점은 위의 300k 진단과 1M 기준을 따릅니다.
- 진행 확인: `grep Progress outputs/<run>.log | tail -1`, 검증은 `outputs/<run>/evaluations/history.csv`.
- 자원 설정의 근거는 `docs/redesign_plan.md` E4에 있습니다.
