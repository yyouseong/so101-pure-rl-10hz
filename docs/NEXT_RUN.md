# 다음 학습 실행 안내

학습 실행 메모입니다. 설계 전체는 `docs/redesign_plan.md`를 봅니다.

맨 위 절부터 최근 실험입니다(pbt11, pbt10, pbt9, pbt8, pbt7, pbt6a/pbt6b, pbt5, pbt4, pbt3, pbt2, pbt1, hs14, hs13, hs12(3M 결과·원인 포함), hs11(1.85M 중단·원인 포함), hs10(3M 결과·원인 포함), hs9(3M 결과·진단 포함), hs8(1.6M 중단·진단 포함), hs7(3M 결과·진단 포함), hs6(3M 결과·진단 포함), hs5(3M 결과·진단 포함), hs4, hs3(3M 결과·진단 포함), hs2, hs1, v21-fit-align, v21-fit, v21 순). 그 아래 절(v20, v19, v17, v16, 이전 실행)은 당시 기록이며, "현재"·"기본값"·"학습 중" 같은 표현은 그때 기준입니다. 지금 기본 보상은 `pure_rl/config.yaml`의 `reward_version: v21-fit-align`이고, 설정에 보상 버전이 없을 때 쓰는 `reward.py`의 `REWARD_VERSION`은 v21입니다. hs1은 `pure_rl/config_hs1.yaml`, hs2는 `pure_rl/config_hs2.yaml`, hs3는 `pure_rl/config_hs3.yaml`, hs4는 `pure_rl/config_hs4.yaml`, hs5는 `pure_rl/config_hs5.yaml`, hs6는 `pure_rl/config_hs6.yaml`, hs7은 `pure_rl/config_hs7.yaml`, hs8은 `pure_rl/config_hs8.yaml`, hs9는 `pure_rl/config_hs9.yaml`, hs10은 `pure_rl/config_hs10.yaml`, hs11은 `pure_rl/config_hs11.yaml`, hs12는 `pure_rl/config_hs12.yaml`, hs13은 `pure_rl/config_hs13.yaml`, hs14는 `pure_rl/config_hs14.yaml`, pbt1은 `pure_rl/config_pbt1.yaml`, pbt2는 `pure_rl/config_pbt2.yaml`, pbt3은 `pure_rl/config_pbt3.yaml`, pbt4는 `pure_rl/config_pbt4.yaml`, pbt5는 `pure_rl/config_pbt5.yaml`, pbt6a/pbt6b는 `pure_rl/config_pbt6a.yaml`/`pure_rl/config_pbt6b.yaml`, pbt7은 `pure_rl/config_pbt7.yaml`로 씁니다. pbt1부터 버전 이름을 새로 붙입니다(사용자 결정, 2026-12-08). 학습은 CPU로만 합니다.

> **학습 길이 (사용자 결정, 2026-12-04):** 앞으로 모든 교사 학습은 3M step(`config.yaml`의 `training.total_timesteps: 3000000`, `--steps` 생략)까지 진행한다. 300k pilot은 따로 돌리지 않는다. 아래 예전 절의 `--steps 300000` 명령과 "300k 판단"은 기록으로만 남긴다. 300k 등 중간 시점의 비교는 50k마다 남는 검증 기록(`history.csv`)과 체크포인트로 한다.

## 실험 pbt11 / pbt10 — 손끝 x 상한 0.45 (+ pbt11은 운반 범위 300 mm, 목표 엔트로피 -3) (`reward-hs11-post-lift-potential`)

사용자 결정(2026-12-10). pbt9 s20060은 3.04M까지 성공 0으로 멈췄다(이 PC). 2.75M 체크포인트: 큐브를 55–84 mm까지 들었지만 손끝(gripperframe)
기준 27–40 mm 깊게 잡아, `action.py` `EEF_HIGH` x 0.40(week11 밀기 과제의 상자) 때문에 큐브 중심이 목표 안 조건(x ≥ 0.3775)에 닿을 수 없었다.
pbt5 2.90M은 6–19 mm 얕게 잡고 손끝을 0.400–0.401에 붙여 성공했다. 옆잡기 IK는 x 0.475까지 닿는다. 또 pbt9는 큐브를 목표에서 190–200 mm로
끌고 가 높이 든 채 멈췄는데, 운반 단계 far 항이 150 mm 밖에서 0이라 돌아올 이유가 없었다(가능성, 미확인).

- **pbt10** (`pure_rl/config_pbt10.yaml` = pbt9 + `task.eef_x_max: 0.45`): 손끝 x 상한만 0.45. 행동 상자와 관측 정규화 둘 다. 보상은 pbt9와 같다.
- **pbt11** (`pure_rl/config_pbt11.yaml` = pbt10 + `training.target_entropy: -3`, `pure_rl/reward_pbt11.py`): 운반 far 항 범위 150 → 300 mm
  (큐브가 있을 수 있는 가장 먼 곳 284 mm), 목표 엔트로피 -4 → -3(pbt9 std 0.045 → 0.013), 신경망 [128, 128](pbt1과 같음, 사용자 결정 2026-12-10).
- 이 PC(2026-12-10 12:00): pbt10 [256, 256]과 pbt11 [128, 128]을 동시에 처음부터 실행 중(seed 20060, 둘 다 `--eval-workers 3`, pbt11은 `--core-offset 12`).
  두 replay buffer(4M, 각 약 2.8 GB)로 12 GB WSL 메모리가 2.5M 전후 스왑에 들어갈 수 있다.
- run을 멈출 때는 검증 작업자(spawn_main, ppid 1)가 남으니 함께 정리한다(한 번에 18개, 약 10 GB가 남아 있었다).

다른 PC는 pbt10을 [128, 128] 신경망으로 돌린다(`pure_rl/config_pbt10_128.yaml`, 사용자 결정 2026-12-10). 이 PC의 pbt10 [256, 256]과 신경망 크기만 다르다.

```bash
git pull
# 12스레드 PC
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_pbt10_128.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt10_128_s20060 --val-offset 50000 --eval-workers 6 --threads 2 > outputs/teacher_pbt10_128_s20060.log 2>&1 &
# EPYC 서버
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_pbt10_128.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt10_128_s20060 --val-offset 50000 --eval-workers 6 --threads 8 --learner-cores 40-47 > outputs/teacher_pbt10_128_s20060.log 2>&1 &
```
[128, 128]은 업데이트가 가벼워 스레드 최적값이 달라질 수 있다. 먼저 `PYTHONPATH=. python tools/bench_update.py --config pure_rl/config_pbt10_128.yaml --threads 1 2 4 8`로 잰다.

(이전 안내, [256, 256]) 다른 PC는 pbt10(손끝 상한만 바꾼 대조군)을 돌린다. 두 결과를 비교하면 손끝 상한만으로 풀리는지, 운반 범위·엔트로피가 필요한지 알 수 있다.

```bash
git pull
# 12스레드 PC (bench: 2스레드 6.2 ms)
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_pbt10.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt10_s20060 --val-offset 50000 --eval-workers 6 --threads 2 > outputs/teacher_pbt10_s20060.log 2>&1 &
# EPYC 서버 (bench: 물리 코어 8개 고정 8스레드 5.7 ms; 다른 run과 같은 seed면 --core-offset으로 worker 코어를 나눈다)
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_pbt10.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt10_s20060 --val-offset 50000 --eval-workers 6 --threads 8 --learner-cores 40-47 > outputs/teacher_pbt10_s20060.log 2>&1 &
```

seed 20060은 이 PC의 pbt11과 같은 seed다(설정 차이만 비교). 기계와 스레드 수가 달라 같은 seed라도 결과는 다르게 나온다. 다른 PC에서 pbt9를
돌리고 있었다면 같은 문제(손끝 상한)로 성공할 수 없으니 멈추고 pbt10으로 바꾼다.

## 실험 pbt9 — pbt8 + 단계 0 끌림 0.3/mm + 큐브 이탈 부트스트랩 + 이탈 x 경계 0.44 (`reward-hs11-post-lift-potential`)

사용자 결정(2026-12-10, pbt7/pbt8 외부 검토를 반영). `pure_rl/reward_pbt9.py`, `pure_rl/config_pbt9.yaml`(= pbt8 config + task 두 줄).
- 단계 0 바닥 끌림: 첫 성공 이후 1.0 → 0.3 /mm. 첫 성공 latch는 관측에 없어 worker마다 보상이 바뀌고, pbt5 1.2M은 단계 0에서 평균 5.5 mm(최대 38 mm)를 끌었다. 단계 1 이상은 1.0 /mm 그대로.
- `task.cube_out_bootstraps: true` (pbt4와 같음): 큐브 이탈 -100은 그대로, 학습에서는 truncation으로 다음 상태 가치를 이어 받는다. pbt5–pbt8 config에는 빠져 있었다.
- `task.cube_out_x_max: 0.44`: 목표 뒤쪽 끝 0.415보다 안쪽이던 week11 경계 0.41을 넘긴다(바닥판은 x 0.57까지). 관측 정규화(`CUBE_X`)와 스폰 범위는 그대로.
- potential은 pbt8과 같다(pbt3 + 40 mm까지 선형 높이 점수, Φ/6).

pbt8 사전 점검(pbt5 체크포인트를 pbt5·pbt8 보상으로 같은 궤적 30/30 재채점, 확률 행동, seed 1000–1029):

| 체크포인트 | 결과 | n | pbt5 return | pbt8 return | 차이의 주 원인 |
|---|---|---|---|---|---|
| 0.65M | 못 잡음 | 16 | -96.6 | -97.1 | |
| 0.65M | 잡고 운반 전 | 7 | -94.0 | -95.0 | 끌림 -0.4 |
| 0.65M | 운반 이상 (h_peak 중앙 19 mm) | 7 | -108.8 | -111.9 | 끌림 -2.7 (pbt5 -0.3) |
| 1.1M | 운반 이상 (h_peak 중앙 22 mm, 성공 2) | 20 | -83.3 | -85.6 | 끌림 -1.0 |

pbt5와 순서는 같다(1.1M에서 운반 > 잡기 > 못 잡음). 끌림 비용이 운반 에피소드를 2–3점 더 깎는다. 20 mm 높이 정도로는 높이 점수의 이득이 Φ/6로 줄어든 다른 단계 점수와 거의 상쇄된다. 40 mm에 일찍 닿아야 이득이 커진다.

학습 로그에 `episode/` 지표를 더했다(`h_peak_mm_mean`, `h_peak_ge40_rate`, `drag_mm_mean`, `r_<항목>` 에피소드 합 평균). pbt7 같은 붕괴는 `stage/grasp_rate`와 `episode/r_*`로 바로 보인다.
`--learner-cores 40-47`: env worker가 코어를 고른 뒤 학습기만 고정한다. `taskset -c ... python -m pure_rl.train`으로 띄우면 worker도 그 코어 안에서 고르므로 겹친다. 같은 기계에 같은 seed run이 둘이면 `--core-offset`으로 worker 코어를 나눈다.

검증 작업자 6개(사용자 결정 2026-12-10, 다음 run부터): 검증 동안 학습이 멈춰 코어가 비고, 병렬 검증은 순차와 결과가 같다. i7-12700에서 검증이 시간의 약 15%(50k마다 약 70초)였다. 작업자 하나에 약 650 MB가 들므로 메모리를 확인한다. 이 PC의 teacher_pbt9_s20060(2026-12-10 03:00 시작)은 `--eval-workers 2`로 돌고 있고 그대로 둔다. 다른 PC는 s20060과 겹치지 않는 seed를 쓴다.

```bash
# 12스레드 PC (bench: 2스레드 6.2 ms)
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt9.yaml --obs-mode privileged --seed 20132 --run-name teacher_pbt9_s20132 --val-offset 50000 --eval-workers 6 --threads 2
# EPYC 서버 (bench: 물리 코어 8개 고정 8스레드 5.7 ms; pbt7b와 같은 seed면 --core-offset으로 worker 코어를 나눔)
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt9.yaml --obs-mode privileged --seed 20096 --run-name teacher_pbt9_s20096 --val-offset 50000 --eval-workers 6 --threads 8 --learner-cores 40-47
```

## 실험 pbt8 — pbt3 점수 그대로 + 40 mm까지 선형 높이 점수 (`reward-hs11-post-lift-potential`)

사용자 결정(2026-12-10). 원인: pbt7(이 PC, 4 스레드)은 0.66M에 grasp_rate 0.52까지 올랐다가 0.94M에 0.04로 잡기를 그만뒀다.
0.65M 체크포인트 확률 행동 24 에피소드(seed 1000–1023): 잡은 에피소드 return -104(시간 -89.4, 큐브 이탈 -7.7, 끌림 -2.4, shaping -4.5),
안 잡은 에피소드 -98. 40 mm 제자리 들기 전에는 운반 단계와 성공 보너스가 닫혀 있어서, 잡아도 얻는 것은 시간 비용 몇 스텝뿐이었다.

pbt8(`pure_rl/reward_pbt8.py`, `pure_rl/config_pbt8.yaml` = pbt7 config에서 reward_version만 다름, 학습 스레드 4):
- pbt3 potential을 그대로 둔다: 12.5 mm 들기 점수, 어디서든 12.5 mm면 운반 단계, 성공 보너스(들기 조건 없음).
- 단계 1–4에 높이 점수 `min(1, h_peak / 40 mm)`를 단계 하나 분량으로 더하고 potential을 6으로 나눈다(L ≤ 1, 단계당 16.7).
  h_peak는 잡은 동안의 최고 높이: 내려놓아도 유지, 떨어뜨리면 0.
- 바닥 끌림 비용은 pbt7과 같다: 1.0 /mm, 단계 1 이상 또는 환경의 첫 성공 이후 단계 0.

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt8.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt8_s20060 --val-offset 50000 --eval-workers 2
```

새 PC에서는 먼저 학습 스레드 수를 잰다(1분): `PYTHONPATH=. python tools/bench_update.py --threads 1 2 4 8`. 가장 빠른 값을 `--threads N`으로 준다.

## 실험 pbt7 — pbt6a + 처음 자리에서 40 mm 들기 + 학습 스레드 4 (`reward-hs11-post-lift-potential`, 이 PC, pbt5와 동시)

사용자 결정(2026-12-09). 원인: pbt5 2.90M(clean seed 1000–1039, 40/40 성공)은 큐브를 목표에서 95 mm(중앙값) 떨어진 곳에서 잡고, 바닥에 댄 채 70 mm를 끌고 간 뒤, 목표 8.7 mm 앞에서 한 step만 12.5–19 mm(중앙값 14.6) 들었다 내려놓았다. pbt3 potential의 단계 1은 높이만 보고(끌어도 손해 없음), 단계 2는 목표 가까이에서 시작할수록 높고, 12.5 mm만 넘으면 들기로 인정된다. 그 정책의 로봇-바닥 접촉도 대부분 이 끄는 구간에서 생겼다.

pbt6a에서 바꾼 것(`pure_rl/reward_pbt7.py`, `pure_rl/config_pbt7.yaml`):

1. 들기 인정(carried): 잡은 채로 큐브 바닥 40 mm 이상, 그때 큐브가 에피소드 첫 step의 자리(스폰)에서 10 mm 안. 단계 2–4는 이것이 필요하다.
2. 단계 1: 1 + min(1, u / 40 mm) × 10 mm / (10 mm + 스폰에서 벗어난 거리).
3. +100 성공 보상은 이 에피소드에서 제자리 들기가 인정됐을 때만. judge 성공(평가)은 그대로이고 info `lifted_in_place`로 따로 본다. potential만으로는 최적 행동이 거의 바뀌지 않아서(합이 상쇄됨) 실제 보상에 넣었다.
4. 바닥 끌림 비용 1.0 /mm(pbt6a와 같음), 첫 성공 뒤에는 단계 0도.
5. 관측: 스폰에서 벗어난 xy는 rel_at_lift 칸, 제자리 들기 표시는 grip_at_place 칸(pbt3에서 쓰지 않던 칸).
6. `training.threads: 4`: 이 PC에서 update 1회 12.3 → 7.3 ms(1 → 4 스레드). 학습 프로세스만 코어에 고정하는 것은 효과가 없었다(12.2–12.3 ms).

확인: pbt5 2.90M 정책을 pbt7 환경에서 돌리면 6/6 실패(관측이 달라짐, 제자리 들기 없음). 추가 학습 대신 처음부터 4M.

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt7.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt7_s20060 --val-offset 50000 --eval-workers 2 --core-offset 12
```

`--core-offset 12`: pbt5(seed 20060)의 env 작업자가 코어 0–11을 쓰므로 12부터 고정한다.

**pbt7b (다른 PC, pbt6a/pbt6b 대신; 사용자 결정 2026-12-09):** pbt7에서 바닥 끌림 비용만 3.0 /mm(`pure_rl/config_pbt7b.yaml`). 학습 스레드 4는 이 PC 측정값이므로 다른 PC에서는 다시 재고 정한다(`--threads N`으로 덮어쓸 수 있다).

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt7b.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt7b_s20060 --val-offset 50000 --eval-workers 2
```

**pbt5 중단 (사용자 결정 2026-12-09):** 3.26M에서 멈췄다(마지막 체크포인트 3.25M). pbt3/pbt5는 끌고 가서 살짝 드는 정책이라 4M까지 돌릴 의미가 없다고 판단했다. pbt3 1.85M도 같았다(seed 1000–1019: 잡은 뒤 바닥에서 93 mm 끌기, 최대 13.9 mm). 볼 것: 단계 1 진입 뒤 40 mm까지 드는지(lifted_in_place 비율), 첫 성공 시점, 바닥 끌림.

## 실험 pbt6a / pbt6b — pbt5 + 바닥 비용을 끌린 거리(mm)에 비례 (`reward-hs11-post-lift-potential`; 돌리지 않음, pbt7/pbt7b로 대체)

사용자 결정(2026-12-09): 끌린 거리를 거의 0으로. 비용 값을 측정으로 정하고 처음부터 4M, 다른 PC에서 두 값을 돌린다. pbt5에서 바닥 항만 바꿨다(`pure_rl/reward_pbt6.py`, `pure_rl/config_pbt6a.yaml`, `pure_rl/config_pbt6b.yaml`).

- 바닥 항: 단계 1 이상에서 step마다 -c × (그 step에 로봇이 바닥 위를 미끄러진 거리, mm). 물리 표본마다 바닥에 닿은 로봇 geom 중 가장 빠른 수평 속도 × dt를 더한다(`SceneMonitor.robot_floor_drag_mm`). 허용 오차 없음. 단계 0은 그 환경에서 첫 성공 에피소드가 나오기 전까지 무료이고, 그 뒤로는 단계 0에도 같은 비용을 매긴다(사용자 결정 2026-12-09; 환경별 표시, reset해도 유지). 근거: pbt5 2.7M에서 잡기 전 접촉이 접촉 표본 203개 중 81개, 한 에피소드는 단계 0에서 114 ms·15.6 mm 끌림.
- pbt6a c = 1.0 /mm, pbt6b c = 3.0 /mm.
- 근거(pbt5 s20060 체크포인트, 학습 때처럼 확률적 행동, 40회씩): 잡은 뒤 끌린 거리는 1.4M에서 가장 컸다(평균 3.5, p90 6.4, 최대 7.9 mm). 단계 1 진입 +20 ÷ 6.4 = 상한 3.1 /mm. 끌림을 피하는 2–3 step 시간 비용 ≈ 0.5 ÷ 중앙값 1.3 mm = 하한 약 0.4 /mm(추정). pbt6a는 가운데, pbt6b는 상한 근처.
- pbt5 2.1M(결정적, 60회): 바닥 닿은 에피소드 60 %, 끌린 거리 중앙값 1.3 / 최대 5.6 mm, 이때 pbt5 바닥 항은 에피소드당 약 0.3.
- 확인: 무작위 행동 30회에서 바닥 항 외 보상 항은 pbt5와 같다.

다른 PC(같은 seed라도 PC·라이브러리·n_envs가 다르면 결과는 이 PC와 다르다. 이 PC 버전: mujoco 3.11.0, stable-baselines3 2.9.2, torch 2.9.1, numpy 1.26.4):

```bash
git clone https://github.com/yyouseong/so101-pure-rl-10hz.git && cd so101-pure-rl-10hz && git checkout reward-hs11-post-lift-potential
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_pbt6a.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt6a_s20060 --val-offset 50000 --eval-workers 2 > outputs/teacher_pbt6a_s20060.log 2>&1 &
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_pbt6b.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt6b_s20060 --val-offset 50000 --eval-workers 2 > outputs/teacher_pbt6b_s20060.log 2>&1 &
```

볼 것: pbt6b가 1–1.5M에서 잡기를 꺼리는지(lift 비율, 단계 1 진입), 첫 성공 뒤 단계 0 비용 때문에 큐브에 다가가기를 꺼리는지(pbt5 1.2M 확률적 정책의 단계 0 끌림은 에피소드당 평균 5.5 mm, 최대 38 mm → pbt6b 평균 약 -16), 끌린 거리.

## 실험 pbt5 — 접힌 준비자세 + 충돌 거부 끔 + 잡은 뒤 바닥 접촉 비용 + 조기 종료 없음 (`reward-hs11-post-lift-potential`, 이 PC)

사용자 결정(2026-12-09). pbt3에서 네 가지만 바꿨다(`pure_rl/config_pbt5.yaml`, `pure_rl/reward_pbt5.py`).

1. 준비자세: SO-101 접힌 자세(사용자가 준 사진). `task.ready_qpos: [0, -1.72, 1.66, 0.90, 0, 0.40]`. 사진을 MJCF 렌더와 비교해 정한 값이고, jaw 끝은 바닥 위 14.5 mm, gripperframe은 base 기준 x 0.188, z 0.017이다. 실물 관절값을 받으면 바꾼다.
2. 충돌 거부 끔(`task.collision_rejection: false`): ~/real_degraded처럼 환경 충돌 검사 없이 작업공간 상자(EEF_LOW/EEF_HIGH)만 목표를 자른다.
3. 바닥 비용: 단계 1 이상(잡은 뒤)에서 step마다 -1.0 × (로봇-바닥 접촉 물리 표본 / 25). 단계 0은 매기지 않는다(hs8, hs12에서 첫 들기 전 바닥 비용이 탐색을 얼렸다). 접촉으로 에피소드가 끝나지 않는다.
4. `training.early_stop: false`, 4M step. 30/30 검증에서 멈추지 않는다.

확인: pbt3 1.85M을 새 준비자세에서 그대로 돌리면 clean 1/20. 무작위 행동 30회 중 10회가 바닥에 닿았고 모두 단계 0이라 바닥 비용 0. 시험용 직선 이동으로 접힌 자세에서 큐브 위치까지 0.2 mm 안에 도달, 기울기 75°.

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt5.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt5_s20060 --val-offset 50000 --eval-workers 2
```

볼 것: 단계 0 바닥 접촉(비용 없음)이 남는지, 잡은 뒤 비용 때문에 잡기를 피하는지(lift 비율), `floor_touch_steps`.

## 실험 pbt4 — pbt3 + 0단계 "집게 사이" 점수 + 큐브 밀기 비용 + 이탈 부트스트랩 (`reward-hs11-post-lift-potential`, 다른 PC)

행동(side4)·γ 0.998·gSDE·접촉 비종료·준비 자세 시작·[256, 256]·관측은 pbt3과 같습니다. 바뀌는 것은 0단계 potential과 스텝 비용 하나입니다(사용자 결정 2026-12-08).

### 왜 (pbt3 s20060 700k–750k 진단)
- 결정적 정책: DEV 101–108 8개 모두 0단계에서 600 스텝 시간 초과. 집게 중점이 큐브에서 9–17 cm 떨어진 곳을 맴돌고 큐브를 건드리지도 않습니다(750k, 101–104 추적).
- pbt3 0단계는 ½·접근 + ½·[집게 사이]·χ라서, 열린 집게 사이에 큐브를 넣어도 닫기 전까지 0점입니다. 접근 항은 이미 집게 중점–큐브 거리입니다.
- 큐브 이탈(학습 에피소드 5–11%, 별도 rollout 80번 중 3번)은 모두 잡기 전 0단계에서 생겼습니다. 옆으로 누운 집게가 큐브를 판 위로 쓸거나 끌어서 작업공간 가장자리(|y| > 0.13, x < 0.14)를 넘겼습니다. 운반 중에 놓쳐서 나간 경우는 없었습니다. pbt3에서는 큐브를 미는 데 비용이 없고 나갈 때만 −100입니다.

### 변경 (`pure_rl/reward_pbt4.py`)
1. **0단계 potential:** ½·0.09/(0.09 + d) + ¼·[집게 사이] + ¼·[집게 사이]·χ. 열린 집게 사이에 큐브가 들어오면 ¼, 닫으면 나머지 ¼. 최대값 1은 그대로라 0→1이 이어집니다. 1단계 이후는 pbt3과 같습니다.
2. **밀기 비용:** 0단계로 끝나는 스텝마다 −50 × (큐브 xy 이동 m), 즉 1 cm당 −0.5. 쥔 뒤(1단계 이상)에는 0입니다. 손으로 짠 옆 잡기(진단 전용)도 잡으면서 큐브를 3–4 cm 밀었습니다(1.7–5.3 cm). 1 cm당 1점이면 잡기 한 번에 3–4점이 들어 큐브에 다가가는 것 자체를 꺼릴 수 있어서(hs8·hs12 바닥 벌점 교훈) 0.5로 정했습니다.
3. 나머지 보상(100(γL' − L) − (100/600)(1 − L') + 100[깨끗한 성공] − 100[큐브 이탈] − 0.1[바닥 5 스텝 초과])은 pbt3과 같습니다.
4. **큐브 이탈은 부트스트랩 종료 (`task.cube_out_bootstraps: true`, 사용자 결정 2026-12-08):** −100을 주고 에피소드를 끝내는 것은 같지만, 학습에서는 시간 초과처럼 truncation으로 넘겨 다음 상태 가치를 이어 받습니다(SB3 `TimeLimit.truncated`).
   - 이유: pbt3이 900k 무렵부터 큐브를 일부러 밀어내 에피소드를 끝냈습니다(학습 에피소드 이탈 s20060 3.6% → 23% → 56%, s20096 11% → 32% → 33%). 같은 시기에 자동 엔트로피 계수 α가 s20060 0.006 → 0.024 → 0.085, s20096 0.013으로 올랐습니다.
   - SAC 목표값은 스텝마다 −α·log π를 더하고, 평형에서 log π ≈ 4(목표 엔트로피 −4)라서 살아 있는 동안의 비용은 약 4α/(1 − γ) = 2000α입니다. 시간 비용(약 −80)까지 더하면 α가 약 0.012를 넘을 때 −104(이탈)로 끝내는 편이 낫다고 배웁니다.
   - truncation이면 끝낸 뒤에도 같은 가치를 이어 받으므로, 끝내서 얻는 이득이 없고 −100만 남습니다. 성공 종료는 그대로 terminal입니다.

### 확인
- `tests/test_pbt4_push.py` 6개: 설정이 보상 버전·`cube_out_bootstraps` 말고 pbt3과 같음, 큐브 이탈이 pbt4에서는 truncation·pbt3에서는 terminal(둘 다 −100), 0단계 단조·연속(열린 집게 사이 0.75, 닫음 1.0, 쥠 1.0), 밀기 비용이 0단계에서만 붙음, 환경 보상 항 합. 전체 218개 통과.
- 손으로 짠 옆 잡기(DEV 101–106): 성공 3/6, 성공한 경우 리턴 +144–146, 0단계 "집게 사이" 스텝 28–46.

### 볼 것
- 결정적 검증에서 0단계를 벗어나는지(pbt3 750k: 들기 17%/7%), "집게 사이" 도달 비율.
- 큐브 이탈 비율(pbt3 700k까지 5–11%, 900k 이후 33–56%)과 α, 큐브에 다가가기를 피하는지(접근 L이 0.05 근처에 머무는지).

### 알려진 문제 — 작업공간 x 상한이 목표 바로 뒤에 있음 (2026-12-09 기록, 아직 안 고침)
- 큐브 이탈 판정(`judge.cube_xy_in_workspace`)은 큐브 중심 x ∈ [0.14, 0.41], y ∈ [−0.13, 0.13]입니다(`kinematics.py` CUBE_X/CUBE_Y, week11 `task.workspace`에서 가져옴). 과제 PDF에는 이런 작업공간 이탈 규칙이 없습니다.
- 목표 중심은 x 0.390이고 목표 영역은 x [0.365, 0.415]입니다. 큐브 밑면이 다 들어가려면 중심이 0.3775–0.4025여야 하는데, 이탈 경계 0.41이 목표 바깥 끝(0.415)보다 안쪽에 있습니다. 목표 중심을 2 cm만 지나쳐도 −100으로 끝납니다.
- pbt3 영상에서 실제로 일어났습니다.
  - s20060 1.05M seed 611: 큐브를 쥔 채 판 위로 끌어 목표(x 0.397)까지 가서 놓은 뒤, 팔이 계속 밀어 x 0.414가 되어 이탈했습니다(−127). `outputs/videos/pbt3_s20060_1050k_fly_seed611_v0.5.mp4`
  - s20060 950k seed 511: 잡기 전 큐브(x 0.383, y −0.079)를 밀어 x 0.410에서 이탈했습니다. `outputs/videos/pbt3_s20060_950k_out_seed511.mp4`
- 영향: 목표 근처로 밀거나 끌고 가는 행동이 곧장 이탈 벌점과 붙어 있어, 큐브를 목표 쪽으로 옮기는 것 자체를 꺼리게 할 수 있습니다. 고치려면 x 상한을 목표 바깥으로 넓히는 것(예: 0.45)을 사용자가 정해야 합니다(물리·판정 변경).

### 실행
```bash
git fetch && git checkout reward-hs11-post-lift-potential && git pull
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt4.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt4_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt4.yaml --obs-mode privileged --seed 20096 --run-name teacher_pbt4_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```

## 실험 pbt3 — 옆 잡기 4D 행동 + 이어지는 5단계 potential (`reward-hs11-post-lift-potential`)

pbt2(γ 0.998, gSDE, 접촉 비종료, 항상 준비 자세에서 시작, [256, 256])에 아래를 바꿉니다(사용자 결정 2026-12-08).

### 왜 (pbt1 60만 진단, real_truth 비교)
- pbt1 정책은 큐브에서 11~16 cm 떨어진 곳에서 손목을 −2.7 rad 돌려 움직이는 집게를 바닥에 대고 600 스텝을 보냈습니다. 바닥에 닿은 자세에서는 행동 필터가 무작위 행동의 85%를 거부해 팔이 굳고, critic은 그 상태(−103)를 준비 자세 근처(−125~−137)보다 높게 봤습니다.
- hs7/hs14 level의 0단계는 reach·centre·tilt·yaw·gap 다섯 항의 평균이라 15 cm 다가가도 1.5/100점이고, tilt·yaw는 손목만 돌려도 올라갑니다. 집게가 큐브를 감싸는 순간 +24점이 한 번에 뜁니다.
- real_truth의 Φ는 거리 하나로 접근을 끌고(15 cm에 약 6점), 단계 경계가 이어지며, 손목은 규칙으로 고정입니다.

### 변경
1. **옆 잡기 4D 행동 (`task.action_mode: side4`, `pure_rl/action.py` SIDE_*):** `[dx, dy, dz, g]`.
   - 손가락 기울기 75° 고정, wrist_roll +90° 고정(집게가 좌우로 닫혀 큐브 옆면을 잡음). 기울기는 이전 지령 기울기에서 스텝당 0.22 rad씩 75°로 옮깁니다(준비 자세 x 0.22, z 0.11에서는 75°가 닿지 않음). 75°가 안 닿는 곳에서는 지금 기울기를 유지합니다.
   - 그리퍼 절대값: −1 = 닫힘 한계(−0.175), +1 = 1.0 rad(집게 간격 94 mm). 큐브를 쥐면 0.11 rad, 28 mm.
   - 측정(관절 목표 직접, DEV 101–112): 집게 중점을 큐브 위에, gripperframe을 작업공간 하한 8 mm에 두고 닫아 들기 12개 중 11개 성공(큐브 yaw 무관). 90°는 손목 한계·바닥 접촉, 60°는 바닥 접촉. x 0.25–0.41, |y| ≤ 80 mm, 8–70 mm 180곳 중 171곳에서 정확히 75°(나머지 x ≤ 0.27 낮은 곳 68–73°).
   - 실제 행동 인터페이스로 손으로 짠 순서(진단 전용)를 돌리면 DEV 10개 중 4개 성공, Φ가 0 → 1 → 2 → 4 → 5로 오르고 리턴은 +148(실패 −46).
2. **potential (`pure_rl/reward_pbt3.py`), Φ ∈ [0, 5], L = Φ/5:**
   - 0 접근: ½·0.09/(0.09 + d) + ½·[집게 사이]·χ. d = 집게 중점–큐브 중심, χ = 집게 간격 94 → 28 mm 닫힘 정도.
   - 1 쥠: 1 + min(1, u/12.5 mm). 쥠 = 두 집게 접촉 ∧ (집게 사이 ∨ 들림).
   - 2 운반(쥔 채 12.5 mm 이상 든 적 있음, 래치): 2 + ½·far + ½·near. e = 큐브–목표 중심 xy, dz = max(0, u − e), far = max(0, 1 − (e + dz)/0.15), near = 0.025/(0.025 + hypot(e, u)).
   - 3 놓음(목표 안에 놓임, 로봇 접촉 없음): 3 + min(1, (간격 − 28 mm)/10.4 mm).
   - 4 유지: 4 + 유지 비율(2 s).
   - 0→1(d = 0, 다 닫힘), 2→3(목표 위, u = 0)은 이어지고, 1→2만 목표에 가까울수록 최대 +1. 손목 항은 없습니다.
3. **보상:** pbt1과 같은 `100(γL' − L) − (100/600)(1 − L') + 100[깨끗한 성공] − 100[큐브 이탈]`에 **로봇이 바닥에 5 스텝 넘게 연속으로 닿아 있는 동안 −0.1/스텝**(종료 아님, 들기 전 짧은 접촉엔 0).
4. **관측(Markov):** 바닥 슬롯 = 연속 접촉 길이/6(최대 1), 참조 슬롯 = [운반 래치, 들어 올린 최고 높이, 보너스 잃음 ±1, 0].

### 확인
- `tests/test_pbt3_side.py` 4개: Φ 단계 연속성(0→1, 2→3), 접근·운반·내리기에서 Φ 증가, 놓친 뒤 Φ 반납, floor_stuck 항, side4가 준비 자세에서 75°·roll +90°로 가고 IK 거부 없음, 관측 슬롯. 전체 212개 통과.
- 6k smoke: 저장·로그 정상.

### 볼 것
- 처음부터 시작한 에피소드의 0단계 L(0.05 → 0.2)과 1단계 도달, 바닥 연속 접촉, 큐브 이탈.
- DAgger 학생(`distill.py`)은 6D 기준이라 pbt3 교사에 맞게 고쳐야 합니다.

### 실행
```bash
git fetch && git checkout reward-hs11-post-lift-potential && git pull
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt3.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt3_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt3.yaml --obs-mode privileged --seed 20096 --run-name teacher_pbt3_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```

## 실험 pbt2 — pbt1 + 참고 구현의 나머지 설계(4D 행동, 항상 준비 자세에서 시작, [256, 256]) (`reward-hs11-post-lift-potential`, 다른 PC)

보상·종료·γ 0.998·gSDE는 pbt1과 같습니다(`pure_rl/reward_pbt2.py`는 pbt1 보상을 그대로 씁니다). 바뀌는 것은 사용자 결정(2026-12-08, "다른 것들도 적용")에 따른 세 가지입니다.

### 변경
4. **4D 행동 (`task.action_mode: xyz_grip4`, `pure_rl/action.py`):** `[dx, dy, dz, g]`.
   - xyz: 지금과 같음(gripperframe 상대 이동 8/8/5 mm, 작업공간 clip, 재시도 배율, 드라이버 경로 충돌 검사).
   - 그리퍼: 절대 목표 각도. −1 = MJCF 닫힘 한계(−0.175), +1 = 열림 한계(1.745). 스텝당 0.22 rad 제한은 그대로.
   - wrist_flex: 손가락 기울기 규칙. 이 모델은 세 피치 관절 축이 평행해서 손가락 축이 연직에서 π/2 − (lift + elbow + wrist_flex)만큼 기웁니다(측정, 오차 0.05 안). IK가 wrist_flex = π/2 − tilt(x) − lift − elbow로 묶어 한 번에 풉니다.
   - tilt(x): x 0.300까지 0°, 0.325 20°, 0.35 40°, 0.375 50°, 0.40 55°(선형 보간). z 8–100 mm, |y| ≤ 120 mm에서 1 mm 안에 닿는 최소 기울기(0.325 15–25°, 0.35 30–35°, 0.375 40–45°, 0.40 45–50°)보다 약 5° 큽니다. 높이 올리면(x 0.30 근처, z ≥ 60 mm) wrist_flex가 한계(1.658)에 걸려 최대 15° 더 기웁니다. 잡는 높이(z ≤ 30 mm)에서는 규칙대로입니다.
   - wrist_roll: 0 고정(참고 구현과 같음). 큐브 yaw는 정책이 밀어 돌리거나 그대로 쥐어야 합니다.
   - 관측의 행동 슬롯 6개는 유지하고 `[dx, dy, dz, 0, 0, g]`로 채웁니다.
5. **항상 준비 자세에서 시작 (`visited_state_resets: false`).** archive 재시작이 없습니다.
6. **[256, 256]** (SB3 SAC 기본값, 참고 구현과 같음).

### 확인
- `tests/test_pbt2_action.py` 4개: x 0.175–0.40, y ±0.12, z 8–100 mm 격자에서 IK 오차 < 1 mm, 기울기 규칙(한계가 아니면 정확히), 손가락 축 = 피치 합, 그리퍼 절대 매핑, env에서 roll 0·기울기·그리퍼 열림/닫힘, archive 없음. 전체 208개 통과.
- 손으로 짠 진단 제어(학습에 쓰지 않음, 집게 중점을 큐브로, 반쯤 연 뒤 닫고 들기)로 DEV 10개 중 2개를 들었습니다. 이 인터페이스로 잡아 들 수 있다는 확인입니다.
- 6k 스텝 smoke: 행동 4D, gSDE, γ 0.998, [256, 256]으로 저장됨.

### 볼 것
- 처음부터만 시작하므로 들기까지 걸리는 스텝(이 PC의 pbt1은 archive를 씁니다).
- 큐브 yaw가 45° 가까울 때 잡는지(roll 고정의 영향), `max_floor_run`, `out_of_workspace`.
- DAgger 학생(`distill.py`)은 6D 행동 기준이라 pbt2 교사를 쓰려면 고쳐야 합니다.

### 다른 PC 실행
```bash
git fetch && git checkout reward-hs11-post-lift-potential && git pull
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt2.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt2_s20060 --val-offset 50000 --eval-workers 2
# 두 번째 seed를 함께 돌리면:
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_pbt2.yaml --obs-mode privileged --seed 20096 --run-name teacher_pbt2_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```

## 실험 pbt1 — 정석 PBRS + 단계별 시간 비용, 로봇 접촉은 종료 조건에서 제외 (`reward-hs11-post-lift-potential`)

버전 이름은 여기서 새로 시작합니다(pbt = potential-based shaping + time cost).

### 왜 (hs13 1.16M 상태, 참고 구현과 비교)
- hs13 s20060의 학습 에피소드 99.9%가 바닥 접촉으로 끝났고, 연속 접촉 길이가 모두 6 스텝(허용 5 + 1)이었습니다. 3단계 진척을 받은 뒤 바닥을 눌러 끝내는 것입니다.
- v10–hs14의 세 국소 최적(받고 끝내기, 얼어붙기, 눌러앉기)은 모두 정책이 고를 수 있는 종료(로봇 바닥 접촉, 충돌) 또는 머무는 동안의 양수 보상에서 나옵니다.
- 같은 과제를 시뮬 88/100으로 푼 참고 구현(SAC)은 큐브 이탈만 실패로 끝내고, 종료 시 Φ' = 0인 PBRS와 단계가 높을수록 작은 시간 비용을 씁니다. pbt1은 이 설계 원리만 우리 코드로 옮깁니다(행동 6D는 그대로).

### 변경 (사용자 결정 2026-12-08: 1~3만)
1. **종료:** `task.robot_contact_ends: false`. 로봇 바닥 접촉·충돌은 기록만 하고 에피소드를 끝내지 않습니다. 실패 종료는 큐브의 작업공간 이탈뿐입니다. 접촉 뒤의 성공(hs13 허용 범위를 넘은 바닥 접촉 또는 충돌)은 에피소드를 끝내지만 보너스가 없고, `is_success`에도 들어가지 않습니다(`task_done`에만 기록). 관측의 바닥 슬롯은 보너스를 잃으면 1입니다.
2. **보상 (`pure_rl/reward_pbt1.py`):** `r = 100(γL' − L) − (100/600)(1 − L') + 100[깨끗한 성공] − 100[큐브 이탈]`. L은 hs14의 (단계 + 진척)/7 (현재 상태, Markov), 큐브 이탈 스텝은 L' = 0.
   - shaping은 할인 합이 γ^T·100·L_T − 100·L_0으로 경로와 무관해서 진척을 챙겨 끝낼 수 없습니다. 이탈은 쌓은 100·L을 반납합니다.
   - 시간 비용은 매 스텝 음수라 어디에 머물러도 손해이고, 같은 시작에서 한 단계 높이 머물수록 가치가 약 12.6 높습니다(테스트). v9의 PBRS 신호 소실(B5)을 이 항이 막습니다.
3. **γ 0.998, gSDE (`use_sde: true`, `sde_sample_freq: 16`).** 300 스텝 뒤 성공의 현재 가치가 0.05 → 0.55배가 됩니다.

### 확인
- `tests/test_pbt1_reward.py` 4개: 항 값, shaping 소거(무작위 경로), 들고 이탈 < 들고 머물기, 단계별 머물기 가치 증가, judge가 접촉을 기록만 함, env에서 접촉 뒤에도 계속 진행·관측 슬롯·보관 상태 깨끗함. 전체 테스트 통과.
- 8k 스텝 smoke(2 env): gSDE·γ 0.998로 저장되고, 바닥 접촉 에피소드가 600 스텝까지 이어집니다(무작위 정책 리턴 약 −97).

### 위험
- 엔트로피 비용(α·log π, hs11에서 스텝당 약 0.047)까지 더하면 0단계에 계속 머무는 가치(약 −107)가 큐브 이탈(−100)보다 낮습니다. 다만 큐브까지 가면 접근 진척(최대 1/7, 반납 14)이 생겨 이탈이 −114로 더 나빠집니다. `out_of_workspace` 비율을 봅니다.
- 접촉이 끝나지 않으므로 바닥에 대고 미는 행동이 길어질 수 있습니다. `floor_touch_steps`, `max_floor_run`, VAL collision을 봅니다.

### 실행 (이 PC, hs13을 1.38M에서 멈추고 2026-12-08 16:41 시작)
```bash
cd ~/so101-pure-rl-10hz-hs7
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_pbt1.yaml --obs-mode privileged --seed 20060 --run-name teacher_pbt1_s20060 --val-offset 50000 --eval-workers 2 > outputs/teacher_pbt1_s20060.log 2>&1 &
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_pbt1.yaml --obs-mode privileged --seed 20096 --run-name teacher_pbt1_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4 > outputs/teacher_pbt1_s20096.log 2>&1 &
```

## 실험 hs14 — 현재 상태만으로 정하는 매 스텝 보상, 단계별로 가파르게 증가 (`reward-hs11-post-lift-potential`)

### 왜 재구성했나 (v10–hs13 전체 검토)

실패는 세 가지 국소 최적을 돌아가며 반복했습니다.

| 국소 최적 | 만든 보상 구조 | 실험 |
|---|---|---|
| 주차 (안전한 단계에 머물기) | 현재 단계 점수를 매 스텝 지급, 다음 단계 이득(+0.14)이 실패 손실(0.15–0.29/스텝)보다 작음 | v14, hs1–hs6 |
| 챙기고 끝내기 | 한 번만 받는 진행 보상 + 바닥 종료 무비용, SAC 엔트로피 생존 비용 | v10–v13, hs7, hs9–hs11 (바닥 종료 92–99 %) |
| 얼어붙기 / 멈추기 | 실패·바닥 비용 또는 반납이 초반 탐색에 걸림 | v12, hs8, hs12, hs10 |

hs7–hs13은 B, P, start_best, F′ 같은 이력 의존 장치를 덧붙여 왔습니다. 학습 중 성공의 99 % 이상은 stage 6 재시작에서 나왔고, stage 5 재시작 상태는 hs7 이후 한 번도 저장되지 않았습니다(병목: stage 4 → 5).

### 변경 (보상 안에서만, hs11의 stage 항 B·C·O, hs13 판정 유지)

- D: 매 스텝 r(s) = 단계 k의 하한 + (상한 − 하한) × 단계 안 진행도. stage 0–2: 0 → 0.05, stage 3: 0.05 → 0.30, stage 4: 0.30 → 0.55, stage 5: 0.55 → 0.70, stage 6: 0.70 → 0.85. 성공 +100, 충돌·작업 영역 이탈 −100, 실패한 스텝은 0. B, P, 반납, 바닥 비용 없음.
  - 최대 0.85 < (1 − γ) · 100이라 어디에 머물러도 성공보다 낮습니다.
  - 들어 올린 뒤 r ≥ 0.30이라 끝내면 양수 스트림을 잃습니다. 바닥 비용 없이도 진행에 비례한 종료 비용이 생깁니다.
  - 잡기 전 상한 0.05는 엔트로피 비용(0.047) 수준입니다. 0.10으로 probe했을 때 stage 2 주차(+2.4)와 닫고 들기(+2.5)가 같았습니다.
- E: stage 5는 hs1의 조건(들린 상태, 목표 10 mm 안)이며 hs10 Z, hs11 H의 이동·머무름 조건을 뺐습니다. 스쳐 지나가도 그 스텝만 조금 더 받을 뿐입니다.

### 장면 검증 (hs11 185만 정책의 상태, γ = 0.99, 스텝당 0.047을 뺀 soft, `scratchpad/probe_hs14_slot.py`: hs11 정책이 평소 관측을 받도록 probe에서만 B/P 슬롯을 유지)

| 분기 | 이어가기 | hs13 | hs14 |
|---|---|---|---|
| stage 4 | 목표에 내려놓기 (성공 24/28) | 65.7 | 73.1 |
| | 목표 위 떠 있기 | 11.5 | 44.4 |
| | 옮기고 들고 있기 | 9.6 | 41.9 |
| | 현재 정책 (내려놓고 끝내기) | −9.7 | 4.2 |
| stage 3 | 50 mm 들고 있기 | 12.8 | 32.2 |
| | 잡은 채 바닥에 머물기 | −4.7 | 7.9 |
| stage 2 | 그 자리에 머물기 | −3.3 | −1.1 |
| | 닫고 들기 (진단용 스크립트, 17/29 lift) | 12.5 | 2.0 |
| ready | 가만히 / 현재 정책 | −4.1 / 30.4 | −4.0 / 1.4 |

위험: stage 2에서 닫기의 이점(+3.1)이 작고, ready 리턴이 작아 초반 탐색의 끌어당김이 hs13보다 약합니다.

### 테스트

`tests/test_hs14_reward.py` 6개(net256 설정 포함) 추가.

### 다른 PC: hs14 + [256, 256] 네트워크 (사용자 결정, 2026-12-08)

`pure_rl/config_hs14_net256.yaml`은 `config_hs14.yaml`에서 `training.network_architecture`만 [256, 256]이다. DAgger 학생도 이 설정의 기본값([256, 256])을 쓴다(`distill.py`, `--net-arch`로 바꿀 수 있다).

```bash
git fetch && git checkout reward-hs11-post-lift-potential && git pull
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs14_net256.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs14n256_s20060 --val-offset 50000 --eval-workers 2
```

다른 seed도 run 이름의 seed만 바꿔 돌린다. 한 PC에서 함께 돌리면 두 번째 run부터 `--core-offset 4`처럼 코어를 나눈다.

### 볼 것

- 처음 50만: stage 3 이상 재시작 상태가 쌓이는지, stage 2 주차(timeout 비율과 평균 길이)가 생기지 않는지.
- lift 이후: 학습 에피소드 종료 원인(바닥 종료가 줄어드는지), stage 5 재시작 상태와 place 도달, 성공.

## 실험 hs13 — 짧은 바닥 접촉 허용, 바닥 비용은 들어 올린 뒤에만 (`reward-hs11-post-lift-potential`)

### hs12 3M 결과 (이 PC, s20060·s20096)

- DEV lift 0, max stage 최고 0.13 / 0.27, 성공 0. 마지막 10만 스텝은 대부분 600스텝 timeout이고, 그리퍼가 큐브 쪽으로 내려가지 않았습니다.
- 원인: 처음 25만 스텝에서 hs11은 바닥 접촉 77 %를 겪으며 stage 2–4 상태(재시작 목록 325개)를 모았지만, hs12는 모든 바닥 접촉에 −5를 받아 "내려가면 손해"를 먼저 배웠고 stage 2 이상 상태가 하나도 저장되지 않았습니다(hs8과 같은 방식의 실패).
- hs12 probe는 학습된 hs11 정책의 상태에서 분기해서 이 초반 탐색 효과를 놓쳤습니다.

### 바닥 접촉 측정 (진단 전용, 종료를 끈 상태, `scratchpad/floor_tol.py`, DEV 20개씩)

| 행동 | 에피소드당 접촉 스텝 | 최장 연속 접촉 | 깊이 중앙 / 최대 | 힘 중앙 / 최대 |
|---|---|---|---|---|
| hs11 185만 정책 | 363–529 | 246–525 | 0.16 / 3.7 mm | 3.0 / 35 N |
| hs11 10만 정책 | 0–528 | 1–526 | 0.08 / 2.6 mm | 1.7 / 38 N |
| 무작위 행동 | 0–29 | 1–9 | 0.61 / 4.5 mm | 8.6 / 69 N |
| z = −1 누르기 | 1–2 | 1–2 | 0.51 / 1.3 mm | 5.6 / 30 N |
| 바닥에 대고 끌기 | 10–31 | 3–31 | 0.13 / 1.8 mm | 2.5 / 30 N |

종료를 끄면 hs11 정책은 v11처럼 jaw를 바닥에 대고 머뭅니다. 깊이·힘으로는 대고 있기(0.16 mm, 3 N)와 스치기(0.3–1 mm, 순간 10–38 N)를 나눌 수 없고, 지속 시간으로 나눌 수 있습니다. 과제 PDF에는 바닥 규정이 없습니다(바닥 접촉 = 실패는 v12에서 정한 규칙).

### 변경 (사용자 결정 2026-12-08, 선택지 2, 설계 검토 반영)

- T (판정, `config_hs13.yaml`의 `task.floor_touch_steps: 5`, `task.floor_depth_mm: 3.0`): 로봇-바닥 접촉은 연속 6스텝(0.3 s) 이상이거나 깊이 3 mm를 넘을 때만 실패입니다. 떨어지면 연속 카운터가 0이 됩니다. 짧은 접촉 뒤의 성공도 인정하고 +100을 줍니다. 관측의 바닥 슬롯은 연속 접촉 / 6을 담습니다. 재시작 목록에는 연속 접촉 중이 아닌 상태만 저장합니다. 다른 버전은 이전 규칙(한 번만 닿아도 실패) 그대로입니다.
- F′: 바닥 접촉 실패의 −5는 이번 에피소드의 best가 4/7(들어 올리기)에 도달한 뒤에만 줍니다. 들어 올리기 전 보상은 hs11과 같습니다.
- K: hs12와 같습니다(stage 4에서 0.1 × carry, stage 5–6에서 0.1).
- 지표: `training.monitor.csv`와 info에 `floor_touch_steps`, `max_floor_run`을 추가했습니다. 이전 엄격 기준의 바닥 접촉률은 `floor_touch_steps > 0`으로 계산할 수 있습니다.

### 학습 전 검증 (진단 전용, `scratchpad/probe_early.py`, `probe_hs12.py`)

초반 탐색(hs11 10만 정책 확률적 행동, 무작위 행동, DEV 40개):

| | hs11 할인 리턴 | hs13 할인 리턴 | hs11 바닥 종료 | hs13 바닥 종료 | 바닥 항 합 |
|---|---|---|---|---|---|
| 무작위 | 2.06 | 1.85 | 13 | 3 | 0 |
| 10만 정책 | 2.37 | 2.32 | 28 | 12 | 0 |

분기 probe (hs11 185만 정책의 상태, γ = 0.99, 괄호는 스텝당 0.047을 뺀 soft):

| 분기 | 이어가기 | hs11 | hs13 |
|---|---|---|---|
| stage 3 | 50 mm 들고 있기 | 13.2 (8.6) | 17.5 (12.8) |
| | 현재 정책 | 7.0 (6.4) | 3.8 (2.3) |
| stage 4 | 목표에 내려놓기 | 53.9, 성공 21/28, 바닥 6 | 68.6, 성공 24/28, 바닥 0 |
| | 목표 위 떠 있기 | 8.1 (3.4) | 16.2 (11.5) |
| | 옮기고 들고 있기 | 6.7 (2.0) | 14.2 (9.6) |
| | 내려놓고 바닥 누르기 | −1.3, 바닥 27/28 | −1.1, 바닥 26/28 |
| | 현재 정책 | −4.8 (−5.3) | −8.3 (−9.7) |
| ready / stage 2 | 현재 정책 | 35.1 / 20.3 | 33.2 / 17.5 |

### 테스트

`tests/test_hs13_reward.py` 5개 추가, 전체 194 passed.

### 실행 (이 PC)

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs13.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs13_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs13.yaml --obs-mode privileged --seed 20096 --run-name teacher_hs13_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```

### 볼 것

- 처음 25만 스텝: 재시작 목록에 stage 2 이상 상태가 hs11처럼 쌓이는지(hs12의 얼어붙기 재발 여부).
- `max_floor_run` 분포: 대고 머물기(6스텝 실패)가 늘지 않는지.
- stage 4 재시작 리턴의 부호, place 도달, 성공.

## 실험 hs12 — 들고 있는 동안 스텝 보상, 바닥 접촉 고정 비용 (`reward-hs11-post-lift-potential`)

hs11 위에 보상 두 가지만 더했습니다(`pure_rl/reward_hs12.py`). stage, potential, 관측 슬롯은 hs11과 같습니다.

### hs11 경과와 중단 (이 PC, s20060·s20096)

- s20060: 90만에서 lift가 시작되어 155만에 DEV lift 100 %, max stage 4.00. 그러나 바닥 접촉 100 %, place 0 %, 성공 0.
- s20096: 180만까지 DEV lift 0 (ent_coef 0.0009로 탐색 위축, hs10 같은 seed도 늦게 출발).
- 원인이 확인되어 2026-12-08 02:10에 중단했습니다(s20060 185만, s20096 180만 체크포인트). 최종 정책 파일은 없습니다.

### hs11 원인 (측정, 진단 전용, `scratchpad/why_hs11.py`, `why_hs11b.py`)

- 정책 추적(DEV 10개): 40–44 mm까지 올려 stage 4 진입 스텝(+10~12: best +7.5, P +3~5)을 받은 뒤, 목표 밖으로 7–8스텝에 걸쳐 내려놓고(P만 반납), 5–15스텝 뒤 jaw가 바닥에 닿아 끝납니다.
- SAC 엔트로피가 생존 비용: ent_coef 0.0065 × 평균 log π 7.3 = 스텝당 0.047(할인 지평 약 4.7). 종료하면 사라집니다. P(약 4.7)의 반납을 한 스텝 늦추는 이득 (1 − γ)·P = 0.047과 정확히 상쇄되어, 들고 버티기의 한 스텝 정책 개선 이득이 0이었습니다.
- 4/7 아래에서는 바닥 접촉 비용이 0이라, 큐브를 내려놓은 뒤 끝내는 것이 soft 최적이었습니다(학습 에피소드 바닥 접촉 100 %).
- critic Q(정책) −5.7은 현재 정책의 soft 리턴(약 −5.6)과 맞습니다. 600스텝 들고 있기의 실제 리턴은 +0.8이지만 엔트로피 비용이 거의 지웁니다.

### 변경 (보상 안에서만, 사용자 설계 검토 반영)

- K: 실패하지 않은 스텝에서 stage 4는 `0.1 × carry`, stage 5–6은 `0.1`(고정)을 매 스텝 줍니다. 막 들어 올린 위치(carry 약 0.5)에서는 엔트로피 비용과 비슷하고, 목표 위(carry 약 1)에서는 그보다 큽니다. stage 4 → 5/6 전환에서 깎이지 않습니다.
- F: 로봇 바닥 접촉(에피소드 종료)은 진행도와 무관하게 −5. hs11의 P 반납은 그대로입니다. hs8의 −100·B와 달리 진행에 비례하지 않습니다.
- target_entropy 변경은 하지 않습니다(α가 0으로 떨어져 탐색이 죽을 위험).

### 장면 검증 (hs11 s20060 155만 정책의 상태에서 분기, γ = 0.99, 괄호는 스텝당 0.047을 뺀 soft, `scratchpad/probe_hs12.py`)

| 분기 | 이어가기 | hs11 | hs12 |
|---|---|---|---|
| stage 3 최고 높이 | 50 mm까지 올리고 들고 있기 | 12.0 (7.3) | 15.6 (10.9) |
| | 현재 정책 | 7.2 (6.3) | 3.2 (2.3) |
| stage 4 진입 | 목표에 내려놓기 (21/26 성공) | 57.1 (54.6) | 60.6 (58.1) |
| | 목표 위에서 떠 있기 | 7.2 (2.5) | 14.5 (9.8) |
| | 목표 20 mm 근처까지 옮기고 들고 있기 | 5.1 (0.4) | 11.7 (7.0) |
| | 현재 정책 | −4.7 (−5.4) | −8.8 (−9.5) |
| ready | 현재 정책 | 34.3 (31.9) | 31.9 (29.5) |
| stage 2 | 현재 정책 | 19.6 (18.2) | 16.1 (14.8) |

들고 버티기와 끝내기의 soft 차이: stage 3에서 1.0 → 8.6, stage 4에서 5.8 → 16.5. 떠 있기(9.8)는 내려놓기(58.1)보다 훨씬 낮고, ready·stage 2 기대 리턴은 양수로 남습니다.

### 테스트

`tests/test_hs12_reward.py` 6개 추가, 전체 188 passed.

### 실행 (이 PC, 2026-12-08 02:13 시작)

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs12.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs12_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs12.yaml --obs-mode privileged --seed 20096 --run-name teacher_hs12_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```

### 다른 PC: hs12 + [256, 256] 네트워크 (사용자 결정, 2026-12-08)

`pure_rl/config_hs12_net256.yaml`은 `config_hs12.yaml`에서 `training.network_architecture`만 [256, 256]이다(보상·환경·교사 버전은 같다). hs11-net256과 같은 방식이며, 이 PC의 [128, 128] 두 run과 네트워크 크기만 다르다. DAgger 학생도 이 설정의 기본값([256, 256])을 쓴다(`distill.py`, `--net-arch`로 바꿀 수 있다).

```bash
git fetch && git checkout reward-hs11-post-lift-potential && git pull
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs12_net256.yaml --obs-mode privileged --seed 20072 --run-name teacher_hs12n256_s20072 --val-offset 50000 --eval-workers 2
```

seed 20084, 20108도 같은 방식으로 run 이름의 seed만 바꿔 돌린다. 여러 run을 한 PC에서 함께 돌리면 `--core-offset`으로 코어를 나눈다(예: 두 번째 run에 `--core-offset 4`).

### 볼 것

- stage 4 재시작 에피소드 리턴의 부호, place 도달, 바닥 접촉 비율.
- 목표 위에서 떠 있기만 하는지(stage 5 timeout 비율).
- s20096은 hs10·hs11에서 α가 일찍 떨어진 seed라 seed 차이를 감안합니다.

## 실험 hs11 — 들기까지는 최고 기록, 들어 올린 뒤는 양방향 차분 (`reward-hs11-post-lift-potential`)

코드는 `pure_rl/reward_hs11.py`(`PostLiftPotential`, hs7의 `BestProgressPotential`을 상속, hs8–hs10의 반환 규칙은 쓰지 않음)이고, 설정은 `pure_rl/config_hs11.yaml`이다(`config_hs7.yaml`과 `reward_version`만 다르다). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs11`이다. 관측 크기는 같고, hs7의 B 칸에 `min(B, 4/7) + P`가 들어간다. 이 PC에서만 돌린다.

### hs10 3M 결과 (이 PC, s20060·s20096)

| | s20060 | s20096 |
|---|---|---|
| 3M DEV lift (clean / latency) | 93 / 90% | 77 / 77% |
| DEV 평균 최고 단계 (3M 동안 최고) | 3.0 (3.03) | 3.0 (3.1) |
| `policy_final` DEV 30회 | 바닥 접촉 30/30, 약 74 step | 바닥 접촉 30/30, 약 58 step |
| 큐브 최고 높이 | 중앙값 9 mm (3–11) | 중앙값 7 mm (0–12) |
| 성공 | 0 | 0 |

- lift는 몇 mm 들어 올린 것까지 센 값이다. 4단계(큐브 최고 높이 40 mm 이상) 진입은 DEV 60회 중 0이다.
- 4단계 재시작 21,253회 중 양의 보상은 0회다. 6단계 재시작은 98–100% 성공했다.

### hs10 원인 (측정, 진단 전용)
- 최종 정책이 가장 높이 든 3단계 지점(약 10 mm)에서 45 mm까지 강제로 들면, 정책 그대로보다 할인 보상 합이 약 +3.3 높았다(s20060 9/9 4단계). 그 지점에서 critic은 정책 행동과 z = +1의 Q가 같았다(예: 1.5 / 1.5). 즉 들 이유를 배우지 못했다.
- 3단계 진행은 lift·straight_lift·no_slip·grip_hold의 평균이라 lift가 켜지는 순간 3/4을 받는다. 10 → 40 mm는 +2.1뿐이었다.
- hs10 X가 운반 점수를 `soft(d, 0.05)`와의 곱으로 바꿔, 4단계 진입 순간의 보상이 hs7 +9.9에서 +1.5로 줄었다(진입 위치에서 목표까지 90–106 mm, 점수 0.04).
- 1.5배 반환은 아직 성공하지 못하는 정책에게 "운반 후 실패"를 "즉시 실패"보다 손해로 만들었다(R = G − 1.5(Δ₀ + G)).
- 최고 기록 방식에서는 최고 단계 뒤 남은 기대 보상이 0이고 끝내는 비용이 없어, 바닥 접촉 종료가 100%였다(hs7–hs10 공통).
- hs10 장면 검증은 4단계에 든 뒤의 동작만 비교해 이 원인들을 놓쳤다.

### 변경 (보상 안에서만, 사용자와 두 차례 설계 검토 반영)
- **A. 보상 형태:** 단계값 L이 4/7 아래면 hs7과 같이 `100·max(0, min(L, 4/7) − B)`. 4/7 위는 P = max(0, L − 4/7)의 양방향 차분 `100·(Pₜ − Pₜ₋₁)`. 실패로 끝나면(로봇 바닥 접촉, 충돌, 작업 영역 이탈) P = 0으로 처리해 P를 모두 돌려준다. 시간 초과와 성공은 P를 유지한다. 떨어뜨리면 단계가 4 아래라 그 step에 P = 0이 된다.
- **M. 관측:** B 칸에 `min(B, 4/7) + P`. 직전 B, 직전 P, 직전에 5단계 이상이었는지(칸 ≥ 5/7)를 관측에서 알 수 있다. 직전 P는 보상 객체 안에 있어 Go-Explore 저장·복원 때 함께 복사된다.
- **B. 3단계:** `0.6·lift + 0.4·(나머지 hs6 3단계 항의 곱)`. 10 → 40 mm가 약 +5, 양쪽 집게 접촉 순간 +5.7.
- **C. 4단계:** `운반 = 높이 구간 × no_slip × (0.3 + 0.7·거리 점수)`.
  - 거리 점수는 `0.5·unit(1 − d/0.25 m) + 0.5·soft(d, 0.04 m)`이다. 0.25 m 밖은 선형 항이 0이다(작업 영역 구석은 282 mm).
  - 높이 구간 상한은 120 mm다. 하한은 `35 mm·unit((d − 15 mm)/30 mm)`라 목표 15 mm 안에서는 0이다.
- **H. 5단계:**
  - 들어갈 때는 목표 10 mm 안에서 그 step 동안 큐브 xy 이동이 2 mm 이하여야 한다.
  - 이미 5단계 이상이었으면(직전 P ≥ 1/7) 목표 15 mm 안, step 이동 4 mm 이하로 유지한다. hs1은 10 mm 밖을 4단계로 자르므로 10–15 mm 구간은 직접 5단계로 올린다.
  - 진행은 `0.7·lower + 0.3·(on_target × no_slip)`이다.
- **O. 6단계:** hs10과 같다(열기 × 집게–바닥 여유).

### 장면 검증 (학습 전, 진단 전용, `scratchpad/probe_hs11.py`, 커밋하지 않음)
할인 보상 합(γ = 0.99) 평균. 3단계 분기점은 hs10 최종 정책이 가장 높이 든 3단계 지점(30곳씩)이고, 4단계 분기점은 hs9 최종 정책이 처음 4단계에 든 지점(29곳, 14곳)이다.

| 분기 | 이어 붙인 동작 | s20060 | s20096 |
|---|---|---|---|
| 3단계 (~10 mm) | 45 mm까지 들고 유지 | 8.9 | 10.2 |
| | 45 mm까지 들고 정책에 넘김 | 7.0 | 6.4 |
| | 바로 아래로 | 0.4 | 0.4 |
| 4단계 진입 | 목표로 운반, 내려놓기 | 59.0 (성공 24/29) | 78.2 (14/14) |
| | 목표 위 50 mm에서 대기 | 8.7 | 5.7 |
| | 목표 20 mm까지 운반 후 유지 | 6.3 | 8.0 |
| | 목표 20 mm까지 운반 후 아래로 | −2.8 | −2.8 |
| | 바로 아래로 / 열고 위로 | −4.2 / −4.2 | −4.2 / −4.1 |

- 붙여 주신 검토의 기준(3단계: 들기 > 바로 실패, 4단계: 운반 후 유지 > 운반 후 실패 > 바로 실패 ≥ 떨어뜨리기, 내려놓기 ≫ 공중 대기)이 모두 성립했다.
- 하강 중 h < 12 mm에서 한 step 3 mm 옆으로 흔들어도 그 step과 다음 두 step의 보상은 −0.7 ~ +4.4였다. ±24 절벽은 없다.

### 테스트
`tests/test_hs11_reward.py` 8개(3단계 들기 몫, 거리 기울기·0.25 m 밖 자르기, 양방향 차분·실패 반환·떨어뜨림, 5단계 유지·승격, 하강 보상, 관측 칸, 단계 범위, env 관측 칸과 재시작 중복 지급 없음). 전체 181 passed.

### 실행 (이 PC)

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs11.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs11_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs11.yaml --obs-mode privileged --seed 20096 --run-name teacher_hs11_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```

### 다른 PC: hs11 + [256, 256] 네트워크 (사용자 결정, 2026-12-07)
`pure_rl/config_hs11_net256.yaml`은 `config_hs11.yaml`에서 `training.network_architecture`만 [256, 256]이다(보상·환경·교사 버전은 같다). 이 PC의 [128, 128] 두 run과 네트워크 크기만 다르다. DAgger 학생도 이 설정의 기본값([256, 256])을 쓴다(`distill.py`, `--net-arch`로 바꿀 수 있다). 파라미터는 약 3.2배이고 gradient update가 무거워져 3M이 더 오래 걸린다.

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs11_net256.yaml --obs-mode privileged --seed 20072 --run-name teacher_hs11n256_s20072 --val-offset 50000 --eval-workers 2
```

seed 20084, 20108도 같은 방식으로 run 이름의 seed만 바꿔 돌린다. 여러 run을 한 PC에서 함께 돌리면 `--core-offset`으로 코어를 나눈다.

### 볼 것 (0.5M, 1M)
- DEV lift와 큐브 최고 높이 40 mm 이상 비율.
- 처음 시작 에피소드와 4·5단계 재시작 에피소드의 평균 길이·시간 초과 비율(평균 250 step 이상이면 공중 대기 신호).
- 4단계 재시작 에피소드의 양의 보상, 5·6단계 도달, 성공.

## 실험 hs10 — 운반 신호 복구, 이탈 시 반환, 한 step 변위로 5단계 (`reward-hs10-carry-signal`)

hs9 분석과 설계 방향은 `docs/hs9_analysis_and_hs10_design.md`에 있다. 이 절은 그 문서를 코드와 측정으로 검토한 결과와 실제로 넣은 변경이다. 코드는 `pure_rl/reward_hs10.py`(`CarrySignalPotential`, hs7의 `BestProgressPotential`을 상속, hs8의 U와 hs9의 W는 쓰지 않음)이고, 설정은 `pure_rl/config_hs10.yaml`이다(`config_hs7.yaml`과 `reward_version`만 다르다). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs10`이다. 관측은 hs7과 같다. 이번 실험은 이 PC에서만 돌린다(사용자 결정, 2026-12-07).

### hs9 3M (이 PC 몫, `policy_final`, DEV 100–129 clean)

| seed | 끝나는 방식 | 큐브 최고 높이 | 운반 중 목표 최소 거리 (중앙값) |
|---|---|---|---|
| 20060 | 바닥 접촉 30/30 (4단계 진입 약 50 step 뒤 큐브를 보드에 눌러 끝냄) | 59–99 mm | 63 mm |
| 20096 | 시간 초과 28/30 (떨어뜨리고 0단계로 대기) | 45–87 mm | 27 mm |

다섯 seed 모두 DEV에서 목표 10 mm 안에 든 적이 없다(최소 12 mm).

### 설계 문서 검토
- 4.1(떨어뜨리면 손해 없음), 4.3(`start_best` 미관측), 4.4(할인 차익)는 맞다.
- 4.5(U 때문에 5단계 0회)는 원인으로는 과장이다. U(순간 속도 ≤ 0.02 m/s)가 잘못된 조건인 것은 맞지만(hs2 D: 순간 xy 속도가 직선으로 들 때도 0.05–0.12 m/s), hs9 정책은 목표 10 mm 안에 든 적이 없어 U가 막은 것이 아니다.
- 4.6(운반 보상 과소)에 빠진 원인이 있다. 운반 점수는 높이 구간 35–65 mm와의 곱이라, 75 mm에서 0.11, 85 mm에서 0.02, 100 mm 이상에서 0이다. 정책들은 60–230 mm로 운반한다. 구간 안에서도 60 → 20 mm가 +2.4뿐이다.
- 문서의 5단계 대안 중 "연속 3–4 step 체류"는 관측에 없는 카운터가 필요해 4.3과 같은 문제가 생기므로, 한 step 변위를 택했다(직전·현재 상태의 함수).

### 변경 (보상 안에서만)
- **X. 운반 단계:** 4단계 진행 항은 `carry = band(h, 35–120 mm, 10 mm) × soft(d, 0.05 m) × no_slip` 하나다. 60 → 10 mm 운반이 높이 45·90·115 mm 모두에서 +6 이상이다(hs9 구간 안 +2.4, 90 mm에서 약 0).
- **Y. 이탈 시 반환:** B > 4/7에서 lift가 꺼지거나(떨어뜨림, 목표 밖 보드 접촉) 로봇이 바닥에 닿으면 `−1.5·100·(B − 4/7)`을 주고 B를 4/7로 되돌린다. 관측에 있는 B와 lifted만 쓰므로 처음 시작과 재시작에서 같다. 떨어뜨려도 에피소드는 계속되고, 다시 집어 옮기면 운반 보상을 다시 받는다(계수 1.5라 떨어뜨리고 다시 집기는 손해).
- **Z. 5단계 조건:** 목표 10 mm 안 + 큐브 xy가 그 step 동안 2 mm 이하로 움직임(평균 0.04 m/s). 최대 속도 통과는 8 mm/step이다.
- **O. 6단계 열기:** `opening`에 집게 site 두 개 중 낮은 쪽의 바닥 여유(5 mm에서 1)를 곱한다.

### 장면 검증 (학습 전, 진단 전용)
hs9 3M 정책이 처음 4단계에 든 상태에서 고정 동작을 이어 붙였다(s20060 29곳, s20096 15곳). 값은 4단계 진입 뒤 할인 보상 합(γ = 0.99) 평균이다. 스크립트는 `scratchpad/probe_hs10.py`(커밋하지 않음).

| 이어 붙인 동작 | s20060 | s20096 | 끝나는 방식 |
|---|---|---|---|
| 목표로 운반 → 내림 → 올리며 열기 | 55.2 | 66.0 | 성공 21/29, 12/15 |
| 목표로 운반 → 내림 → 제자리 열기 | 67.9 | 70.7 | 성공 26/29, 13/15 |
| 목표 70 mm 지나쳐 내리꽂기 | −3.5 | −0.8 | 바닥 접촉 23/29, 11/15 |
| 열고 위로 피하기 | −0.3 | −1.2 | 시간 초과 |
| 제자리 유지 | 0.2 | 0.3 | 시간 초과 |
| 정책 그대로 | −0.3 | −8.7 | 바닥 접촉 / 시간 초과 |

- 내려놓기 경로가 실패 경로보다 55–70 높다. 4단계 뒤 내리꽂기·떨어뜨리기는 유지보다 낫지 않다.
- 설계 문서의 기준 중 "올리며 열기 > 제자리 열기"는 성립하지 않았다. 이 검증에서는 제자리 열기도 26/29 성공했다(내린 뒤 그리퍼 −0.5 유지, 손목 0). 둘 다 성공 경로이므로 상수는 그대로 뒀다.
- 처음 검증에서는 그리퍼 0으로 유지해 큐브가 서서히 빠졌고, 열 때 손목 명령이 남아 큐브를 밀어냈다. 둘 다 검증 스크립트 문제였고 고친 결과가 위 표다.

### 테스트
`tests/test_hs10_reward.py` 7개. 전체 173 passed.

### 실행 (이 PC)

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs10.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs10_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs10.yaml --obs-mode privileged --seed 20096 --run-name teacher_hs10_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```

### 볼 것
- 0.5M, 1.0M DEV lift가 hs7(1.0M 43–90%) 수준인지.
- 4단계 이후: 운반 중 목표 최소 거리, 5단계 도달, 떨어뜨림·바닥 접촉 반환(`take_back`) 빈도, 성공.
- 학습 에피소드는 `training.monitor.csv`의 `reset_stage`별로 나눠 본다.

## 실험 hs9 — 바닥 접촉은 들어 올린 뒤의 진행만 반환 (`reward-hs9-carry-refund`)

hs8의 U(5단계는 큐브 xy 속도 0.02 m/s 이하)는 그대로 두고, V(바닥 접촉 시 −100·B)를 W로 바꿨다. 코드는 `pure_rl/reward_hs9.py`(`CarryRefundPotential`, hs8의 `PlacePotential`을 상속)이고, 설정은 `pure_rl/config_hs9.yaml`이다(`config_hs8.yaml`과 `reward_version`만 다르다). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs9`이다. 관측은 hs7과 같다.

### hs8 1.6M 결과 (이 PC, 중단)

| seed | DEV 최고 단계 (0.05M–1.6M) | DEV lift | 학습 ready 에피소드 |
|---|---|---|---|
| 20060 | 0.00 (1.15M 한 번 0.07) | 0 | 최고 단계 0.00–0.02, 보상 +2–3 (서보 정착분) |
| 20096 | 0.00 | 0 | 같음 |

hs7은 같은 1.0M에 DEV 단계 3.5–3.9, lift 70–90%였다. 사용자 결정(2026-12-07)으로 1.6M에서 멈췄다.

**원인 (V의 설계 오류)**
1. 한 에피소드의 진행 보상 합은 100·(B − B₀)이다(B₀은 첫 step의 단계값). V가 있으면 바닥 접촉으로 끝난 에피소드는 얼마나 나아갔든 −100·B₀를 받는다. 학습 초기에는 나아가는 에피소드 대부분이 바닥 접촉으로 끝나므로(hs7 0–0.5M 84–98%) 진행 신호가 사라졌고, 가만히 있기(+2)가 최선이 됐다.
2. Go-Explore 재시작은 B를 복원하므로, 바닥 접촉 때 재시작 전에 쌓인(이번 에피소드가 벌지 않은) 진행까지 빼앗겼다. s20096 2단계 재시작은 바닥 접촉 78–100%, 평균 보상 −23 ~ −29였다.

### 변경 (W)

바닥 접촉으로 에피소드가 끝나면 `−100·max(0, B − max(B_start, 4/7))`만 반환한다. B_start는 에피소드 첫 step 또는 재시작 시점의 B다(`CarryRefundPotential.start_best`, 재시작 때 `env._restore`가 `restart()`를 부른다).
- 4/7(4단계 진입, 운반 시작)까지의 접근·잡기·들기 진행은 바닥 접촉 때도 남는다. 이 부분은 hs7과 같아서 lift까지의 학습이 hs7처럼 되기를 기대한다.
- 운반·5단계·6단계에서 얻은 진행은 바닥 접촉 때 반환한다. hs7의 "목표를 지나치며 찍고 큐브를 보드에 눌러 끝내기"는 큐브를 들고 버티는 것보다 나을 게 없다.
- 재시작 에피소드는 재시작 뒤에 번 만큼만 잃는다.

### 실행

```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs9.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs9_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs9.yaml --obs-mode privileged --seed 20096 --run-name teacher_hs9_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```

이 PC는 20060, 20096을 돌린다. 다른 PC는 20072, 20084, 20108을 같은 설정으로 돌린다.

### 볼 것
- 0.5M, 1.0M DEV lift가 hs7(1.0M 70–90%)만큼 오르는지. 오르지 않으면 W도 탐색을 막는 것이다.
- 4단계 이후: 5단계 도달, 바닥 접촉 비율, 6단계·성공.
- 학습 에피소드는 `training.monitor.csv`의 `reset_stage`별로 나눠 본다.

### hs9 3M 결과 (128코어 서버, 다른 PC 몫 seed 20072·20084·20108)

세 seed를 128코어 서버에서 동시에 학습했다(2026-12-07 01:33 시작, 각 7시간 12–29분, 평균 111–116 step/s). 이 PC 몫인 20060·20096 결과는 아직 없다. DEV `100–129`, clean / latency 각 30회.

| seed | 1.0M DEV lift (clean/lat) | 3M DEV lift (clean/lat) | 3M 평균 최고 단계 | 3M 바닥 접촉 | 최고 lift (시점) | 성공 |
|---|---|---|---|---|---|---|
| 20072 | 60 / 47% | 93 / 87% | 3.80 | 3% | 97% (2.75M) | 30회 중 1회 이하 (2.0M·2.25M latency) |
| 20084 | 0 / 0% | 70 / 50% | 3.17 | 30% | 70% (3.0M) | 30회 중 1회 (2.55M clean) |
| 20108 | 7 / 10% | 87 / 80% | 3.77 | 13% | 93% (2.2M) | 30회 중 1회 (1.55M·2.75M latency) |

- **들기까지 늦게 배운다.** 1.0M lift가 hs7(70–90%)보다 낮다. 20084와 20108은 1.0M에 lift 10% 미만 판정(`go_no_go.flag`)을 받았다. 1.5–2.5M에는 들기까지 배웠다.
- **3M 수치가 hs7보다 낮다.** 3M lift는 70–93%(hs7은 93–100%), 평균 최고 단계는 3.2–3.8(hs7은 4.0–5.0)이다. 5단계에 평균적으로 든 검증 시점은 없다.

**끝나는 방식** (`policy_final.zip`, DEV `100–129`, 준비 자세에서 결정적으로, clean)

| seed | 시간 초과 | 로봇 바닥 접촉 | 작업 영역 이탈 | 성공 | 최고 단계 |
|---|---|---|---|---|---|
| 20072 | 26 | 4 | 0 | 0 | 4: 20, 3: 8, 2 이하: 2 |
| 20084 | 18 | 11 | 1 | 0 | 4: 16, 3: 6, 2: 2, 0: 6 |
| 20108 | 28 | 2 | 0 | 0 | 4: 28, 3: 2 |

- **시간 초과 72회 모두 "들고 가다 떨어뜨리고 피하기"다.**
  1. 들어서 운반을 시작한다(대부분 최고 4단계). 큐브는 20108이 약 45 mm, 20072가 60–100 mm, 20084가 140–230 mm까지 올라간다.
  2. 2–6초 안에 큐브를 놓친다. 최고 단계 마지막 step의 중앙값은 58 / 78 / 115 step(20108 / 20072 / 20084)이다.
     - 20108, 20072: 낮은 높이에서 그리퍼를 열어 내려놓는 경우가 많다.
     - 20084: 그리퍼를 닫으라는 명령(−1)을 계속 내는데도 높은 곳에서 큐브가 빠져 떨어진다(140–230 mm).
  3. 끝날 때 큐브는 단계 0이고, 완전히 놓인 채 보드 위에 있다.
     - 목표와의 거리 중앙값은 58 / 118 / 73 mm(20072 / 20084 / 20108)다. 목표 사각형 안(12.5 mm 이내)은 0회다.
     - 운반 중 목표에 가장 가까이 간 거리도 중앙값이 20–40 mm다. 5단계 조건인 10 mm 안에는 들어가지 않는다.
  4. 남은 약 500 step 동안 팔을 위로 든 채 기다린다. 마지막 50 step의 z 명령 평균은 +0.3 ~ +0.9다.
- **로봇 바닥 접촉 17회는 대부분 잡기 전이다.** 바닥에 닿을 때 단계는 0–3이다. 20084의 11회는 모두 단계 0에서 닿았고, 그중 6회는 아무것도 하지 못한 에피소드다.

**원인 (W의 빈틈)**
- W는 **로봇이** 바닥에 닿을 때만 운반 이후 진행을 반환한다.
- hs7부터의 최고 기록 지급 규칙에서는 큐브를 떨어뜨려 단계가 내려가도 손해가 없다.
- 그래서 4/7까지 받은 보상을 챙긴 뒤 큐브를 놓고 로봇만 보드에서 떨어뜨려 두면 아무것도 잃지 않는다.
- hs7의 "지나치며 찍고 버리기"가 "들고 가다 떨어뜨리고 피하기"로 바뀌었을 뿐, 목표까지 옮겨 내려놓기는 여전히 배우지 않는다.
- 다음 후보: 로봇 바닥 접촉 대신 **큐브가 목표 밖에서 보드에 다시 닿는 순간**(또는 lift 뒤 그리퍼에서 빠지는 순간)에 운반 이후 진행을 반환한다.

**진단과 결과 파일**
- 서버 `../so101-pure-rl-10hz-hs9/outputs/teacher_hs9_s{20072,20084,20108}/`:
  - 정책: `policy_final.zip`, `policy_best.zip`, `policy_best_lift.zip`
  - 검증 기록: `evaluations/history.csv`
- 끝나는 방식 진단:
  - 명령: `PYTHONPATH=. python -m pure_rl.diagnose_hs7 --config pure_rl/config_hs9.yaml --policy outputs/RUN/policy_final.zip --out outputs/diag_hs9/RUN.json`
  - 결과: `outputs/diag_hs9/`에 저장했다.
  - 떨어뜨린 시점과 마지막 상태를 뽑은 시간 순서 스크립트는 커밋하지 않았다.

## 실험 hs8 — 목표 위에서 천천히 내려야 5단계, 바닥 접촉은 진행 보상 반환 (`reward-hs8-place`)

hs7(최고 기록 증가분만 지급)과 0.5 N·m 그리퍼는 그대로 두고, 5단계와 바닥 접촉만 바꿨다. 코드는 `pure_rl/reward_hs8.py`(`PlacePotential`, hs7의 `BestProgressPotential`을 상속)이고, 설정은 `pure_rl/config_hs8.yaml`이다(`config_hs7.yaml`과 `reward_version`만 다르다). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs8`이다. 관측은 hs7과 같다.

### hs7 3M 종합 (5 seed, 두 PC)

| seed | 3M DEV lift | 3M 평균 최고 단계 | 끝나는 방식 |
|---|---|---|---|
| 20060 (이 PC) | 100% | 4.0 | 4단계 뒤 목표 밖(약 45 mm)에 큐브를 내려놓고 바닥 접촉 |
| 20096 (이 PC) | 100% | 4.0 | 같음 |
| 20072 | 100% | 4.0 | 목표에 39 mm보다 가까이 가지 않음, 바닥 접촉 |
| 20084 | 100% | 5.0 | 목표 위를 2–3 step 지나치며 5단계를 찍고 50–90 mm 지나 내려놓아 바닥 접촉 |
| 20108 | 93% | 4.87 | 같음 |

- 접근, 잡기, 들기는 해결됐다(hs1–hs6 최고 lift 10%). 성공은 0이고(s20084 1.25M에 1/30), DEV 바닥 접촉 종료가 100%다.
- 이 PC 정책은 4단계 뒤 critic Q가 약 0이다. 4단계 다음에 받을 것이 없다고 본다.
- 학습 rollout에서 6단계(놓은 뒤) 저장 상태 재시작은 75–87% 성공했다. 반면 5단계 재시작은 16–23 step 안에 바닥 접촉으로 끝났다(보상 약 0).

**원인**
1. **최고 기록을 찍은 뒤 망쳐도 손해가 없다.** 바닥 접촉은 남은 보상만 없앤다. hs7의 장점(시도해도 손해 없음)이 놓기 단계에서는 "찍고 버리기"가 됐다.
2. **5단계를 지나치기만 해도 받는다.** 목표 10 mm 안을 지나가는 순간 5단계가 새 최고 기록이 된다.
3. **(기각) 잡는 높이.** 처음에는 손끝이 바닥 가까이 잡는다고 의심했다. 측정해 보니 첫 양쪽 접촉 때 가장 낮은 집게 site가 바닥 위 8.7 / 9.7 mm(중앙값, s20060 / s20096)였다. 운반 중에는 큐브 바닥 위 8.8 / 10.3 mm였다. 손끝 0–1 mm는 큐브를 보드에 눌러 내려놓은 마지막 step의 값이었다.
4. **(참고) 목표까지 팔이 닿는 자세.** 이 PC 정책의 4단계 자세에서는 x +1, z +1을 줘도 집게가 step당 3 mm만 나가고 아래로 처진다(목표 x 0.39 m, 작업 영역 x ≤ 0.40 m). 손목 굽힘(wrist_flex)을 처음 몇 step −0.5 ~ −1로 주면 6/6 모두 높이 40 mm 이상을 유지한 채 목표 10 mm 안에 간다. 물리나 행동 인터페이스 문제가 아니라 정책이 찾아야 할 자세다. 운반 거리 항(`carry`)이 이 방향을 보상한다.

### 변경 U–V (보상 안에서만)

- **U. 5단계는 큐브가 느릴 때만.** 목표 10 mm 안이어도 큐브 xy 속도가 `PLACE_XY_SPEED_MS` = 0.02 m/s(step당 1 mm)를 넘으면 4단계(운반)로 센다. 4단계 항(`carry`, `no_slip`)은 hs7과 같아서, 가까워질수록 점수는 오른다. 지나치기는 5단계 진입 보상(약 +14)을 받지 못한다.
- **V. 바닥 접촉은 진행 보상을 돌려준다.** 바닥 접촉으로 끝나는 step에 `−100·B`를 준다(B는 에피소드 최고 레벨). 진행 보상으로 받은 것을 모두 돌려주므로, 진행한 뒤의 바닥 접촉은 멈춰 있는 것보다 나쁘다. B는 이미 교사 관측에 있다(hs7 T). 충돌과 작업 영역 이탈은 week11 −100 그대로다.
  - 접근 중 바닥 접촉에도 B가 작은 만큼만 감점된다(준비 자세 B ≈ 0.05 → −5). v12의 고정 −100처럼 접근 자체를 막지는 않는다.
- 상수는 `PLACE_XY_SPEED_MS` 하나만 새로 추가했다. 나머지 단계, 게이트, 상수는 hs7과 같다.
- **넣지 않은 후보:** W(놓을 때 올리면서 열기)는 V가 그 자리 열기의 바닥 접촉을 이미 감점하므로 넣지 않았다. X(커리큘럼)는 쓰지 않았다.

### 장면 검증 (hs8 환경, hs7 s20096 3M 정책이 처음 4단계에 든 상태 20곳, 진단 전용)

4단계 진입 step부터 아래 행동을 넣고, 그 뒤 보상 합을 쟀다. 고정 동작의 운반은 큐브 바닥 50 mm를 유지하게 z와 손목을 조절했다. 검증 스크립트는 커밋하지 않았다.

| 행동 | hs8 보상 (평균 / 중앙값) | 끝 | 최고 단계 |
|---|---|---|---|
| 정책 그대로 (목표 밖에 내려놓아 바닥 접촉) | **−64.3** / −64.6 | 바닥 접촉 20 | 4 |
| 4단계에서 높이만 유지하고 정지 | 2.9 / 2.7 | 시간 초과 20 | 4 |
| 목표 위를 지나 70 mm 너머로 운반 | −32.7 / 4.8 | 작업 영역 이탈 7, 시간 초과 12, 충돌 1 | 5단계 5/20 (되돌아올 때 느려진 회차) |
| 목표 위에서 멈춤 → 천천히 내림 → 올리며 열기 | **25.5** / 16.2 | 성공 4, 시간 초과 13, 이탈 2, 충돌 1 | 5: 14, 6: 6 |

- hs7에서는 정책 그대로가 0(손해 없음)이었다. hs8에서는 −64로 가장 나쁘다.
- 멈춰서 내리면 20/20이 5단계에 든다. U의 속도 조건(1 mm/step)은 실제 내리기를 막지 않는다.
- 고정 놓기 동작은 다듬지 않아 성공이 4/20뿐이다. 다른 PC의 고정 동작(s20084·s20108 상태)은 56/58 성공했다.

### 테스트

`tests/test_hs8_reward.py` 5개: 5단계 속도 조건(느리면 5, 빠르면 4이고 4단계 항은 hs7과 같음), 느린 5단계와 먼 운반의 항이 hs7과 같음, 바닥 접촉 반환 계산, 단계 범위, 환경(버전 `_hs8`, 0.5 N·m, 바닥 접촉 step 보상 = 증가분 − 100·B < 0, 그 전 step은 0 이상).

### 실행

```bash
cd ~/so101-pure-rl-10hz-hs7   # 브랜치 reward-hs8-place (이 PC의 worktree 이름은 hs7)
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_hs8.yaml --obs-mode privileged --seed 20060 \
  --run-name teacher_hs8_s20060 --val-offset 50000 --eval-workers 2 > outputs/teacher_hs8_s20060.log 2>&1 &
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_hs8.yaml --obs-mode privileged --seed 20096 \
  --run-name teacher_hs8_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4 > outputs/teacher_hs8_s20096.log 2>&1 &
```

- 다른 PC는 seed 20072·20084·20108을 같은 형식으로 돌린다.
- **판단 기준:** DEV 성공, 바닥 접촉률, 5단계에 머문 step 수, 6단계 도달률.
- **위험:** V 때문에 접근과 잡기에서 바닥 근처를 피할 수 있다. 0.5M과 1M의 DEV lift를 hs7(같은 seed)과 비교한다. hs7은 1M에 43–90%였다.

## 실험 hs7 — 에피소드 최고 기록을 넘을 때만 보상 (`reward-hs7-best-progress`)

hs6까지의 단계 정의와 0.5 N·m 그리퍼는 그대로 두고, **보상을 주는 방식**만 바꿨다. 코드는 `pure_rl/reward_hs7.py`(`BestProgressPotential`, hs6의 `GripForcePotential`을 상속)이고, 설정은 `pure_rl/config_hs7.yaml`이다(`config_hs6.yaml`과 `reward_version`만 다르고, 그리퍼 힘 상한도 같다). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs7`이다.

### hs1–hs6 종합: 정책은 "위험 없이 유지할 수 있는 가장 높은 단계"에 머문다

| 버전 | 3M 결과 (seed 수) | 정책이 머문 곳 |
|---|---|---|
| hs1 | 성공 0 | 1단계에서 공중 대기 |
| hs3 (5) | 성공 0, lift 최고 7% | 2단계, 집게를 벌린 채 |
| hs4 (1) | 성공 0 | 2단계, 벌린 채(간격 58 mm). 닿으면 벌림 |
| hs5 (5) | 성공 0 | s20072는 3단계를 두드리기로 얻음(큐브 최고 8.6 mm), 나머지는 2단계 이하 |
| hs6 (5) | 성공 0, DEV lift 최고 10%, 4단계 0 | s20060·s20072·s20084·s20108은 2단계에서 벌린 채(41–54 mm). s20096은 3M 내내 0단계 |

- hs1–hs6은 매 step **현재 상태의 단계 점수**를 줬다(`reward.compute_step_reward`, 레벨 = (단계 + 내부 점수)/7). 그래서 2단계에 머물기만 해도 step마다 0.34–0.36을 받는다. γ = 0.99에서 그 가치는 약 0.35/(1−γ) ≈ 30이고, 측정한 critic Q(24–30)와 맞는다.
- 다음 단계를 시도하다 놓치면 큐브가 밀리거나 2단계 판정에서 벗어나 0–1단계로 떨어지고, step마다 0.15–0.29를 잃는다. 반면 다음 단계에서 얻는 것은 최대 1/7 = 0.14다. 이 비대칭 때문에 critic은 시도를 손해로 배웠다(hs4: 접촉 Q 18.6 < 머물기 27, hs6: 그리퍼 명령에 대해 Q 폭 ≤ 0.05).
- 버전마다 단계 항을 고치면 머무는 자리만 옮겨 갔다(1단계 → 2단계 → 두드리기 → 다시 2단계). hs6에서 물리적 원인을 없앤 뒤에도(닿은 뒤 그리퍼 0과 z 상승이면 45/49가 40 mm 이상 들림) 2단계에 머물렀으므로, 남은 원인은 단계 항이 아니라 보상의 형태라고 판단했다.

**hs6 s20060 3M 정책 추가 관찰 (이 PC, DEV 100–129 clean, 진단 전용)**
- 2단계에 머무는 자세에서 고정 집게 site는 큐브 윗면보다 겨우 0.1–0.9 mm 아래다(seed 101·107). 2단계 판정(`cube_straddled`) 경계에 걸쳐 있다.
- 그리퍼만 −1로 바꾸고 나머지 축을 정책에 맡기면, 정책이 z를 +0.5 ~ +1.0으로 올려 2–4 step 안에 0–1단계로 떨어진다(4/4 seed). 닫기 경험이 "단계가 떨어진다"로 학습되어 있다는 뜻이다.

### 변경 R–T (보상 안에서만)

- **R. 최고 기록 증가분만 지급.** `r_t = 100 · max(0, L_t − B_{t−1})`, `B_t = max(B_{t−1}, L_t)`. 성공 +100, 충돌·작업 영역 이탈 −100은 week11 그대로다.
  - 머물면 0이다. 떨어져도 따로 깎지 않는다(아직 얻지 못한 증가분만 없을 뿐). 그래서 다음 단계 시도는 기다리기보다 나쁠 수 없다.
  - 보상은 모두 0 이상이므로, 바닥 접촉으로 일찍 끝내도 남은 증가분만 잃는다(기존 원칙 유지).
  - 준비 자세에서 시작하면 첫 step의 레벨이 B가 되고, 그 step은 지급하지 않는다. Go-Explore 재시작은 저장된 상태의 B를 함께 복원하므로(`_potential`이 `env._EPISODE_ATTRS`에 있음) 저장 상태 이후의 진전만 지급한다.
- **S. 레벨은 과제 진행만 센다.** `L = (단계 + 진행 항 평균)/7`. hs1의 준수 항(25%: 작업 상자, 모니터·바닥 여유, 큐브 정지, 유지, 부드러운 행동)은 순간적인 최고값이 B를 올려 버릴 수 있어서 점수에서 뺐다(기록용 `terms`에는 남긴다). 그에 해당하는 강한 제약은 그대로다. 충돌과 작업 영역 이탈은 −100으로 종료하고, 바닥 접촉은 종료한다.
- **T. B를 교사 관측에 넣는다.** 보상이 B에 따라 달라지므로, 쓰지 않던 보상 기준값 칸(grip at grasp)에 B를 넣었다. 관측값은 `2B − 1`이다. hs1이 빈 칸에 래치를 넣은 것과 같은 방식이고, 그래서 교사 버전에 `_hs7`을 붙였다. 학생(actor) 관측은 바뀌지 않는다.
- **상수:** `BEST_GAIN_SCALE = 100`. 레벨이 1을 넘지 않으므로 성공 전 진행 보상의 합은 100 미만이고, 성공 보너스와 같은 크기다. 한 단계는 14.3, 2단계 간격 44 mm에서 접촉까지 닫으면 약 4, 접촉(3단계 진입)은 약 14를 더 받는다.

### 장면 검증 (hs7 환경, hs6 s20060 3M 정책이 2단계에 머문 상태 14곳, 진단 전용)

2단계에 도달하고 5 step 뒤부터 120 step 동안 행동을 바꿨다. 닫는 동안에는 팔(x, y, z, 손목)을 0으로 고정했다(정책이 닫을 때 z를 올리는 영향을 뺐다). 검증 스크립트는 커밋하지 않았다.

| 행동 | 120 step hs7 보상 평균 | 40 mm 이상 | 최고 단계 |
|---|---|---|---|
| 정책 그대로 머물기 | 0.2 | 0/14 | 2 |
| 닫아서 닿은 뒤 그대로 유지 (그리퍼 −0.5 ± 0.3) | 20.0 | 0/14 | 3 |
| 닫아서 닿은 뒤 조이며 z +1 | **25.3** (한 회차 −100 제외 시 32.3) | **14/14** | 4 |
| 닿은 뒤 두드리기 (3 step 벌림 / 3 step 조임 반복) | 19.0 | 0/14 | 3 |
| 닿은 뒤 벌리기 | 16.4 | 0/14 | 3 |

- 팔을 고정하고 −1로 닫으면 14/14가 3–11 step 안에 양쪽 접촉한다.
- 순서가 의도대로다: 조여서 들기 > 유지 ≈ 두드리기 > 벌리기 > 머물기(0). 두드리기는 첫 접촉 한 번만 지급되고 반복해도 더 받지 못한다.
- −100 한 회차는 z +1을 120 step 계속해 작업 영역 상한을 넘은 경우다(검증용 고정 행동의 결과).
- 같은 장면의 hs6 보상(80 step)은 머물기 29.0, 조이기 39.7, 두드리기 19.6이었다. hs6도 장면에서는 조이기가 더 높았지만, 시도하다 떨어지는 경우의 손실이 커서 학습은 머물기로 갔다. hs7에서는 그 손실이 0이다.

### 테스트

`tests/test_hs7_reward.py` 6개: 증가분 지급 규칙(첫 step 0, 머물기 0, 떨어져도 0, 최고 기록 아래 재상승 0), 레벨이 준수 항과 무관함, 단계 항이 hs6과 같음, 닫기와 접촉이 레벨을 올림, 단계 범위, 환경(버전 `_hs7`, 0.5 N·m, 준비 자세 정지 시 지급이 hs6 stream의 20% 미만, 매 step 보상 = 100·증가분, 관측 칸 = 2B − 1, 재시작 시 B 복원). 전체 156개 통과.

### 실행

```bash
cd ~/so101-pure-rl-10hz-hs7   # 브랜치 reward-hs7-best-progress
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_hs7.yaml --obs-mode privileged --seed 20060 \
  --run-name teacher_hs7_s20060 --val-offset 50000 --eval-workers 2 > outputs/teacher_hs7_s20060.log 2>&1 &
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_hs7.yaml --obs-mode privileged --seed 20096 \
  --run-name teacher_hs7_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4 > outputs/teacher_hs7_s20096.log 2>&1 &
```

- 다른 PC는 seed 20072·20084·20108을 같은 형식으로 돌린다.
- **판단 기준:** 학습 env의 step당 보상은 hs6과 비교할 수 없다(대부분 0). 준비 자세 시작 회차에서 3단계(양쪽 접촉)·4단계(40 mm) 도달률, 큐브 최고 높이, DEV lift와 성공으로 본다.
- **위험:** 보상이 드물어진다(에피소드당 진행 보상 < 100). 접근(0–1단계)이 hs6보다 느려질 수 있으므로 0.5M에 준비 자세 시작 회차의 2단계 도달률을 hs6(같은 seed)과 비교한다. 부드러운 행동 준수 항이 빠졌으므로 `rms_da`도 함께 본다.

### hs7 3M 결과 (i7-12700 PC, s20072·s20084·s20108, 2026-12-06)

세 seed를 한 PC에서 동시에 학습했다(11:56–19:54, 약 8시간). DEV `100–129`, clean / latency 각 30회.

| seed | 성공 (전체 검증 중 최고) | lift 0.5M / 1M / 1.5M / 2M / 3M (clean) | 3M 평균 최고 단계 | 3M 로봇 바닥 접촉 종료 | 학습 rollout 성공률 (마지막) |
|---|---|---|---|---|---|
| 20072 | 0 | 13 / 80 / 80 / 93 / 100% | 4.00 | 100% | 9% |
| 20084 | 1/30 (1.25M, clean) | 7 / 83 / 97 / 100 / 100% | 5.00 | 100% | 8% |
| 20108 | 0 | 0 / 43 / 80 / 93 / 93% | 4.87 | 100% | 3% |

- hs1–hs6에서 한 번도 없던 결과다. 1M부터 DEV lift 43–83%, 2M 이후 93–100%이고, 3M에서 양쪽 집게로 잡기(`enclosed_grasp_rate`) 100%다. 2단계에 머물던 문제는 세 seed 모두 사라졌다.
- s20084·s20108은 거의 모든 DEV 회차가 5단계(목표 위에서 내리기)에 들어간다. s20072는 4단계(40 mm 운반)까지 간다.
- 그러나 DEV 성공은 0이다(s20084 1.25M에서 clean 1/30 한 번). 거의 모든 회차가 로봇이 바닥에 닿아 끝난다. 계획의 0.5M 위험(접근이 느려짐)은 나타나지 않았다. `rms_da` 0.28–0.31로 hs6과 비슷하다.
- 학습 rollout의 성공 3–9%는 Go-Explore 저장 상태에서 시작한 회차로 보인다(준비 자세 DEV는 0).
- `policy_best.zip`은 검증 점수에서 충돌률을 먼저 보므로 50k–350k의 초기 정책이 골라졌다. 쓸 정책은 `policy_final.zip`이다.

### hs7 3M 진단: 목표 위를 지나치며 5단계를 찍고, 목표 밖에 내리꽂아 바닥 접촉 (2026-12-06)

DEV `100–129` clean, `policy_final.zip`, `--config pure_rl/config_hs7.yaml`. 도구는 `pure_rl/diagnose_hs7.py`(새로 추가). 결과 JSON은 그 PC의 `outputs/diag_hs7/`.

**자연 rollout (결정적)**

| | s20072 | s20084 | s20108 |
|---|---|---|---|
| 종료 | 바닥 접촉 30/30 | 바닥 접촉 30/30 | 바닥 접촉 30/30 |
| 최고 단계 | 4: 29, 3: 1 | 5: 29, 3: 1 | 5: 29, 3: 1 |
| 4단계 진입 step 중앙값 | 48 | 49 | 51 |
| 5단계 진입 step 중앙값 / 5단계에 머문 step | — | 52 / 3 | 54 / 2 |
| 운반 중 큐브–목표 최소 거리 중앙값 | 39 mm | 1.6 mm | 4.5 mm |
| 바닥 접촉 step 중앙값 (5단계 진입 뒤) | 72.5 | 67 (16 step 뒤) | 66.5 (12 step 뒤) |
| 바닥 접촉 때 단계 | 3: 28, 0: 2 | 3: 26, 0: 4 | 3: 29, 2: 1 |
| 바닥 접촉 때 큐브–목표 거리 중앙값 | 48 mm | 74 mm | 70 mm |
| 바닥 접촉 때 큐브 바닥 / 움직이는 집게 끝 높이 | −2.3 / 0.3 mm | −0.3 / 0.9 mm | −1.4 / 0.4 mm |
| 바닥 접촉 때 양쪽 집게 접촉 | 97% | 90% | 97% |
| 닿은 부위 (step 끝에 남은 접촉) | 움직이는 집게 19, 고정 집게 1, 나머지 substep만 10 | 움직이는 집게 6, 고정 집게 1, substep만 23 | 움직이는 집게 13, substep만 17 |
| 마지막 5 step z / 그리퍼 명령 | −0.58 / −0.84 | −0.53 / −0.22 | −0.22 / −0.61 |
| 회차 보상 중앙값 | 62 | 75 | 71 |
| 회차 길이 중앙값 | 74 step (3.7 s) | 68 (3.4 s) | 68 (3.4 s) |

- 정책은 2.5초 안에 잡아 들고 최대 속도로 목표 쪽으로 간다. s20084·s20108은 목표 위 10 mm 안을 2–3 step 지나가며 5단계(+1/7)와 `lower` 일부를 받는다. 멈추지 않고 그대로 지나쳐 목표에서 50–90 mm 벗어난 곳으로 큐브를 쥔 채 내려간다. 큐브가 보드에 닿고 움직이는 집게 끝이 보드에 닿아 끝난다.
- hs7에서는 최고 기록을 찍은 뒤 망쳐도 잃는 것이 없다. 남은 보상은 6단계 진입(+14)과 성공(+100)뿐인데, 이를 받으려면 목표 위에서 멈추고, 내리고, 놓아야 한다. 정책은 이를 준비 자세 회차에서 발견하지 못했다. 바닥 접촉은 그 회차의 남은 보상(경험상 0)만 없애므로 막는 힘이 없다.
- s20072는 운반 중 목표에 39 mm보다 가까이 가지 않는다(5단계 0).

**고정 놓기 동작 (진단 전용, 학습에 쓰지 않음)**

정책이 처음 4단계 또는 5단계에 들어간 step부터 정책 대신 다음을 넣었다: xy는 큐브를 목표 쪽으로(`(목표 − 큐브)/8 mm`, ±1), 목표 10 mm 안에 들면 z −0.5로 큐브 바닥이 1 mm 이하가 될 때까지 내리기(그리퍼 0), 그리퍼 +1과 z `open_z`로 6 step, 그 뒤 그리퍼 +1·z +1.

| 시작 | `open_z` | s20072 | s20084 | s20108 |
|---|---|---|---|---|
| 5단계 | 0 (그 자리에서 열기) | — | 17/29 성공, 바닥 9, 시간 초과 3 | 11/29 성공, 바닥 18 |
| 5단계 | +0.6 (올리면서 열기) | — | **28/29**, 바닥 1 | **28/29**, 시간 초과 1 |
| 4단계 | +0.6 | 0/29 (시간 초과, 목표 57 mm 앞에서 큐브가 보드에 닿음) | **28/29**, 바닥 1 | **29/29** |

- s20084·s20108의 정책이 만든 운반 상태에서 "목표 위에서 멈추고, 내리고, 올리면서 열기"만 하면 거의 모두(56/58, 4단계 시작 57/58) PDF 성공이다. 접근, 잡기, 들기, 운반은 이미 해결됐고, 남은 것은 놓기 행동이다.
- 큐브를 보드에 내려놓고 그 자리에서 열면 움직이는 집게(`moving_jaw_collision_01`)가 아래로 돌면서 보드에 닿는다(집게 끝 높이 8 → 0.5 mm, 간격 25 → 38 mm). 그래서 열기만 하면 성공 38–59%다. 열면서 z를 올리면 이 접촉이 사라진다.
- s20072의 잡은 자세에서는 +x로 뻗는 동안 xy 명령 +1에도 팔이 step당 약 2.5 mm만 나가고 높이가 떨어진다(z 명령 0에서 큐브 바닥 40 → 0 mm, 약 7 step). 고정 동작으로는 목표 57 mm 앞에서 보드에 닿는다. 정책도 39 mm보다 가까이 가지 않았다. 이 seed는 잡은 자세(손목, 잡은 높이) 자체가 운반에 불리한 것으로 보이며, 원인은 확인하지 않았다.

**원인**
1. 최고 기록 보상(R)은 "시도해도 손해 없음"을 만들어 2단계 머묾을 풀었지만, 같은 이유로 최고 기록을 찍은 뒤의 실패도 손해가 없다. 5단계는 목표 10 mm 안을 지나가기만 해도 한 번 받으므로, 지나치며 받는 것이 최적에 가깝다.
2. 놓기 성공(6단계 +14, 성공 +100)에는 목표 위 정지, 내리기, 열기가 순서대로 필요하다. 그런데 그 자리에서 열면 절반은 집게가 보드에 닿아 바닥 접촉으로 끝난다. 탐색에서 성공 신호가 더 드물어진다.
3. Go-Explore 재시작에서는 학습 성공이 3–9% 나오지만, 준비 자세 회차의 빠른 운반 행동이 바뀌지 않았다.

**다음 후보 (제안)**
- U. 5단계는 목표 위에 머문 시간으로 받게 한다. 예: `lower`에 `on_target`을 곱하거나, 목표 10 mm 안에서 연속 k step(또는 큐브 xy 속도가 작을 때)부터 5단계로 센다. 지나치며 받는 +1/7을 없앤다.
- V. 바닥 접촉 감점을 다시 넣는다. 잡기가 안정된 지금은 hs1·v13에서 뺀 이유(접근 중 접촉 때문에 멀리 머묾)가 약하다. hs7 형식에서는 바닥 접촉 때 그 회차에 받은 진행 보상을 돌려주게(`−100·B`) 하면, 머묾 0보다 나쁜 것은 바닥 접촉뿐이 된다.
- W. 6단계 `opening` 진행 항을 움직이는 집게 끝의 보드 여유(예: 3 mm 이상)일 때만 오르게 하거나, `retreat`와 묶어 "올리면서 열기"가 더 높게 한다. 고정 동작에서 올리면서 열기 28/29, 그 자리 열기 11–17/29.
- X. 커리큘럼(교수님 답변에서 허용): Go-Explore 재시작 비중을 5–6단계 저장 상태 쪽으로 높여 놓기를 먼저 익히게 한다.
- 이 PC 3M 정책 중 s20084·s20108 `policy_final.zip`이 다음 실험의 초기화나 비교 기준으로 쓸 만하다(lift 93–100%, 5단계 97%).

## 실험 hs6 — 그리퍼 힘 0.5 N·m와 조여서 유지 (`reward-hs6-grip-force`)

hs1–hs5 전체 결과를 종합한 결론은 "잡은 채 유지"가 시뮬레이션 그리퍼에서 거의 불가능했다는 것이다. hs6는 그리퍼 힘 상한을 낮추고(환경 설정, 사용자 결정 2026-12-06), 보상의 유지 항을 그에 맞춘다. 코드는 `pure_rl/reward_hs6.py`(`GripForcePotential`, hs5의 `ContactGraspPotential`을 상속), 설정은 `pure_rl/config_hs6.yaml`(`config_hs5.yaml`에 `task.gripper_force_limit_nm: 0.5`, `reward_version: hs6`). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs6`.

### hs1–hs5 종합 (2026-12-06)

| 버전 | 바꾼 것 | 3M 결과 | 막힌 곳 |
|---|---|---|---|
| hs1 | 손으로 정한 단계 보상 | 성공 0, 평균 최고 단계 약 1.5 | 1단계: TCP 하한에서 쐐기 판정 불가 |
| hs2 | 접촉·깊이·no_slip·정지 그리퍼 | (60k에서 중단) | – |
| hs3 | 사이에 두면 2단계 | 5 seed 성공 0, lift 최고 7% | 2단계에서 벌린 채 머묾 |
| hs4 | 닫을수록 오르는 2단계 | s20060 성공 0, 평균 최고 단계 1.7 | 2단계에서 벌린 채 머묾, 닿으면 벌림 |
| hs5 | 양쪽 접촉 = 3단계 | 5 seed 성공 0. s20072 lift 23–30%(두드리기, 최고 8.6 mm), s20096 lift 최고 6.7% | 1–2 step 두드리기, 놓침 |

이 PC의 hs5 3M: s20060 lift 최고 3.3%, 준비 자세 학습 회차 접촉 4%. s20096 lift 최고 6.7%(2.55M·2.7M), 준비 자세 학습 회차 접촉 89%·lift 10%, 접촉 상태 재시작에서도 lift 16%.

**공통 원인 (측정, 진단 전용 스크립트)**
1. 그리퍼 명령은 측정 위치에서 a × 0.22 rad를 더한 목표로 kp 998 위치 서보에 들어간다. |a| > 0.015면 힘이 상한 3.35 N·m에 걸려, 그리퍼는 사실상 "최대 조임 / 힘 없음 / 벌림"이다.
2. 최대 조임은 집게 충돌 메시를 25 mm 큐브 안으로 3–9 mm 밀어 넣고, 큐브를 옆으로 17–24 mm 밀어낸다(5 step, 집게 사이 측정 간격 27 → 6 mm). 집게 높이 15–21 mm, 큐브 접촉 solref 0.005, TCP 하한을 낮춰도(이동 집게 끝이 바닥에 닿아 종료) 조여서 40 mm까지 든 경우는 0/8.
3. 그래서 유지는 그리퍼 명령이 정확히 0일 때만 된다. 접촉 뒤 z +0.5로 들며 a ~ N(0, σ): 30 step 유지 88% (σ 0), 29% (0.05), 4% (0.1), 0% (0.2). 정책의 접촉 시 그리퍼 탐색 표준편차는 약 0.12라, 학습 경험은 "닿기 → 놓침"이 된다.
4. 그 결과 critic은 접촉 상태 Q를 머묾보다 낮게 배웠고(hs5 s20096 1.8M: 예 27 → 18.6), 접촉에서 벌리기를 가장 높게 본다. hs3·hs4는 벌린 채 머물고, hs5는 접촉 점프만 받는 두드리기를 배웠다.

**그리퍼 힘 상한 (진단 전용, 강제 접촉 뒤 들기, 14개 시작 상태)**

| 힘 상한 | a = −1 조임: 40 mm 이상 | a = −0.5 + N(0, 0.3): 40 mm 이상 | a = −0.2 + N(0, 0.4) |
|---|---|---|---|
| 3.35 N·m (MJCF) | 0/8 | 0/8 | – |
| 0.8 | 8/14 | 8/14 | 3/14 |
| **0.5** | **12/14** | **12/14** | 5/14 |
| 0.3 | 11/12 | 11/12 | 4/12 |

0.5 N·m로 정했다. 실제 로봇 그리퍼의 토크 설정은 따로 확인이 필요하다(실기 이식 시 같은 상한을 쓰는지).

### hs6 변경
- 환경: `task.gripper_force_limit_nm: 0.5` → 그리퍼 actuator forcerange ±0.5 N·m(`env.py`, 설정에 있을 때만). 다른 설정의 env는 MJCF 3.35 그대로.
- 보상 M: 3–5단계의 유지 항을 "정지"에서 "벌리지 않기"로 바꾼다. `grip_hold` = 1 − tanh(max(a_grip, 0) / 0.05). 3단계 진행 항(hs5 `grip_still` 대체)과 준수 항 `c_hold`(3–5단계)에 쓴다.
- 보상 N: 들기 전 3단계 진행 항은 `lift`, `no_slip`, `grip_hold`. hs5에서 들기 전에도 1이던 `straight_lift`를 빼 높이 비중을 1/4 → 1/3로 키운다. 든 뒤 3단계는 hs5 항 + `grip_hold`.
- 2단계 이하·관문·상수는 hs5와 같다.

**장면 검증 (hs6 env, hs5 s20096 3M 정책의 2단계 상태 10개, 80 step)**

| 행동 | 40 mm 이상 | 평균 스텝 보상 | 80 step 합 |
|---|---|---|---|
| 정책 그대로(머묾) | 0/10 | 0.363 | 29.0 |
| 그리퍼 −0.5 + N(0, 0.3), z는 정책 | **10/10** (전부 4단계) | 0.496 | **39.7** |
| 두드리기(닿으면 +0.2로 벌림) | 0/10 | 0.245 | 19.6 |

- 0.5 N·m에서 빈 그리퍼 닫힘이 느려진다(−0.3 명령에 약 1.5 mm/step, 이전 약 6 mm/step). 접촉까지 2–12 step.

### 테스트
`tests/test_hs6_reward.py` 5개: 조임·정지는 유지 1, 벌림은 거의 0; 들기 전 3단계 항; 2단계는 hs5와 같음; 단계 구간·비음수; hs6 env만 힘 상한 0.5(hs5 env는 3.35)와 교사 버전. 전체 150개 통과.

### 실행
```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs6.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs6_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs6.yaml --obs-mode privileged --seed 20096 --run-name teacher_hs6_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```
- 다른 PC는 seed 20072·20084·20108(`teacher_hs6_s<seed>`).
- 판단은 `lift_rate`만이 아니라 4단계(40 mm) 도달률과 큐브 최고 높이, 그리고 준비 자세 시작 회차와 저장 상태 재시작 회차를 나눠서 본다.
- 학생(actor) 관측 버전은 바꾸지 않았다. 증류·평가는 반드시 `--config pure_rl/config_hs6.yaml`(같은 힘 상한)로 한다.

### hs6 3M 결과 (i7-12700 PC, s20072·s20084·s20108, 2026-12-06)

세 seed를 한 PC에서 동시에 학습했다(각 약 100 step/s, 8.1–8.3시간). DEV `100–129`, clean / latency 각 30회.

| seed | 성공 | lift 최고 (step) | 3M lift | 3M 양쪽 접촉 | 3M 평균 최고 단계 | hs5 같은 seed 3M |
|---|---|---|---|---|---|---|
| 20072 | 0 | 7% / 10% (1.2M) | 0 / 0 | 0 / 0 | 1.70 / 1.70 | 접촉 97%, 단계 2.87(두드리기) |
| 20084 | 0 | 10% / 10% (2.85M) | 0 / 0 | 0 / 0 | 1.93 / 1.93 | 0단계 0.03 |
| 20108 | 0 | 0 | 0 / 0 | 0 / 3% | 1.30 / 1.23 | 1.73 |

- 1M 검토(lift 10%)는 세 seed 모두 미달. DEV에서 4단계(40 mm) 도달은 없다(아래 진단에서 큐브 최고 높이 0.7 mm 이하).
- 학습 rollout의 마지막 1/4:

| seed | 준비 자세 시작: 2단계 / 3단계 / lift | 3단계 이상 저장 상태 시작: 4단계(40 mm) / 놓기 |
|---|---|---|
| 20072 | 314 / 68 / 14 (391회) | 45 / 0 (416회) |
| 20084 | 270 / 80 / 20 (364회) | 0 / 0 (388회) |
| 20108 | 299 / 11 / 6 (531회) | 0 / 0 (77회) |

- hs5와 비교하면 두드리기는 사라졌고 s20084는 0단계를 넘었다. 대신 s20072의 DEV 양쪽 접촉이 97%에서 0%로 줄었다. 준비 자세에서는 hs3·hs4처럼 2단계에서 벌린 채 머문다. 이미 잡은 상태(저장 상태 재시작)에서는 s20072가 40 mm까지 든다.

### hs6 3M 진단: 2단계에서 벌린 채 머무름, 닫기에 3–8 step (2026-12-06)

DEV `100–129` clean, `policy_final.zip`, 모두 `--config pure_rl/config_hs6.yaml`(0.5 N·m). 도구는 `pure_rl/diagnose_hs3.py`(2단계, critic), `pure_rl/diagnose_hs5.py`(들기 전 3단계), `pure_rl/probe_close_lift.py`. 결과 JSON은 그 PC의 `outputs/diag_hs6/`.

**자연 rollout (결정적)**

| | s20072 | s20084 | s20108 |
|---|---|---|---|
| 단계별 step 0 / 1 / 2 / 3 (30회 합) | 5339 / 172 / 12488 / 1 | 2472 / 126 / 15402 / 0 | 9615 / 188 / 6915 / 0 |
| 2단계 도달 / 진입 step 중앙값 | 25/30, 38 | 28/30, 36 | 16/30, 39 |
| 2단계 집게 간격 (최소) | 44 mm (41) | 45 mm (41) | 54 mm (48) |
| 2단계 그리퍼 명령 평균 / \|평균\| | 0.00 / 0.29 | 0.02 / 0.29 | −0.01 / 0.25 |
| 2단계 z 명령 | −0.69 | −0.58 | −0.33 |
| 2단계 양쪽 접촉 / 한쪽만 | 0% / 7% | 0% / 3% | 0% / 3% |
| 2단계 항 `closing` / `jaw_contact` / `hold` | 0.57 / 0.48 / 0 | 0.55 / 0.53 / 0 | 0.35 / 0.33 / 0 |
| 2단계 스텝 보상 | 0.354 | 0.355 | 0.341 |
| 들기 전 3단계 구간 | 1 (1 step, 벌림) | 0 | 0 |
| PDF lift / 큐브 최고 높이 | 0 / 0 mm | 0 / 0.7 mm | 0 / 0 mm |

- 그리퍼 명령은 평균 0 근처에서 ±0.25–0.29로 흔들리고, 간격은 41–54 mm에서 줄지 않는다. 거부(IK·충돌)는 0%다.
- critic Q(s, a), 2단계 상태, 그리퍼 명령만 −1…+1: s20072 30.25–30.29, s20084 29.41–29.44, s20108 24.31–24.34. hs3·hs5보다도 평탄하다(폭 ≤ 0.05). z 명령도 폭 ≤ 0.2.

**강제 닫기 (진단 전용)**

| | s20072 | s20084 | s20108 |
|---|---|---|---|
| 그리퍼 −1 6 step 고정 (`diagnose_hs3` C): 양쪽 접촉 / 끝 간격 | 10/25 / 31.6 mm | 8/28 / 31.8 mm | 4/16 / 37.5 mm |
| 닿을 때까지 −1 (최대 8 step): 접촉 / 걸린 step | 18/24, 3–8 (8에서 끝난 9회) | 24/28, 3–8 | 7/16, 6–8 |
| 접촉 간격 | 28.4 mm | 29.0 mm | 29.6 mm |
| → 그리퍼 0 + z +1: 접촉 유지 / 40 mm 이상 | 100% / **18/18**, 최고 121 mm | 87% / **21/24**, 최고 125 mm | 87% / 6/7, 최고 120 mm |
| → 정책에 맡김: 접촉 유지 / 최고 높이 | 12% / 16 mm (최고 29) | 10% / 9 mm (최고 22) | 17% / 15 mm (최고 36) |
| → 정책에 맡김: 그리퍼 / z 명령 | +0.13 / −0.32 | +0.17 / −0.45 | +0.07 / −0.23 |

- 0.5 N·m에서 닿은 뒤 그리퍼 0으로 올리면 거의 모두 40 mm 이상 든다(hs5 3.35 N·m: 85%). 유지 문제는 환경 쪽에서 풀렸다.
- 닫기는 느려졌다. 2단계 자세에서 최대 조임(−1)으로도 접촉까지 3–8 step이 걸리고, 6 step 고정으로는 접촉이 25–40%뿐이다(hs5: 닿을 때까지 1–3 step). 탐색으로 "연속 3–8 step 닫기"가 나오기 어렵다.
- 정책은 닿은 뒤 여전히 벌리고(+0.07 ~ +0.17) 아래로 누른다. 준비 자세에서 접촉까지 간 경험이 적어 접촉 뒤 행동을 배우지 못했다.

**원인**
1. 2단계 머묾이 스텝당 0.34–0.36으로, hs3–hs5와 같은 정체점이다. 닫는 동안(3–8 step) 점수가 거의 오르지 않는다(`closing`은 각도 비율이라 41 → 30 mm로 닫아도 몇 %).
2. 0.5 N·m에서 빈 그리퍼 닫힘이 느려 접촉까지 연속으로 닫아야 하는 step이 늘었다. 잡음 섞인 탐색(그리퍼 \|명령\| 약 0.29의 무작위 흔들림)으로는 접촉에 닿지 않는다.
3. critic이 그리퍼 명령에 완전히 평탄하다(폭 ≤ 0.05). 한 step의 명령 차이가 결과를 바꾸지 못한다.

**다음 후보 (제안)**
- O. 2단계 진행 항을 집게 간격(또는 `e_pair`)이 큐브 폭(25 mm)에 가까워질수록 오르는 형태로 바꿔, 3–8 step 닫는 동안 매 step 점수가 오르게 한다. 지금 `closing`은 MJCF 그리퍼 범위 비율이라 41 → 30 mm 구간의 기울기가 작다.
- P. 커리큘럼(교수님 답변에서 허용): 2단계에서 그리퍼를 일부 닫은 상태의 저장 상태 비중을 높이거나, Go-Explore 재시작 단계 선택을 균등 대신 덜 성공한 단계 쪽으로 기울인다.
- Q. 실물 이식: 0.5 N·m를 실물 STS3215 그리퍼 토크 제한으로 맞출 수 있는지 확인한다(현재 미확인).

## 실험 hs5 — 양쪽 집게가 닿으면 3단계 (`reward-hs5-contact-grasp`)

hs4에 두 3M 진단(아래 hs4 3M 진단, hs3 절의 "hs3 3M 진단")을 합쳐 2단계 다음을 고쳤다. 코드는 `pure_rl/reward_hs5.py`(`ContactGraspPotential`, hs4의 `ContactSlopePotential`을 상속), 설정은 `pure_rl/config_hs5.yaml`(`config_hs4.yaml`과 `reward_version`만 다름). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs5`.

### hs4 3M 결과 (이 PC, s20060, 2026-12-05)

성공 0/30. 평균 최고 단계(clean)는 1M 이후 1.4–1.9, 3M 1.7(hs3 s20096 3M 0.77, hs1 3M 약 1.5). lift는 1.2M 10%, 2.1M 3.3%, 3M 0. hs3 s20096도 3M 성공 0, lift 3.3%.

### hs4 3M 진단: 2단계에서 벌린 채 머무름 (2026-12-05)

DEV `100–129` clean, `policy_final.zip`. 진단 스크립트는 세션 임시 파일이었고 방법은 hs3 절의 `pure_rl/diagnose_hs3.py`·`pure_rl/probe_close_lift.py`와 같다(`--config pure_rl/config_hs4.yaml`).

| | 결정적 | 확률적 |
|---|---|---|
| 평균 최고 단계 | 1.6 | 1.73 |
| 단계별 시간 0 / 1 / 2 | 28 / 7 / 65% | 26 / 10 / 63% |
| 2단계 중 사이에 둠(straddle) | 99.9% | 99.6% |
| 2단계 양쪽 집게 접촉 | 0% | 0% |
| 2단계 집게 간격 10/50/90% | 53 / 58 / 67 mm | 51 / 58 / 67 mm |
| 2단계 그리퍼 명령 중앙값 | 0.00 | −0.01 |
| 2단계 스텝 보상 | 0.336 | 0.333 |

- critic Q, 2단계 상태 18개, 그리퍼 명령만 −1…+1로 바꿈: 차이 대부분 ≤ 0.5. hs3 3M(다른 PC)과 같은 평탄함이다.
- 강제 닫기(정책 행동 + 그리퍼 −0.3): 18개 중 15개가 3–4 step 뒤 양쪽 접촉(간격 24–28 mm).
- 접촉 뒤 그리퍼 명령별, 8개 seed, 60 step:

| 접촉 뒤 그리퍼 | 결과 | 60 step 보상 합 |
|---|---|---|
| 0, z는 정책 | 7/8이 4단계, 큐브 바닥 63–176 mm, 놓침 없음 | 약 36 |
| −0.05 | 약 20 step 뒤 모두 놓침(간격 6 mm) | 약 14 |
| −0.1 / −0.2 | 10–15 step 뒤 모두 놓침 | 8–10 |
| 정책 그대로 머묾(비교) | 2단계 유지 | 약 20 |
| 접촉 뒤 정책에 맡김 | 첫 명령 약 +1(벌림), 60 step 안에 결정적 3/8, 확률적 11/24 놓침 | – |

**원인 (두 진단 공통)**
1. 머무는 2단계가 0.34/step이고 닿아도 0.42라, 놓쳤을 때(0단계 약 0.08)의 위험을 이길 만큼 닿는 이득이 크지 않다.
2. 접촉 뒤 유지는 그리퍼 0에서만 된다. 탐색 잡음이 조금만 조여도 큐브가 빠지므로 학습 경험에서는 "닿기 → 놓침"이 쌓인다. 그 결과 정책은 닿으면 벌리고, critic은 그리퍼 명령에 평탄하다.

### hs5 변경 (보상식만)
- I. 2단계(사이에 둠 또는 쐐기)에서 양쪽 집게가 큐브에 닿으면 들기 전이라도 3단계다. 닫아서 닿는 것이 한 단계 점프(+1/7)가 된다(hs3 진단의 후보 B). 3단계는 그 자리부터 큐브 높이(`lift`)를 점수로 준다. 들기 전에 접촉을 잃으면 2단계로 돌아간다.
- J. 3단계 진행 항 `grip_still` = 1 − tanh(|a_grip| / 0.05)(hs2 `c_hold`와 같은 척도). 측정된 유지 방법이 접촉 뒤 그리퍼 0이다. hs2의 준수 항 `c_hold`는 그대로 둔다(hs3 진단의 후보 C).
- 2단계 항은 hs4 그대로(`depth`는 hs4에서 이미 뺌, hs3 진단의 후보 A에 해당). 그 밖의 단계·관문·상수는 hs4와 같다.
- Go-Explore 보관: 3단계 저장 상태는 기존처럼 양쪽 접촉과 사이에 둠(쐐기 또는 straddle)을 다시 확인한다(`env.py`).

같은 장면(hs4 3M 정책의 2단계 상태 8개)에서 hs5 보상: 머묾 0.34, 닿는 step 0.48, 그 뒤 그리퍼 0이면 0.52–0.53, −0.05 0.49–0.50, −0.2 0.47–0.48, 벌림 0.26–0.37.

### 테스트
`tests/test_hs5_reward.py` 6개: 들기 전 접촉이 3단계이고 머묾보다 0.1 넘게 높음, 접촉 중 그리퍼 정지 > 조임 > 벌림, 들면 높이 점수, 접촉을 잃으면 2단계, 단계 구간·비음수, 교사 버전과 rollout. 전체 145개 통과.

### 실행
```bash
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs5.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs5_s20060 --val-offset 50000 --eval-workers 2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs5.yaml --obs-mode privileged --seed 20096 --run-name teacher_hs5_s20096 --val-offset 50000 --eval-workers 2 --core-offset 4
```
- 다른 PC는 seed 20072·20084·20108(`teacher_hs5_s<seed>`).
- 판단: 2단계 양쪽 접촉 비율, 들기 전 3단계 체류와 그 뒤 lift, 40 mm 도달(4단계), 접촉 뒤 그리퍼 명령 분포.

### hs5 3M 결과 (i7-12700 PC, s20072·s20084·s20108, 2026-12-05)

세 seed를 한 PC에서 동시에 학습했다(각 약 100 step/s, 8–8.4시간). DEV `100–129`, clean / latency 각 30회.

| seed | 성공 | 3M lift | lift 최고 | 3M 양쪽 접촉 | 3M 평균 최고 단계 | 학습 마지막 1/4, 준비 자세 |
|---|---|---|---|---|---|---|
| 20072 | 0 | 27% / 23% | 27% / 30% (2.85M), 13% / 10% (1.65M) | 97% / 97% | 2.87 / 2.90 | 3단계 366/379, PDF lift 79, 놓기 0 |
| 20084 | 0 | 0 | 0 | 0 | 0.03 | 0단계 491/623 |
| 20108 | 0 | 0 | 3% / 3% (1.15M) | 0 | 1.73 | 2단계 229/413, 3단계 163, lift 10 |

- 1M 검토(lift 10%)는 세 seed 모두 미달. s20072는 1M에 DEV 양쪽 접촉 17–23%, 2.1M에 93% / 83%까지 올랐다.
- s20084는 hs3에서처럼 0단계(접근·정렬)를 넘지 못했다. 2단계 이후만 바꾼 hs5와 무관한 seed 특성으로 본다(3·4단계 저장 상태에서 시작하면 lift 48–94%).
- **s20072의 lift 23–30%는 진짜 들기가 아니다.** 아래 진단에서 큐브 바닥 최고 높이는 회차 평균 2–3 mm, 최대 8.6 mm이고 4단계(40 mm)는 0회다. 양쪽 접촉이 있는 step에 큐브가 바닥에서 잠깐 떨어지면 PDF lift 판정이 걸린다. 앞으로 비교에는 `lift_rate`와 함께 4단계 도달률과 큐브 최고 높이를 본다.

### hs5 s20072 진단: 닿으면 벌리는 두드리기 (2026-12-05)

DEV `100–129` clean. 도구는 `pure_rl/diagnose_hs5.py`(들기 전 3단계 구간, critic 비교)와 `pure_rl/probe_close_lift.py`(`--config pure_rl/config_hs5.yaml`). 결과 JSON은 그 PC의 `outputs/diag_hs5/`.

```bash
PYTHONPATH=. python -m pure_rl.diagnose_hs5 --policy outputs/teacher_hs5_s20072/policy_final.zip --out outputs/diag_hs5/s20072_final_det.json
PYTHONPATH=. python -m pure_rl.diagnose_hs5 --policy outputs/teacher_hs5_s20072/policy_final.zip --stochastic --out outputs/diag_hs5/s20072_final_stoch.json
PYTHONPATH=. python -m pure_rl.probe_close_lift --policy outputs/teacher_hs5_s20072/policy_final.zip --config pure_rl/config_hs5.yaml --out outputs/diag_hs5/probe_s20072_final.json
```

**들기 전 3단계 구간 (결정적 / 확률적)**

| | 1M 체크포인트 | 3M final | 2.85M best_lift |
|---|---|---|---|
| 단계별 step 0 / 1 / 2 / 3 (30회 합) | 5984 / 188 / 11820 / 8 | 3495 / 801 / 9287 / 4079 | 3691 / 538 / 11183 / 2588 |
| 2단계 집게 간격 / 그리퍼 / z 명령 | 47 mm / 0.00 / −0.71 | 36 mm / −0.17 / −0.34 | 36 mm / −0.08 / −0.62 |
| 구간 수 (결정적 / 확률적) | 4 / 33 | 2291 / 2382 | 1437 / 1661 |
| 구간 길이 | 1–2 step | 1–2 step(94%), 최대 7–10 | 1–2 step(87%), 최대 9 |
| 진입 직전 그리퍼 명령 | −0.22 / −0.32 | −0.32 / −0.36 | −0.42 / −0.42 |
| 구간 중 그리퍼 명령 평균 / 정지(\|a\| < 0.05) | +0.19 / 0% | +0.22 / 2% | +0.25 / 3% |
| 구간 중 벌림(> 0.1) / 조임(< −0.1) | 57% / 43% | 53% / 41% | 60% / 35% |
| 구간 중 z 명령 평균 / 위로 비율 | −0.56 / 14% | −0.38 / 20% | −0.53 / 13% |
| 끝난 뒤 단계 | 2단계 거의 전부 | 2단계 2251/2291 | 2단계 1362/1437 |
| PDF lift가 걸린 구간 / 큐브 최고 높이 | 0 / 0.4 mm | 18–38 / 7.8–8.6 mm | 12–27 / 11–12 mm |
| 4단계 도달 | 0 | 0 | 0 |

- 3M 정책은 한 회차(600 step)에 약 76번 "닫기(−0.3) → 1–2 step 접촉, 그동안 벌림(+0.2) → 2단계 → 다시 닫기"를 반복한다. 접촉 step(약 0.48)과 2단계(약 0.34)를 번갈아 받아 평균 약 0.41로, 벌린 채 머물기(0.34)보다 높고, 계속 조여 큐브를 짜낼 위험은 피한다.
- critic Q(s, a), 구간 첫 3 step, 그리퍼 명령만 −1…+1: 3M final 33.69–33.82(결정적), 33.27–33.47(확률적). z 명령도 차이 0.1 이하. 여전히 평탄하다.

**강제 닫기·들기 (`probe_close_lift`, 닿을 때까지 닫은 뒤)**

| | 1M | 3M final | 2.85M best_lift |
|---|---|---|---|
| 양쪽 접촉 (간격) | 22/22 (25.3 mm) | 26/27 (23.2 mm) | 26/26 (24.2 mm) |
| 그리퍼 0 + z +1: PDF lift | 20/22 | 25/27 | 18/26 |
| 그리퍼 0 + z +1: 큐브 바닥 40 mm 이상 | 18/22, 최고 126 mm | 23/27, 최고 104 mm | 15/26, 최고 87 mm |
| 정책에 맡김: 접촉 유지 비율 | 6% | 40% | 29% |
| 정책에 맡김: 최고 높이 / 40 mm 이상 | 1.3 mm / 0 | 3.3 mm / 0 | 2.4 mm / 0 |
| 정책에 맡김: 그리퍼 / z 명령 | +0.11 / −0.52 | +0.07 / −0.14 | +0.05 / −0.42 |

- 1M → 3M 동안 접촉 유지는 6% → 40%, 아래로 누르기는 −0.52 → −0.14로 나아졌지만 올리지는 않는다. 같은 자세에서 그리퍼를 멈추고 올리면 85% 넘게 40 mm 이상 든다.

**원인**
1. 들기 전 3단계(접촉)의 한 단계 점프가 접촉 1–2 step만으로도 받아져, 오래 잡거나 올리지 않고 닿았다 떼기를 반복하는 것이 보상상 유리하다.
2. 3단계의 `lift`는 큐브 바닥 높이 / 50 mm라 몇 mm로는 0.04–0.16에 그친다. 올리기의 이득이 접촉 점프에 비해 작다.
3. 유지는 그리퍼 명령 ≈ 0에서만 되는데(hs4 진단: −0.05면 약 20 step 뒤 놓침) 탐색 잡음이 그보다 커서, 학습 경험에 "잡고 올림"이 거의 없다.

**다음 후보 (보상식만, 제안)**
- K. 두드리기 차단: 들기 전 3단계 점수는 양쪽 접촉이 N step 연속일 때만 2단계보다 높다(연속 접촉 step 수를 교사 관측의 래치로).
- L. 올리기 보상: 들기 전 3단계에서 높이 항의 비중을 키우거나, 접촉 유지 중 z 위로(또는 큐브 바닥 상승 속도)에 점수.
- 판정·비교: `lift_rate` 대신(또는 함께) 4단계(40 mm) 도달률과 큐브 최고 높이를 1차 지표로 쓴다.

## 실험 hs4 — 2단계에서 닫을수록 오르는 점수 (`reward-hs4-contact-slope`)

hs3에 2단계 진행 항만 바꿨다. 코드는 `pure_rl/reward_hs4.py`(`ContactSlopePotential`, hs3의 `StraddlePotential`을 상속), 설정은 `pure_rl/config_hs4.yaml`(`config_hs3.yaml`과 `reward_version`만 다름). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs4`.

### hs3 500k 진단 (2026-12-05)

| 진단 | 결과 |
|---|---|
| 검증, 준비 자세 결정적 30회 (s20060 500k) | 25회 0단계, 5회 1단계. 집게가 큐브 위 50–115 mm, xy 15–110 mm 떨어진 채 머묾. 평균 최고 단계 0.3(hs1 같은 step 0.73) |
| 학습 회차, 재시작 단계별 step당 보상 | 2단계 재시작이 0–0.1M부터 0.085–0.106(0단계 수준), s20096도 같음. hs1은 0.1M 0.20, 0.3M부터 0.34 |
| 학습 환경에서 2단계 재시작 17회 (500k 정책) | 17회 모두 1–2 step 안에 2단계를 떠남(2단계 step 비율 0.1%). 행동 약 (x −0.95, y −0.9, z +0.9) |
| critic Q, 강제로 넣은 2단계 상태 | 그리퍼·z 명령을 바꿔도 10.6–10.9(0단계 수준). hs1 500k는 24–30 |
| 정책 없이 2단계 유지(20 step) | 행동 0: 100%, N(0, 0.2): 58%(hs1 46%), N(0, 0.4): 36%(hs1 41%). 2단계가 hs1보다 얇지 않다 |
| 2단계에서 그리퍼만 −0.3씩 닫기 | 열린 `e_pair` 9–14 mm, 첫 1–2 step은 0.311–0.316으로 제자리. 3–5 step에 양쪽 접촉(0.39–0.43, 한 번은 3단계 0.52) |

원인: 2단계 진행 항 셋(`jaw_contact` 5 mm, `depth`, `hold`)이 닿기 전에는 모두 거의 0이다. 열린 `e_pair`에서 `jaw_contact` 0.03, 사이에 둔 자세의 `depth` ≤ 0, `hold`는 접촉이 필요하다. 그래서 2단계가 1단계보다 조금 나을 뿐 닫는 쪽으로 기울기가 없고, critic이 2단계를 0단계와 같게 배웠다. hs1은 `closing`이 바로 0.72를 줘서 2단계가 0.36이었다.

### hs4 변경 (2단계 진행 항만)

| | 항 | 내용 |
|---|---|---|
| G | `closing` | 집게 간격을 70 mm(`GAP_ENTRY_M` 상한)에서 큐브 폭 25 mm까지 선형으로. 양쪽 집게가 닿으면 1이라, 닿은 뒤 더 조여도 오르지 않는다(hs1 1.7M: 계속 조이면 큐브가 빠짐). 큐브가 이미 집게 사이인 2단계에서만 주므로 허공에서 닫기에는 주지 않는다 |
| H | `jaw_contact` | 기준 5 mm → 15 mm(`CONTACT_SLOPE_M`). 열린 `e_pair` 9–14 mm가 꼬리(0.03)가 아니라 기울기(0.3–0.55) 위에 온다 |
| | `depth` | 뺐다(사이에 둔 파지에서 ≤ 0, 쐐기 진입도 1–4 mm) |

- 2단계 진행 = 평균(`closing`, `jaw_contact`, `hold`). 나머지 단계·관문·상수는 hs3와 같다.
- 같은 강제 2단계 상태에서 −0.3씩 닫으면 hs4는 진입 0.336–0.358에서 닫는 step마다 올라 접촉 때 0.429(hs3 0.311–0.316에서 시작, 첫 step 제자리).

### 테스트

`tests/test_hs4_reward.py`: 측정한 닫기 순서에서 2단계 점수가 step마다 오르고 hs3보다 높게 시작, 닿으면 `closing` 1·완전히 열면 0, 2단계 밖에서는 `closing` 없음, 단계 구간·보상 ≥ 0, 교사 버전과 실제 환경 rollout.

### 실행

hs3와 같은 seed(20060, 20072, 20084, 20096, 20108). 이 PC에서는 hs3 s20060을 770k에서 멈추고 hs4 s20060을 돌린다(hs3 s20096은 계속).

```bash
cd <hs4 작업 폴더>   # 브랜치 reward-hs4-contact-slope
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs4.yaml --obs-mode privileged \
  --seed 20060 --run-name teacher_hs4_s20060 --val-offset 50000 --eval-workers 2
```

판단(500k 전후): 2단계 재시작 회차의 step당 보상이 0.3 이상인지, 준비 자세 검증의 평균 최고 단계, 학습 회차의 파지·lift.

## 실험 hs3 — 집게가 큐브를 사이에 두면 2단계 (`reward-hs3-straddle`)

hs2에 2단계 진입 조건 하나를 더했다. 코드는 `pure_rl/reward_hs3.py`(`StraddlePotential`, hs2의 `StableGraspPotential`을 상속), 설정은 `pure_rl/config_hs3.yaml`(`config_hs2.yaml`과 `reward_version`만 다름). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs3`. hs2 s20060은 60k step에서 멈췄다(2026-12-05, 같은 벽에 막힐 것이라 hs3로 대체).

### hs1 3M 진단: 1단계에서 멈춤 (2026-12-05)

| 진단 | 결과 |
|---|---|
| 최종 정책, 준비 자세, 결정적 30회 | 성공 0, 3단계 0. 시간의 52%가 2단계, 39%가 1단계. 2단계에 들어간 18회는 37–43 step에 들어가 머문다(간격 46 mm, 그리퍼 명령 0, 단계 점수 0.36, 그중 `closing` 0.72) |
| 1단계에서 끝난 11회 | 10회가 정렬을 마친 채(xy 1–4 mm, 기울기 2–13°, yaw 4–14°, 간격 47–56 mm) 판 위 20–33 mm에 떠 있다. z 명령 +0.05, IK·충돌 거부 0% |
| critic Q(s, a), z 명령만 0 / −0.25 / −0.5 / −1로 바꿈 | 차이 0.1 이하. 내려가도 얻을 게 없다고 배웠다 |
| 강제로 z −1을 12 step(진단 전용) | 손가락이 거의 수직이면 gripperframe이 판 위 12.6 mm(week11 TCP 하한)에서 멈추고, 큐브 중심(12.4 mm)이 집게 끝 선보다 1.0–2.1 mm 위로 남아 쐐기 판정(`between_jaws`)이 끝내 거짓. 손목이 기울어 움직이는 집게 끝이 판 위 3–5 mm까지 내려간 경우만 2단계, 더 기울면 바닥 접촉으로 회차 종료 |
| 1단계 점수 | 바닥까지 내려가도 0.26, 떠 있으면 0.24. 기울기 항은 수직에 가까운 손가락에 점수를 준다 |

원인: 2단계 입구가 TCP 하한 아래에 있었다. 보상이 정책을 수직 정렬로 이끌고, 그 자세에서는 2단계로 갈 수 없다. hs2의 `depth`가 1–4 mm에 그친 것도 같은 이유이고, hs1 1.7M 진단에서 얕은 파지도 조이기만 멈추면 130 mm까지 들었다.

### hs3 변경 (보상식만)

| | 위치 | 내용 |
|---|---|---|
| E | 1 → 2단계 | 쐐기 판정에 더해 `cube_straddled`도 2단계로 본다: 두 집게 끝(gripperframe, moving_fingertip)이 모두 큐브 윗면 아래이고, 수평면에서 큐브 중심이 두 끝을 잇는 선 위로 두 끝 사이에 투영되며 그 선에서 `CUBE_HALF`(12.5 mm) 이내 |
| F | 2단계 진행 | hs2의 `enclosed_hold`(같은 샘플 쐐기 파지, 얕은 파지로는 못 얻음) 대신 `hold`: 양쪽 집게가 큐브에 닿으면 1, 아니면 감싼 비율. 얕은 파지로 들면 PDF lift(양쪽 접촉, 큐브가 바닥에서 떨어짐)로 3단계가 된다 |
| | Go-Explore 저장 | 3단계 상태 저장 시 쐐기 판정 대신 사이에 둔 파지도 받는다(`env.py`) |

- 위 진단의 11개 멈춤 상태를 강제로 내리면 hs3에서는 11개 모두 2단계(쐐기 거짓이던 102·112·126 포함).
- 나머지 단계·관문·상수는 hs2와 같다.

### 테스트

`tests/test_hs3_reward.py`: 사이에 둠 판정 기하, 진단의 바닥 멈춤 자세가 hs2에서는 1단계·hs3에서는 2단계, 양쪽 접촉의 `hold`, 떠 있으면 여전히 1단계, 얕은 파지로 들면 3단계, 단계 구간·보상 ≥ 0, 교사 버전과 실제 환경 rollout.

### 실행 (seed 5개)

seed는 n_envs(12) 간격으로 20060, 20072, 20084, 20096, 20108. 이 PC(WSL 20코어)에서 20060과 20096(`--core-offset 4`, v21-fit-align s20060을 1.46M에서 멈추고 2026-12-05 시작), 다른 PC에서 20072·20084, 20108은 자리가 나면 돌린다.

```bash
cd <hs3 작업 폴더>   # 브랜치 reward-hs3-straddle
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs3.yaml --obs-mode privileged \
  --seed 20072 --run-name teacher_hs3_s20072 --val-offset 50000 --eval-workers 2
```

- 한 PC에서 둘을 같이 돌리면 env 작업자 코어가 겹치지 않게 두 번째에 `--core-offset`을 준다(작업자는 `seed + rank + offset`번째 코어에 고정, 12개씩). 메모리는 학습 하나에 약 3–4 GB(이 PC 기준).
- 판단(hs1 같은 seed·step과 비교): 준비 자세 검증 회차의 2·3단계 도달, PDF lift율, 3단계 구간 길이와 40 mm 도달(4단계). 증류·평가는 `--config pure_rl/config_hs3.yaml`.

### hs3 3M 결과 (i7-12700 PC, s20072·s20084·s20108, 2026-12-05)

세 seed를 한 PC에서 동시에 학습했다(각 약 100 step/s, 8.5시간). DEV `100–129`, clean / latency 각 30회. hs 단계 번호는 0 접근·정렬, 1 하강, 2 닫기, 3 lift, 4 운반, 5 내리기, 6 놓기다.

| seed | 성공 | lift 최고 (step) | 3M lift | 3M 양쪽 접촉 | 3M 평균 최고 단계 |
|---|---|---|---|---|---|
| 20072 | 0 | 7% / 7% (2.05M) | 0 / 0 | 3% / 3% | 2.03 / 2.03 |
| 20084 | 0 | 7% / 3% (2.75M) | 3% / 0 | 40% / 53% | 1.27 / 1.37 |
| 20108 | 0 | 0 / 7% (300k) | 0 / 0 | 0 / 0 | 2.00 / 2.00 |

- 1M 검토(lift 10%)는 세 seed 모두 미달이다. `policy_best_lift.zip`은 s20072 2.05M, s20084 2.75M, s20108 300k.
- 학습 rollout의 마지막 1/4, 준비 자세 시작: 2단계 이상이 s20072 385/386, s20084 369/455, s20108 399/399. lift는 11, 22(0 → 4 → 16 → 22로 증가 중), 0. 목표에 놓기는 세 seed 모두 0.
- v20-fit(준비 자세의 약 95%가 0단계)과 달리 거의 모든 회차가 2단계에 들어간다. 2단계 진입 조건 E(사이에 둠)는 의도대로 작동했다. 새 정체점은 2단계(닫기)다.

### hs3 3M 진단: 2단계에서 벌린 채 머무름 (2026-12-05)

DEV `100–129` clean, 결정적 rollout. 도구는 `pure_rl/diagnose_hs3.py`(자연 rollout, critic 비교)와 `pure_rl/probe_close_lift.py`(강제 닫기·들기, 진단 전용). 결과 JSON은 그 PC의 `outputs/diag_hs3/`.

```bash
PYTHONPATH=. python -m pure_rl.diagnose_hs3 --policy outputs/teacher_hs3_s20072/policy_final.zip --out outputs/diag_hs3/s20072_policy_final.json
PYTHONPATH=. python -m pure_rl.probe_close_lift --policy outputs/teacher_hs3_s20072/policy_final.zip --out outputs/diag_hs3/probe_s20072_policy_final.json
```

**자연 rollout (2단계 구간 평균)**

| | s20108 final | s20072 final | s20084 final | s20084 best_lift |
|---|---|---|---|---|
| 2단계 도달 / 진입 step | 30/30, 약 37 | 30/30, 약 36 | 19/30 | 21/30 |
| 2단계 체류 step | 560 | 544 | 417 | 495 |
| 집게 끝 간격 | 79 mm | 48 mm | 44 mm | 41 mm |
| 그리퍼 명령 평균 | 0.00 | 0.00 | −0.02 | 0.01 |
| z 명령 평균 | −0.78 | −0.77 | −0.57 | −0.48 |
| gripperframe 높이 | 12.8 mm | 12.8 mm | 14.6 mm | 13.7 mm |
| 양쪽 집게 접촉 step 비율 | 0% | 2% | 2% | 1% |
| IK·충돌 거부 | 0% | 0% | 0% | 0% |
| 항 평균 `jaw_contact` / `depth` / `hold` | 0.00 / 0.18 / 0.00 | 0.06 / 0.69 / 0.02 | 0.16 / 0.52 / 0.02 | 0.25 / 0.74 / 0.01 |
| 스텝 보상 | 0.33 | 0.35 | 0.34 | 0.35 |
| lift | 0 | 0 | 1 | 2 |

- 25 mm 큐브를 40–80 mm로 벌린 집게 사이에 두고, 그리퍼 명령 0, z는 아래로(TCP가 week11 하한 판 위 12.8 mm에 걸림) 600 step 끝까지 머문다. 거부가 없으므로 막힌 것이 아니라 정책이 고른 상태다.
- 접촉 없이 `depth`가 0.5–0.7을 주어 이 상태가 스텝당 약 0.35를 받는다. 양쪽 접촉으로 얻는 차이는 2단계 안에서 약 0.07/step이다.

**critic Q(s, a), 2단계 상태 8개 평균, 그리퍼 또는 z 명령만 바꿈**

| | −1 | −0.5 | 0 | +0.5 | +1 |
|---|---|---|---|---|---|
| s20072 그리퍼 | 29.35 | 29.39 | 29.40 | 29.40 | 29.39 |
| s20084 best_lift 그리퍼 | 26.82 | 27.23 | 27.31 | 27.26 | 27.03 |
| s20108 그리퍼 | 27.63 | 27.70 | 27.73 | 27.72 | 27.70 |
| s20072 z | 29.40 | 29.39 | 29.37 | 29.33 | 29.27 |

닫든 열든, 내리든 올리든 Q 차이가 0.1–0.5다(hs1 1단계 진단과 같은 양상이 한 단계 위에서 반복). 한 step 닫아도 다음 step의 정책이 원래 행동으로 돌아가므로 얻을 것이 없다고 배웠다.

**강제 닫기·들기 (진단 전용, 학습에 쓰지 않음)**: 2단계 진입 3 step 뒤부터 그리퍼 −1을 양쪽 집게가 닿을 때까지(최대 8 step) 넣는다. 접촉은 간격 25–27 mm에서 생긴다. 그 뒤 (a) 그리퍼 0 + z +1을 25 step, 또는 (b) 정책에 맡겨 40 step.

| | s20072 | s20084 best_lift | s20084 final | s20108 |
|---|---|---|---|---|
| 양쪽 접촉 | 30/30 | 21/21 | 18/19 | 18/30 |
| (a) PDF lift | 28/30 | 16/21 | 15/18 | 12/18 |
| (a) 큐브 바닥 40 mm 이상 (4단계) | 25/30, 최고 115 mm | 14, 최고 100 mm | 12, 최고 100 mm | 6, 최고 102 mm |
| (b) 접촉 유지 | 1–2 step 후 놓침 | 같음 | 같음 | 같음 |
| (b) 최고 높이 | 0.8 mm | 2.5 mm | 3.0 mm | 1.5 mm |
| (b) 정책의 그리퍼 / z 명령 | +0.06 / −0.66 | +0.03 / −0.44 | +0.01 / −0.57 | +0.15 / −0.34 |

- 사이에 둔 자세에서 닿을 때까지 닫고 그리퍼를 멈춘 채 올리면 대부분 들린다(s20072 30회 중 25회가 40 mm 이상). hs3의 2단계 진입은 들 수 있는 자세다.
- 정책에 맡기면 계속 아래로 누르고 그리퍼를 조금 열어 1–2 step 안에 접촉을 놓친다. 닫은 뒤 올리는 행동을 배우지 못했다.
- 처음 시도한 그리퍼 −1 6 step 고정은 간격이 6–8 mm까지 줄어 큐브를 짜냈다(`diagnose_hs3`의 C1·C2). 닿을 때까지만 닫는 `probe_close_lift`가 위 표다.

**원인**
1. 닫지 않고 머무는 2단계 상태의 점수가 높다. `depth`가 접촉 없이 0.5–0.7을 주어, 닫아서 얻는 차이(약 0.07/step)와 3단계 하한(3/7 ≈ 0.43)과 머무는 점수(약 0.35)의 차이가 작다.
2. 이득은 닫기 → 유지 → 올리기를 이어서 해야 생기는데, 한 step 탐색으로는 보상 차이가 보이지 않는다(critic 평탄).

**다음 후보 (보상식만, 제안)**
- A. 2단계에서 접촉이 없으면 점수를 낮춘다(예: `depth`를 `jaw_contact`에 곱한다).
- B. 양쪽 집게 접촉 유지를 3단계 진입으로 올린다. 닫기가 한 단계 점프(+1/7 ≈ 0.14/step)가 되고 3단계 안에서 높이를 점수화한다.
- C. 3단계의 `c_hold`(그리퍼 정지)는 유지한다. 강제 실험에서 "그리퍼 0 + 올림"이 들기에 성공한 방식이다.

## 실험 hs2 — 놓치지 않는 파지 (`reward-hs2-stable-grasp`)

hs1과 같은 단계·관문·상수에, hs1 1.7M 진단으로 찾은 파지 문제를 고치는 항을 더했다. 코드는 `pure_rl/reward_hs2.py`(`StableGraspPotential`, hs1의 `HandSetPotential`을 상속), 설정은 `pure_rl/config_hs2.yaml`(`config_hs1.yaml`과 `reward_version`만 다름). 교사 버전은 `pure_rl_6dof_20hz_teacher_v8_hs2`라 hs1 교사와 섞이지 않는다.

### hs1 1.7M 진단 (2026-12-04)

| 진단 | 결과 |
|---|---|
| 준비 자세 시작, 검증 조건 120회(결정적 30, 확률적 90) | 3단계 도달 1회. 결정적 30회 중 15회는 약 40 step에 2단계(큐브가 집게 사이)에 들어가 남은 약 550 step 동안 머문다. z 명령 −0.93, 그리퍼 명령 0.00, 집게 간격 40–48 mm(큐브 25 mm에 닿지 않음), step당 0.36 |
| 학습 기록의 3단계 회차(최근 1,500회 중 376회) | 89%가 저장된 3단계 상태에서 재시작한 회차 |
| 2단계 머무름 상태에서 그리퍼를 강제로 닫기(진단 전용, 4곳) | 2 step 만에 감싼 파지(3단계, 0.46). 계속 조이면 2–4 step 뒤 간격 5–7 mm, 큐브가 20–90 mm 밀려나며 0단계(0.09) |
| 학습 조건 200회(지연 DR, Go-Explore)의 3단계 구간 20개 | 길이 중앙값 4 step, 20개 모두 큐브를 놓침(18개 0단계). 최고 높이 중앙값 20 mm, 최대 36 mm, 40 mm 0회. 들면서 계속 조임(z +0.71, 그리퍼 평균 −0.28), 간격 18 → 11 mm, 양쪽 접촉은 유지된 채 큐브 중심이 쐐기를 벗어나 0.1–0.46 m/s로 미끄러짐 |
| 닫은 뒤 그리퍼 명령을 고정하고 위로(4곳) | 0: 4곳 중 3곳에서 130 mm까지 들고 25 step 유지. −0.05: 14–21 step 뒤 놓침. −0.1: 8–12. −0.2: 6–7. −0.4 이하: 4–5 |
| 쐐기 깊이(집게 끝 선에서 경첩 쪽으로 큐브 중심까지) | 1–4 mm(집게 길이 80 mm). week11 TCP 하한(`EEF_LOW` z 8 mm = 판 위 12.8 mm) 때문에 손가락을 세운 파지에서는 고정 집게 끝이 큐브 중심(12.5 mm)보다 낮아질 수 없어 크게 깊어지지 않는다. 스크립트 성공 파지는 손가락을 거의 눕힌 자세다 |
| hs1 `vertical_first` | 똑바로 들어도 관절별 속도 제한 때문에 step 끝 순간 수평 속도가 0.05–0.12 m/s로 흔들린다(step 평균 0.005–0.025 m/s). 기준 0.02 m/s라 모든 들기에서 거의 0이었다 |

원인: 보상이 "조이기"를 막지 않았다. hs1의 `c_hold`는 그리퍼 명령이 0 이하면 만점이라 계속 조여도 만점이고, 2단계의 `closing`은 닿기 전에 반쯤 닫기만 해도 0.75라 머무는 편이 안전했다.

### hs2 변경 (보상식만)

| | 위치 | 항 | 상수 |
|---|---|---|---|
| A | 3–5단계 진행 | `no_slip` = 1 − tanh(\|v_큐브 − v_gripperframe\| / 0.05 m/s) | `SLIP_SCALE_MS` 0.05: 쥔 채 들 때 0.01–0.02, 빠질 때 0.1–0.46 |
| A | 3–5단계 준수 | `c_hold` = 1 − tanh(\|그리퍼 명령\| / 0.05): 명령을 멈출수록 만점(hs1은 닫는 명령이면 만점) | `HOLD_CMD_SCALE` 0.05: −0.05에서 이미 놓침 |
| B | 2단계 진행 | `depth` = 쐐기 깊이 / 4 mm (최대 1) | `DEPTH_M` 4 mm: 측정 1–4 mm, TCP 하한으로 더 깊어지기 어렵다 |
| C | 2단계 진행 | `closing`(그리퍼 각) 대신 `jaw_contact` = 1 − tanh(e_pair / 5 mm): 양쪽 집게가 큐브 옆면에 닿을수록 오른다 | `CONTACT_SCALE_M` 5 mm |
| D | 3단계 진행 | `vertical_first` 대신 `straight_lift` = 1 − tanh(들기 시작 위치에서 큐브 수평 이동 / 10 mm) | `LIFT_DRIFT_M` 10 mm |

- 2단계 진행 = 평균(`jaw_contact`, `depth`, `enclosed_hold`). 머무름 상태 점수: hs1 0.36 → hs2 0.34, 닿은 상태 0.41.
- D의 들기 시작 위치는 PDF lift 때 래치하고, 교사 관측의 "lift 때 집게 기준 큐브 위치" 칸(hs1에서 0)에 넣어 보상이 관측의 함수로 남는다. lift가 풀리면 0.
- `HS1State`에 `jaw_pivot`, `pair_distance`, `slip_speed`를 더했다(hs1은 읽지 않는다). `slip_speed`는 step 끝 상태로 `mj_comPos`·`mj_comVel`를 다시 계산한 뒤 `mj_objectVelocity`로 잰다.
- hs1의 `observe`는 `_stage_progress`(단계와 진행 항)와 점수 계산으로 나눴다. hs1 동작은 같고 hs1 테스트가 그대로 통과한다.
- 진단 결과 같은 1.7M 정책 상태에서: 닫고 명령 0으로 들면 미끄러짐 0.01–0.02 m/s, `no_slip` 0.7–0.8, 4단계까지 오르며 step 보상 0.49 → 0.67. 명령 −0.2로 조이면 `c_hold` 0.001, 4 step 뒤 미끄러짐 0.2 m/s, 0단계.

### 테스트

`tests/test_hs2_reward.py`: 2단계는 닿지 않고 닫기만 해서는 점수가 같고(C) 접촉·깊이로 오른다(B), 쐐기 깊이 부호, 쥔 채 명령 0이 조이기·미끄러짐보다 높다(A), 들기 시작 래치와 관측 칸(D), 단계 구간·보상 ≥ 0(무작위 400 상태), 교사 버전, 실제 환경 rollout.

### 실행

```bash
cd /home/yangys/so101-pure-rl-10hz-hs2
PYTHONPATH=. python -m pure_rl.train --config pure_rl/config_hs2.yaml --obs-mode privileged \
  --seed 20060 --run-name teacher_hs2_s20060 --val-offset 50000 --eval-workers 2
```

판단(hs1 같은 seed·step과 비교): 준비 자세에서 시작한 검증 회차의 3단계 도달, 3단계 구간 길이와 40 mm 도달(4단계), PDF lift율. 증류·평가는 `--config pure_rl/config_hs2.yaml`로 한다.

## 실험 hs1 — 우리가 정한 상수로 만든 보상 (`reward-hs1-handset`)

> **보상 상수는 허용된다 (조교 답변 2026-12-04, 사용자 결정 2026-12-04).** "보상 함수를 설계하는 과정에서 생기는 상수값들은 정상적인 강화학습 방법"이라는 답에 따라, 보상식 안에 우리가 정한 상수를 넣는 것은 모든 보상 버전에서 허용한다. hs1은 처음에 제약 예외로 만들었지만 이제 정식 방법이다. 상수는 보상식 안에서만 쓰고, 성공 판정·종료·±100·week11 행동 인터페이스와 하드 제한·준비 자세·관측은 수업 값 그대로다. 스크립트·사전 계산 행동은 없고, 행동 반경 제한도 행동을 막지 않고 보상으로만 유도한다.
>
> **교수님 기준 점검 (`docs/KakaoTalk_261202_001003.jpg`).** 정책(SB3 SAC 하나)이 집게 끝 xyz 변화량(IK 추종)과 손목·그리퍼 관절 변화량을 직접 낸다. 그리퍼 개폐도 정책 행동 5번이다. 룰 기반 순차 동작, residual RL, 데모·웜업 행동은 없다. Go-Explore 리셋(정책이 스스로 도달한 상태에서 재시작)은 커리큘럼, 학생 DAgger는 특권정보 전문가 증류다. hs1은 `action.py`, `real_controller.py`, `judge.py`를 바꾸지 않는다.

- 코드: `pure_rl/reward_hs1.py`(상수는 파일 맨 위 한 블록). 설정: `pure_rl/config_hs1.yaml`(기본 `config.yaml`과 `reward_version`만 다름). 학습은 `--config pure_rl/config_hs1.yaml`로 한다.
- 실행 이름: `teacher_hs1_s<seed>`.

### 학습 경과 (`teacher_hs1_s20060`, 3M 진행 중)

2026-12-04 17:00에 v21-fit s20060(1.75M, 1M 진행 보류 판정)을 멈추고 시작했다. 911k 기준:

| 학습 회차 | 2 닫기 | 3 들기 | PDF lift | 4 운반 |
|---|---|---|---|---|
| 0–343 | 0 | 0 | 0 | 0 |
| 343–687 | 153 | 15 | 7 | 0 |
| 687–1031 | 210 | 31 | 20 | 0 |
| 1031–1374 | 193 | 59 | 43 | 1 |
| 1374–1718 | 224 | 50 | 36 | 0 |
| 1718–2062 | 199 | 81 | 50 | 0 |

- v21-fit에서 막혔던 1 → 2단계 전환이 400k 전에 나왔고, PDF lift가 학습 회차에서 꾸준히 늘었다. 4단계(40 mm 이상 들고 운반)는 아직 거의 없다.
- 검증(clean 30회) 평균 최고 단계는 0.07(50k) → 0.93(900k), 900k에 lift 1회. 성공 0. 같은 기간 v21-fit s20048은 0이었다.
- 바닥 접촉 종료는 학습 회차 구간마다 30–66회로 남아 있다.

### 행동 인터페이스의 충돌 거부 (유지, 2026-12-04)

`action.py`는 IK 목표와 다음 step의 드라이버 경로가 바닥·모니터·프레임에 닿으면 요청 이동을 1, 0.5, 0.25, 0.125배로 줄이고, 모두 닿으면 위치 관절을 멈춘다. 재시도 배율·IK 오차 한계·작업 영역·관절 변화 한계는 week11 값이지만, 환경 충돌 검사는 v11에서 우리가 넣은 것이다(week11 자료·PDF에는 없다). 정책 행동을 바꾸는 층이라 개입 정도를 쟀다. hs1 1.4M 체크포인트, clean 10회(5,639 step): 충돌 거부 0회, IK 거부 0회, 집게 끝이 판 위 30 mm 이하인 2,080 step에서도 0회. 바닥 접촉은 1회로, 이 층을 통과한 뒤 물리적으로 닿았다. 결과에 영향이 없어 그대로 둔다. 충돌 검사를 끈 대조 버전은 브랜치 `reward-hs1-nocol`(`pure_rl/config_hs1_nocol.yaml`)에 따로 저장했다(학습은 하지 않았다).

### 구조

7단계, `level = (단계 + 내부 점수) / 7`, 내부 점수 ∈ [0, 1). 모든 step 보상 ≥ 0(바닥 종료가 매력적이 되지 않게). 각 단계 내부 점수 = `0.75 × 진행 + 0.25 × 준수 가점`. 준수 가점은 감점 대신이며 최대치가 단계 구간의 1/4이라 다음 단계 진행보다 클 수 없다.

| 단계 | 진입 조건 | 진행 항 |
|---|---|---|
| 0 접근·정렬 | 시작 | hover 지점(큐브 위 40 mm)까지 `1 − tanh(d / 0.1 m)`, 큐브 중심까지 수평 오차 `1 − tanh(e / 10 mm)`, 손가락 수직도, 닫는 방향–옆면 각, 집게 간격 35–60 mm |
| 1 하강 | 진입: 수평 오차 ≤ 10 mm, 기울기 ≤ 20°, 옆면 각 ≤ 15°, 간격 30–70 mm. 하강 중 유지: 수평 ≤ 15 mm, 기울기 ≤ 25°, 옆면 각 ≤ 20° (이력 현상) | 40 mm → 큐브 중심 높이까지 내려간 비율, 중심 맞춤 |
| 2 닫기 | 큐브가 집게 쐐기 안 | 닫은 비율, 같은 샘플 감싼 파지 비율 |
| 3 들기 | 같은 샘플 감싼 파지 ≥ 80% (또는 PDF lift 중 양쪽 접촉), `h_peak` < 40 mm | 평균(큐브 바닥 높이 / 50 mm, 수직 우선 `1 − tanh(큐브 수평 속도 / 0.02 m/s)`) |
| 4 운반 | 파지, `h_peak` ≥ 40 mm | **곱** `높이 유지 × 목표 접근`: 높이 유지 = 큐브 바닥 35–65 mm면 1, 밖이면 `1 − tanh(벗어난 거리 / 10 mm)`. 목표 접근 = `1 − tanh(수평 거리 / 0.1 m)` |
| 5 내려놓기 | 파지, PDF lift, `h_peak` ≥ 40 mm, 목표 수평 오차 ≤ 10 mm | 50 mm → 3 mm까지 내려간 비율, 목표 중심 |
| 6 놓기·후퇴 | 들어 올린 큐브가 목표 안에 놓임(PDF 판정) | 그리퍼 개방, 집게 높이 / 60 mm(큐브 접촉 없을 때), 탑뷰 가시성, 2초 유지 |

`h_peak`: 이번 들기(PDF lift 래치) 동안 파지한 채 도달한 큐브 바닥 최고 높이. lift 래치가 풀리면(떨어뜨림, 목표 밖에 내려놓음) 0. 보상이 관측의 함수가 되도록 교사 관측의 `d_lift` 칸(hs1은 쓰지 않던 칸)에 넣는다. 칸의 의미가 바뀌므로 hs1 교사는 `pure_rl_6dof_20hz_teacher_v8_hs1` 버전을 달고, 학습·평가·증류가 보상 버전에 맞는 교사 버전만 받는다.

높이 먼저, 그다음 이동: 40 mm에 닿기 전에는 이동 점수가 없는 3단계이고, 3단계 안에서 옆으로 끌면 점수가 깎인다. 4단계는 높이가 구간 밖이면 이동 점수가 곱으로 줄어든다(목표 50 mm 앞에서 큐브 바닥 50 mm → 0.54, 25 mm → 0.13, 10 mm → 0.01). 5단계는 높게 운반한 뒤에만 열리므로 낮게 끌고 가 놓는 길이 없다.

준수 가점(행동 반경 제한, 보상으로만): 집게 상자 x 0.20–0.40 m·y ±0.10 m·높이 ≤ 120 mm, 집게 끝 site가 작업판 위 3 mm 이상, 모니터 여유 ≥ 30 mm, 잡기 전 큐브 속도 ≤ 0.05 m/s(0–1단계), 큐브 바닥 > 10 mm에서 그리퍼 열기 행동 없음(3–5단계), 행동 변화량. 단계마다 해당 항만 평균한다.

### v21-fit의 1단계 시작 회차 진단 (hs1 설계 근거)

학습 기록에서 v21-fit은 학습 회차의 31%를 Go-Explore 1단계 저장 상태에서 시작했지만(s20060 1,027/3,326, s20048 637/2,036), 2단계 이상은 s20048 2회뿐이었다. v21은 1단계 상태가 한 번도 저장되지 않았다(4,252회 모두 준비 자세 시작). 학습과 같은 방식(확률적 정책, 처음 1단계에 든 순간)으로 시작 상태를 다시 만들어 진단했다(DEV `100–129` clean, 시작 상태당 결정적 1·확률적 3회).

| 항목 | s20048 (950k) | s20060 (1.5M) |
|---|---|---|
| 1단계 진입 회차 | 11/30 | 6/30 |
| 진입 시 집게 간격 | 58 mm | 136 mm |
| 진입 시 쐐기 평면 이탈 | 6–12 mm (허용 12.5) | 7–10 mm |
| 진입 시 접촉 | 없음 9, 고정 집게만 2 | 없음 6 |
| 1단계에 머문 step | 평균 1.1 | 평균 1.0 |
| 빠질 때 z 명령 / 그리퍼 명령 | +0.8 / +0.3–0.4 (연다) | +0.99 / +0.8–0.9 |
| 양쪽 접촉·파지 | 0/44 | 0/24 |

저장된 1단계 상태는 큐브가 쐐기 평면 허용치 가장자리를 스친 상태이고(s20060은 136 mm로 벌려 쐐기가 커진 덕), 정책은 1 step 만에 위로 올라가며 그리퍼를 닫지 않는다. "내려가 멈추고 닫기"가 보상으로 유도된 적이 없다. hs1의 하강 단계와 간격 30–70 mm 제한이 이것을 겨냥한다.

### 상수를 정하기 전 측정 (진단 전용, 학습에 쓰지 않음)

손가락을 바깥쪽으로 τ 기울인 자세에서 위치·방향을 정확히 맞출 수 있는 최소 τ (week11 관절 한계, 로봇–환경 접촉 없음, 그리퍼 0.35 rad = 간격 47 mm):

| x (m) | 큐브 중심 높이 12.5 mm | 40 mm | 60 mm | 80 mm | 모니터 여유 (80 mm) |
|---|---|---|---|---|---|
| 0.27 | 0° | 0° | 0° | 5° | 116 mm |
| 0.30 | 0° | 0–5° | 5–10° | 10° | 91 mm |
| 0.33 | 10° | 15° | 15° | 20° | 70–77 mm |
| 0.36 | 20° | 25° | 25° | 30° | 49–69 mm |
| 0.39 (목표) | 30–35° | 35° | 35–40° | 40° | 33–38 mm |

- 손가락을 완전히 수직으로 두는 자세는 스폰 범위 안쪽에서만 가능하다(손목 굽힘 한계 1.658 rad). 그래서 기울기 조건은 0–1단계(스폰 위)에만 두고 20°로 정했다. 목표 위(4–6단계)에는 기울기 조건이 없다.
- 큐브 중심 높이에서 가장 낮은 집게 메시는 작업판 위 5–6 mm다. 바닥 여유 3 mm와 충돌하지 않는다.
- 목표 위 모니터 여유는 집게 높이 80 mm에서 33 mm까지 줄어든다. 모니터 여유 기준을 30 mm로, 운반 높이를 큐브 바닥 35–65 mm로 정했다.
- 준비 자세 집게 높이는 113.6 mm다. 상자 높이 상한 120 mm 안이다.

### 테스트

하강 문 보완: 0단계의 hover 거리 점수는 기준이 100 mm라 오차 10 mm에서 이미 0.90이고 문 직전의 몇 mm를 맞출 기울기가 거의 없었다. 수평 오차 항(기준 10 mm: 12 mm → 0.17, 20 mm → 0.04)을 더했다. 문은 진입과 유지 기준을 나눠, 하강 중 1 mm 흔들림으로 1 ↔ 0단계가 뒤집히며 0.14씩 깎이지 않게 했다. 하강 래치는 교사 관측의 `d0` 칸(hs1에서 비어 있던 칸)에 넣어 보상이 관측의 함수로 남는다. 파지나 PDF lift가 되면 래치는 풀린다.

`PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests`: 121개 통과. `tests/test_hs1_reward.py`: 상수 간 관계와 장면(스폰·목표·준비 자세·EEF 한계), 단계 구간과 보상 ≥ 0(무작위 400 상태), 1단계 진입 경계(10 mm, 20°, 15°, 간격)와 유지 경계(15 mm, +5°)·하강 래치, 0단계 유도 방향, 준수 가점 방향과 "준수만으로 다음 단계를 넘지 못함", 들기(수직 우선)·`h_peak` 래치와 초기화·운반 곱(높이별 점수)·낮게 끌기 차단·내려놓기·놓기, 교사 버전 분리, Go-Explore 파지 재확인 단계(3–5), 실제 환경 rollout, 기존 성공 스크립트 재생. 스크립트는 큐브를 36 mm까지만 들어 4–5단계 없이 3 → 6으로 성공한다.

### 실행

```bash
git fetch && git checkout reward-hs1-handset
PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests
PYTHONPATH=. nohup python -m pure_rl.train --config pure_rl/config_hs1.yaml --obs-mode privileged --seed 20060 --run-name teacher_hs1_s20060 --val-offset 50000 --eval-workers 2 > outputs/teacher_hs1_s20060.log 2>&1 &
# 진단도 같은 설정으로: python -m pure_rl.diagnose_grasp --config pure_rl/config_hs1.yaml ...
```

### 판단 기준 (v21-fit-align 같은 seed·step과 비교)

- 단계별 최초 도달 비율(`max_stage` 분포), 감싼 파지율, lift율, 성공률, 준수 항목별 평균, 바닥·모니터 종료율.
- 주의: `max_stage`는 hs1이 0–6, v 시리즈가 0–3이라 직접 비교하지 않는다. 비교는 파지·lift·성공으로 한다.
- 1단계 진입이 드물면 진입 허용치(10 mm, 20°, 15°)를 먼저 넓힌다. 운반 높이를 거치지 않고 3 → 6으로 가는 정책이 나오면 운반 진입 높이를 낮출지 검토한다.

## 다음 실험 v21-fit-align — 닫는 방향을 큐브 옆면에 맞춘 접근 (`reward-v21-fit-align`)

v21-fit의 0단계 점수에 닫는 방향 정렬 cos²θ를 하나 더 곱한다. `pure_rl/config.yaml`의 기본 `reward_version`이 `v21-fit-align`이다. 대조군은 v21-fit 3M(`teacher_v21fit_s20060`, `_s20048`)이다.

### v21-fit 중간 결과와 바닥 접촉 진단 (2026-12-04)

- 검증(DEV `100–129`): s20060은 950k까지, s20048은 400k까지 감싼 파지·lift가 0이다. s20048의 200k 검증에서 같은 샘플 감싼 파지 1회(clean 3%)가 나왔다. 닫은 집게로 누르는 v21의 모습은 두 seed 모두 사라졌다.
- 추적: s20060(950k)은 그리퍼를 거의 끝까지 열고(중앙값 135 mm), s20048(400k)은 적당히 연다(63 mm). 둘 다 집게(`gripperframe`)를 작업판 위 약 50 mm에 띄워 두고 1단계에 들어가지 않는다.
- 바닥 접촉 종료가 원인인지 진단했다(s20060 1M, s20048 450k, clean DEV 20개. 강제 하강은 진단에만 썼다).

| 질문 | 결과 |
|---|---|
| 안전장치(충돌 거부)가 하강을 막나 | 큐브 근처 step의 충돌·IK 거부 0% |
| 학습 회차의 바닥 종료 | s20060 44% → 4%, s20048 38% → 11% (떠 있기를 배운 시점과 맞음) |
| 큐브 근처 z 명령 | 평균 +0.2, 오락가락 |
| critic Q(z = −1) − Q(정책) | −0.01 ~ −0.04 (거의 구분 없음) |
| 강제 하강 40 step | s20048: 14/20 바닥 종료(움직이는 집게, TCP 15–30 mm에서). s20060: 11/20 큐브 높이까지 내려가지만 쐐기 밖, 바닥 2, 1단계 1 |
| 큐브 근처 닫는 방향 축 기울기 (`gripperframe` z의 \|z\|) | s20060 0.53–0.69, s20048 0.35–0.60. 준비 자세 0.54 |
| 움직이는 집게 끝 높이 − 고정 집게 끝 높이 | −21 mm (s20060), −25 mm (s20048) |
| 1단계 `align`(clipped cos 2θ) | 준비 자세 27%가 0, 큐브 근처 중앙값 0 |

결론: 바닥 종료는 결과이고 원인은 기울어진 닫는 방향 축이다. 열린 집게의 움직이는 쪽이 아래로 처져 큐브 높이까지 내려가기 전에 작업판에 닿는다. 수평 축은 1단계에 들어간 뒤의 `align`에서만 점수를 받으므로 0단계에 이 방향의 신호가 없다. 바닥 종료를 없애는 것은 v11(집게를 바닥에 대고 머묾, 충돌 97%)의 꼼수를 다시 여는 것이라 하지 않는다.

### v21-fit-align 변경

- 0단계: `aligned_fit_approach = approach × fit × cos²θ`. θ는 1단계 `align`과 같은 각도다. 닫는 방향 축(MJCF `gripperframe` site의 z 축)과 가장 가까운 큐브 옆면 법선(큐브 local x·y) 사이 각이다.
- cos²θ = (1 + cos 2θ)/2: 면 법선 1, 수평 대각선 1/2, 수직 축에서만 0이다. 1단계 `align`은 cos 2θ를 0에서 잘라 45°를 넘으면 평평한 0이라 곱하면 기울기가 사라진다. 그래서 같은 각도의 잘리지 않은 형태를 쓴다.
- 준비 자세 0단계 항은 DEV 30개에서 0.18–0.35(중앙값 0.31)로 모두 0보다 크다.
- v21 유지 보간의 `L_before`(0단계)도 같은 점수에서 출발한다. 1단계 이후와 같은 샘플 파지 판정, Go-Explore 저장 조건은 v21과 같다.

### 제약·상수 전체 점검

새로 쓰는 값

| 값 | 출처 | 판정 |
|---|---|---|
| 닫는 방향 축 | MJCF `gripperframe` site 자세, 매 step 계산 | 시뮬레이터 사실 |
| 큐브 옆면 법선 | 큐브 자세(시뮬레이터), 정육면체 형상(PDF) | 시뮬레이터 사실 |
| cos² (지수 2) | 정육면체 90° 대칭에서 오는 각도 함수. 조정값이 아님 | 상수 없음 |
| `fit`의 큐브 폭 `2 × CUBE_HALF` | PDF 25 mm | 수업 값 |

함께 쓰는 기존 값

| 값 | 출처 |
|---|---|
| `approach` 기준 거리 `e_pair0` | 각 회차 준비 자세에서의 `e_pair`(계산값) |
| `N_STAGES = 4`, 단계 구조 | 기존 설계(물리 기준값 아님) |
| 성공 +100, 실패 −100 | week11 `reward_common` |
| `FRAME_SKIP` 25, timestep 0.002 s | week11, MJCF |
| 행동 크기 0.008·0.008·0.005 m, 관절 변화 0.22 rad, IK 45회·0.015·0.01 m·0.12 rad·1e-5 m, 재시도 비율 | week11 config·env.py |
| `EEF_LOW`·`EEF_HIGH`, 작업 영역 | week11 config |
| 준비 자세 | week6 FK 예시 + week11 그리퍼 0.2 rad |
| 구동 속도 제한 1.0–2.0 rad/s, 100 Hz | week6 arm_driver |
| 시간 제한 30 s, 유지 2 s, 큐브·목표 크기, 스폰 범위 ±5 mm | PDF |
| 카메라 20 Hz, 관절 상태 50 Hz 지연 | week7, week6 |

금지 3가지

| 항목 | 확인 |
|---|---|
| 로봇이 알 수 없는 물리값(마찰·질량·힘) | 쓰지 않는다. 새 항은 자세와 형상만 쓴다 |
| 학습에 영향을 주는 사전 계산 값 | 없다. 목표 자세·각도·오프셋을 미리 정하지 않는다. 축 정렬 목표는 매 step의 큐브 자세에서 나온다 |
| 사전 계산 행동 | 없다. 손목·그리퍼는 정책 출력이다. 진단의 강제 하강은 평가 전용이고 학습·리셋에 쓰지 않는다 |

사용자 판단으로 남긴 기존 항목(이번 변경과 무관): 특권 교사 관측(85D)과 시뮬레이터 정답 기반 보상은 교수님 답변의 "특권정보 증류 허용"에 근거한다. 문서화된 진단용 숫자(`SCRIPTED_SEED` 955, Gate 3 방향 샘플 32개, 진단의 근처 반경 40 mm)는 테스트·진단 전용이고 학습에 들어가지 않는다.

### 테스트

`PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests`: 110개 통과. v21 보간·저장 테스트를 `v21-fit-align`으로도 돌린다. 새 테스트는 기울기·yaw가 커질수록 점수가 단조 감소하는지, 수직 축에서만 0인지, 대각선에서 1/2인지, clipped `align`이 0인 구간(45° 초과)에서도 기울기가 있는지, `fit`이 유지되는지, 1단계가 v21과 같은지 확인한다.

### 실행

i7 PC(WSL 12 GB)는 3M 실행 두 개까지 동시에 돌릴 수 있다. v21-fit 두 실행 중 하나가 끝나면 시작한다.

```bash
git fetch && git checkout reward-v21-fit-align
PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests
PYTHONPATH=. nohup python -m pure_rl.train --obs-mode privileged --seed 20060 --run-name teacher_v21fitalign_s20060 --val-offset 50000 --eval-workers 2 > outputs/teacher_v21fitalign_s20060.log 2>&1 &
```

### 판단 기준 (v21-fit 같은 seed·step과 비교)

| 결과 | 다음 행동 |
|---|---|
| 큐브 근처 닫는 방향 축 \|z\| 감소, 1단계 진입, 감싼 파지 | 3M까지 보고 seed `20048`, `20036` 재현 |
| 축은 수평이 되는데 여전히 50 mm 위에 머묾 | 하강 진단 반복(강제 하강 결과, 바닥 종료 비율) |
| 0단계 점수가 낮아져 접근 자체가 줄어듦 | 곱 대신 평균 형태를 검토 |

## 다음 실험 v21-fit — 집게가 큐브 폭만큼 벌어진 접근 (`reward-v21-fit`)

v21의 파지 판정은 그대로 두고 0단계 점수에만 `fit`을 곱한다. `pure_rl/config.yaml`의 기본 `reward_version`이 `v21-fit`이다. 대조군은 아래 v21 3M 실행이다.

### v21 3M 결과 (i7-12700 PC, 2026-12-04)

`teacher_v21_s20060`: v21, seed `20060`, 50k마다 DEV `100–129` 검증. 2.35M에서 사용자 결정으로 멈췄다.

| 구간 | 양쪽 집게 접촉 (clean · latency) | 감싼 파지 (v20 · v21 기준) | 공중 파지 | lift · 성공 |
|---|---|---|---|---|
| 0–400k | 0–30% | 0 | 0–7% | 0 |
| 450k–950k | 23–77% | 0 | 3–37% | 0 |
| 1.0M (go/no-go) | 0% | 0 | 0 | 0, no-go |
| 1.05M–1.65M | 0–80% | 0 | 0–37% | 0 |
| 1.7M–2.3M | 0–93% (2.05M: 83% · 87%) | 0 | 최대 40% · 60% | 0 |

2.05M 체크포인트 진단 (`diagnose_grasp`, clean 30회, 그리퍼 추적 포함):

| 항목 | 값 |
|---|---|
| 양쪽 접촉 회차 / step | 100% / 648 (latency 87% / 609) |
| 감싼 파지, lift | 0 |
| 양쪽 접촉 step의 그리퍼 각도 | 648/648이 −0.175 rad(닫힌 한계). 전체 step의 10·50·90 백분위도 모두 −0.175 |
| 접촉 중 집게 끝 간격 | 5.6 mm (큐브 폭 25 mm) |
| 접촉 중 큐브 중심–쐐기 거리 중앙값 | 17.3 mm. 쐐기 안 투영 0.5%, 그때도 평면에서 20 mm(> `CUBE_HALF`) |
| 종료 (clean) | 작업 영역 이탈 10, 바닥 10, 시간 10 |

정책은 처음부터 끝까지 그리퍼를 닫고 큐브 바깥을 누르거나 밀어 올린다. v21은 이것에 파지 점수를 주지 않지만, 0단계 `approach`가 닫은 집게로 큐브 옆에 붙어도 약 0.8이라 집게를 벌릴 이유가 없다. 판단표의 "그리퍼를 닫은 채 0단계" → 피드백 4다.

### v21-fit 변경

- 0단계: `fit_approach = approach × fit`, `fit = min(집게 끝 간격 / (2 × CUBE_HALF), 1)`. 간격은 MJCF `gripperframe`–`moving_fingertip` site 거리, 큐브 폭은 PDF 25 mm. 코드에 있던 `v20-fit`과 같은 식이다.
- v21 유지 보간의 `L_before`도 0단계이면 같은 `fit_approach` 점수에서 출발한다. 1단계 이후, 같은 샘플 파지 판정, Go-Explore 2단계 저장 조건(쐐기 확인)은 v21과 같다.
- 닫힌 한계(5.6 mm)는 `fit` 0.22, 0 rad(19.2 mm)는 0.77, 준비 자세 0.2 rad(35.1 mm)부터 1이다. 준비 자세 점수는 v21과 같고, 더 벌려도 오르지 않는다(v18의 과개방 방지).
- 닫힘 방향 투영 폭은 넣지 않았다. 지금 병목은 그리퍼를 아예 벌리지 않는 것이다.

### 제약·상수 확인

새 상수는 없다. `CUBE_HALF`(PDF), MJCF site 위치(매 step 계산), 기존 단계 구조만 쓴다. 그리퍼는 정책 출력이고 스크립트·사전 계산 자세·행동은 없다. 특권 교사 보상에만 쓴다.

### 테스트

`PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests`: 107개 통과. v21 보간·저장 테스트를 `v21`, `v21-fit` 둘 다로 돌리고, `fit`의 포화·닫힌 집게 점수·`L_before` 출발점을 확인한다.

### 실행 (i7 PC는 한 번에 하나)

```bash
git fetch && git checkout reward-v21-fit
PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests
mkdir -p outputs
# 3M (config 기본값), seed 20060, 50k마다 검증
PYTHONPATH=. nohup python -m pure_rl.train --obs-mode privileged --seed 20060 --run-name teacher_v21fit_s20060 --val-offset 50000 --eval-workers 2 > outputs/teacher_v21fit_s20060.log 2>&1 &
# 중간 진단은 체크포인트로: outputs/teacher_v21fit_s20060/checkpoints/sac_pick_place_<step>_steps.zip
PYTHONPATH=. python -m pure_rl.diagnose_grasp --policy outputs/teacher_v21fit_s20060/policy_final.zip --out outputs/diag_teacher_v21fit_s20060
```

- 실행 기록: i7-12700 PC(WSL)에서 `teacher_v21fit_s20060`(3M)을 2026-12-04에 시작했다. 앞서 시작한 300k pilot(`teacher_v21fit_pilot_s20060`)은 20k에서 멈췄다.

### 판단 기준 (v21 3M 실행의 같은 step과 비교: 300k에 첫 확인, 1M go/no-go, 3M 최종)

| 결과 | 다음 행동 |
|---|---|
| 1단계 진입(`max_stage` ≥ 1)과 감싼 파지가 나오고 lift > 0 | v21-fit 3M을 seed `20036`, `20048`에서도 재현 |
| 감싼 파지는 나오고 lift 0 | 진단의 파지 후 항목 → 피드백 3(높이 진행 항) |
| 그리퍼는 벌리는데 쐐기에 못 들어감 | 피드백 4의 닫힘 방향 투영 폭 |
| 여전히 닫은 채 0단계 | 접촉 중 그리퍼 각도부터 다시 진단 |


## 다음 실험 v21 — 같은 물리 샘플에서 판정한 파지 유지 (`reward-v21-same-sample`)

v21은 v20의 유지 보간에서 "양쪽 접촉"과 "큐브가 집게 사이"를 같은 물리 샘플에서 함께 확인한다. `pure_rl/config.yaml`의 기본 `reward_version`이 `v21`이다. v20은 같은 코드에서 대조군으로 함께 돌린다. 학습은 다른 PC에서 한다.

### 피드백 검토

아래 "논문과 공개 실험을 반영한 후속 추천"의 항목별 판단이다.

| 항목 | 판단 | 이유 |
|---|---|---|
| (1) 같은 샘플 기준 진단 | 반영 | `pure_rl/diagnose_grasp.py`를 새로 만들었다. 결과는 아래 "기존 정책 진단 결과"에 있다. |
| (2) 같은 샘플 기준 `f` | 반영 (v20 결과를 기다리지 않고 v21로) | v20은 접촉을 물리 샘플마다 세지만 쐐기 검사는 step 끝에서 한 번 한다. 그래서 25개 샘플 내내 양쪽 집게가 큐브 바깥을 누르다가 step 끝에 큐브가 쐐기 안에 들어오면 `f = 1`이 된다. 반대로 step 내내 쐐기 안에서 잡다가 마지막 샘플에서 빠지면 0이다. 고치는 비용은 substep마다 점–선분 검사 한 번이다. v20을 대조군으로 남겨 효과를 잰다. |
| (3) lift 실패 진단, `2 × CUBE_HALF`로 정규화한 높이 진행 | 진단 후 결정 | `diagnose_grasp`가 첫 감싼 파지 이후의 z 명령, IK·충돌 거부, 최대 손끝 높이, 최대 큐브 바닥 높이, 접촉이 끊긴 순서를 기록한다. pilot에서 감싼 파지는 나오는데 lift가 0일 때만 robosuite식 높이 항을 더한다. 지금은 넣지 않는다. |
| (4) `v20-fit`의 닫힘 방향 투영 큐브 폭 | 보류 | `v20-fit`은 이번 비교에 없다. v20·v21 pilot이 그리퍼를 닫은 채 0단계에 머물 때만 다시 본다. |

Meta-World+, ManiSkill3, robosuite, QT-Opt의 힘·각도 임계값과 스크립트는 가져오지 않는다.

### v21 변경

- `judge.observe_substep`: 양쪽 집게가 큐브에 닿고 **같은 샘플에서** 큐브가 집게 쐐기 안에 있을 때만 센다. `mj_step` 직후의 `data.xpos`·`site_xpos`와 접촉은 같은 적분 전 상태다. 새 `StepFacts`: `enclosed_grasp_substeps`, `enclosed_airborne_substeps`, `longest_enclosed_run`.
- 보상 (정식 lift 전, 양쪽 접촉): `f = enclosed_grasp_substeps / FRAME_SKIP`.

| `f` | 점수 | 단계 표시 |
|---|---|---|
| 0 | 접촉이 없을 때와 같다 | 0 또는 1 |
| `0 < f < 1` | `L = L_before + f(0.5 − L_before)` | 점수가 속한 구간(최대 1), 항 이름 `grasp_hold` |
| 1 | 2단계 수준 0.5 | 2 |

- `L_before`는 step 끝에 큐브가 집게 사이면 1단계 오므리기 점수, 아니면 0단계 양쪽 집게 접근 점수다. 정식 lift 이후는 바꾸지 않았다.
- Go-Explore 2단계 저장은 저장할 자세에서 양쪽 접촉에 더해 큐브가 쐐기 안에 있어야 한다.
- 형상 함수(`jaw_wedge`, `cube_between_jaws`, `side_face_distances`, `pair_distance`)를 `kinematics.py`로 옮기고 `reward.py`에서 다시 내보낸다. 수치는 같다.
- 새 info·지표: `step_end_enclosed`, `reached_same_sample_enclosed_grasp`, `fixed_jaw_contact`, `moving_jaw_contact`. 평가 요약에 `same_sample_enclosed_grasp_rate`를 더했고 학습 검증 `history.csv`에도 `clean_same_sample_enclosed_grasp_rate`, `latency_same_sample_enclosed_grasp_rate`로 남는다.
- `config.yaml`: `reward_version: v21`. `v20`, `v20-fit`, `v19`, `v18`도 계속 고를 수 있다.

### 제약·상수 확인

| 항목 | 내용 |
|---|---|
| 새 상수 | 없음 |
| `FRAME_SKIP` | 25 = 20 Hz 정책 × 500 Hz 물리 (수업 값) |
| 큐브 크기 | PDF 값 `CUBE_HALF` |
| 집게 형상 | MJCF `moving_jaw` body, TCP·손끝 site |
| 접촉 | MuJoCo 접촉 사실 |
| 단계 구간 `2 / N_STAGES` | 기존 단계 구조 |

- 힘·각도 임계값, 스크립트 동작은 없다. 그리퍼는 여전히 정책 출력이다. 정책 출력(EE 자세 + IK)은 그대로이고 residual RL도 없다.
- 모든 값은 매 step 시뮬레이터 상태에서 계산한다. 특권 교사 보상에만 쓰고 학생 57D 관측은 보지 않는다.

### 테스트

`PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests`: 104개 통과.

- 같은 샘플 세기: 접촉과 쐐기가 다른 샘플에서 성립하면 세지 않는다. 시험 시퀀스에서 양쪽 접촉 6, 감싼 파지 4, 공중 1, 최장 연속 2.
- v21 보간: 0 < 1 < 9 < 25 샘플 순서로 점수가 오르고 단계 표시가 구간과 맞는다. `f = 0`은 접촉 없음과 같다.
- 저장 자세에서 쐐기 조건이 없으면 2단계로 저장하지 않는다.
- `diagnose_grasp` 실행 확인.
- 스크립트 궤적 테스트는 v21의 `grasp_hold`를 확인한다. 기존 저장 테스트는 `v19`로 고정했다.

### 기존 정책 진단 결과

v16 수정판 1M 체크포인트, clean, DEV seed `100–109`.

| 항목 | 값 |
|---|---|
| 양쪽 집게 접촉 회차 | 80% |
| step 끝 감싼 파지 (v20 기준) | 0% |
| 같은 샘플 감싼 파지 (v21 기준) | 0% |
| lift | 0% |
| 두 규칙이 다른 step | 0 |
| 25/25 샘플 step | 0 |

이 정책의 "파지"는 닫은 집게로 큐브 바깥을 누르는 것이다. 두 규칙 모두 이것에 점수를 주지 않는다. v20·v21 방향이 맞다는 확인이다.

### 다른 PC에서 실행

```bash
git fetch && git checkout reward-v21-same-sample
PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests
mkdir -p outputs

# v21 (기본 설정): seed 20060, 300k, 50k마다 검증
PYTHONPATH=. nohup python -m pure_rl.train --obs-mode privileged --seed 20060 --run-name teacher_v21_pilot_s20060 --steps 300000 --val-offset 50000 > outputs/teacher_v21_pilot_s20060.log 2>&1 &

# v20 대조군: 같은 코드, reward_version만 v20
mkdir -p outputs && sed 's/^\(\s*reward_version:\).*/\1 v20/' pure_rl/config.yaml > outputs/config_v20.yaml
grep -n 'reward_version' outputs/config_v20.yaml   # "reward_version: v20" 한 줄이어야 한다
PYTHONPATH=. nohup python -m pure_rl.train --config outputs/config_v20.yaml --obs-mode privileged --seed 20060 --run-name teacher_v20ctl_pilot_s20060 --steps 300000 --val-offset 50000 --core-offset 12 > outputs/teacher_v20ctl_pilot_s20060.log 2>&1 &
```

- 고정 코어는 `(seed + rank + core-offset) mod 코어 수`다. 두 실행이 seed가 같으므로 한 PC에서 함께 돌리면 한쪽에 `--core-offset`(`n_envs` 이상, 예: 12)을 준다. 다른 PC에서 따로 돌리면 필요 없다. 자원 설정은 아래 "자원 맞추기"를 본다.
- 체크포인트는 `outputs/<실행 이름>/checkpoints/sac_pick_place_<step>_steps.zip`(50k마다), 마지막은 `outputs/<실행 이름>/policy_final.zip`이다.

각 실행이 끝나면(150k 체크포인트가 있으면 그때도) 같은 설정으로 진단한다. 기본은 DEV `100–129`, clean·latency다.

```bash
PYTHONPATH=. python -m pure_rl.diagnose_grasp --policy outputs/teacher_v21_pilot_s20060/policy_final.zip --out outputs/diag_teacher_v21_pilot_s20060
PYTHONPATH=. python -m pure_rl.diagnose_grasp --policy outputs/teacher_v20ctl_pilot_s20060/policy_final.zip --config outputs/config_v20.yaml --out outputs/diag_teacher_v20ctl_pilot_s20060
# 150k: --policy outputs/<실행 이름>/checkpoints/sac_pick_place_150000_steps.zip, --out outputs/diag_<실행 이름>_150k
```

결과는 `grasp_summary.json`(요약)과 `grasp_episodes.csv`(회차별)다.

### 판단 기준

300k에서 v21과 v20 대조군을 비교한다.

- 검증 `history.csv`: `same_sample_enclosed_grasp_rate`, `enclosed_grasp_rate`, `lift_rate` (clean·latency).
- 진단: `end_only_steps`(v20은 점수를 주고 v21은 주지 않는 step)와 `sample_only_steps`, `lift_rate`.

| 결과 | 다음 행동 |
|---|---|
| v21에 감싼 파지가 있고 `lift_rate > 0` | v21로 seed `20036`, `20048`, `20060`을 1M 이상 학습 |
| 둘 다 감싼 파지는 있고 lift 0 | 진단의 파지 후 항목을 본다(평균 z 명령 ≤ 0인지, IK·충돌 거부, 어느 집게가 먼저 큐브를 놓는지). 그다음 높이 진행 항(피드백 3)을 검토 |
| 둘 다 그리퍼를 닫은 채 0단계 | 피드백 4 (투영 폭 `fit`) |
| v20 ≥ v21이고 v20의 `end_only_steps`가 많음 | v20은 바깥을 누르다 쐐기 안에서 끝난 step에 점수를 받은 것이다. 실제 유지를 재는 것은 v21뿐이므로 v21을 택한다 |

### 보류 항목

- 정식 lift 전 높이 진행 항 (`2 × CUBE_HALF` 정규화): lift 실패 진단 후 결정.
- 닫힘 방향 투영 큐브 폭 `fit`: 0단계 정체가 확인될 때만.
- `v20-fit` 실험군: 이번 비교에서 제외.
- 공개 벤치마크의 힘·각도 임계값, 스크립트, 시연: 적용하지 않음.

## v20 — 정식 lift 전 파지 유지 보상 (`reward-v20-enclosed-hold`, PR #5 병합, 기록)

v20은 초안의 유지 보간에 "큐브가 집게 사이에 있을 때만 파지로 센다"는 조건을 더한 버전이다. 당시 `pure_rl/config.yaml`의 기본 `reward_version`이 `v20`이었다(지금은 v21이고, v20은 `reward_version: v20`으로 고르는 대조군이다). 학습은 이 서버가 아닌 다른 PC에서 한다.

### 30만 step 비교 결과 (2026-12-04)

학습 seed `20060`, 준비 자세 DEV seed `100–129`의 clean·latency 각 30회 기준이다. v18과 v19는 300k 학습을 완료했다. 세 버전 모두 최종 성공은 0회였다.

| 버전 | 양쪽 집게 접촉 clean / latency | 로봇–작업판 충돌 clean / latency | 정식 lift 합계 |
|---|---:|---:|---:|
| v16 수정판 `108b797` | 15/30 · 14/30 | 2/30 · 0/30 | 0/60 |
| v18 | 0/30 · 0/30 | 0/30 · 0/30 | 0/60 |
| v19 | 8/30 · 14/30 | 2/30 · 2/30 | 0/60 |

v18은 마지막 DEV에서도 1단계에 들어간 회차가 없었다. v19는 양쪽 집게 접촉을 유지한 채 잠깐 작업판에서 떨어진 회차가 4/60이었고 정식 lift로 이어지지 않았다. 다음 비교의 대조군은 같은 시점에 가장 많은 파지에 도달한 v16 수정판으로 잡는다. 원자료는 각 worktree의 `teacher_v16ph_s20060`, `teacher_v18_pilot_s20060`, `teacher_v19_pilot_s20060` 실행 폴더에 있는 `evaluations/history.csv`다.

### 초안만으로는 부족한 이유 (2026-12-04 진단)

v16 수정판 1M 정책(`teacher_v16ph_s20060` 최신 체크포인트)을 DEV `100–114` clean으로 다시 돌렸다.

| 항목 | 값 |
|---|---|
| 양쪽 집게 접촉이 있었던 회차 | 11/15 |
| 양쪽 집게 접촉 step 합계 | 140 |
| 그중 그리퍼가 닫힌 한계(−0.175 rad, 열린 한계 1.745)였던 step | 140/140 |
| 그중 큐브가 집게 사이에 있던 step(`reward.cube_between_jaws`) | 0/140 |
| 1단계 진입 | 없음 |

`grasp_rate`가 센 "파지"는 끝까지 닫은 집게로 큐브 바깥을 누른 것이다. 이 자세로는 들 수 없다. 초안의 유지 보간만 넣으면 이 누르기를 더 오래 유지할수록 보상이 오르므로 같은 꼼수를 강화한다. 앞선 v16 950k 추적에서도 그리퍼를 닫은 채 머무는 같은 양상이 있었다(접근 항 약 0.8).

### 변경할 보상

현재는 양쪽 집게가 물리 substep 한 번만 동시에 닿아도 해당 제어 step에 2단계 기본 점수 `0.5`를 받는다. 앞선 v16 재평가에서는 최초 양쪽 접촉 38회 중 17회가 그 제어 step의 끝에서 이미 끊겼다. 이번 실험은 순간 접촉과 같은 step 내에서 유지된 접촉을 보상에서 구분한다.

정식 lift 전에는 `f = both_jaw_substeps / FRAME_SKIP`를 계산한다. `L_before`는 현재 자세에 양쪽 접촉을 적용하기 전의 보상 점수다. 큐브가 집게 사이에 있으면 기존 오므리기 점수, 그 밖에서는 기존 접근 점수를 쓴다. 이 점수와 v16 수정판의 정식 lift 전 2단계 점수 `L_grasp = 2 / N_STAGES` 사이를 보간한다.

`L = L_before + f × (L_grasp − L_before)`

`f`는 기존 25개 물리 substep에서 센 접촉 비율이다. 과제의 거리·시간 조건, 제어 주기, 관절 제한, 종료 보상, 정식 lift와 PDF 성공 판정, 재시작 상태 저장 규칙은 기존 값을 사용한다. 정식 lift 이후에는 기존 운반·해제 보상을 적용한다.

### 구현 (`reward_version: v20`)

정식 lift 전에는 제어 step 끝 자세에서 큐브가 집게 사이에 있을 때만 해당 step의 양쪽 집게 접촉을 보간에 사용한다. 판정은 기존 집게 쐐기 검사다(MJCF 움직이는 집게 힌지, `gripperframe`·`moving_fingertip` site, PDF 큐브 절반 크기). `f`의 분자는 25개 물리 substep에서 양쪽이 동시에 닿은 횟수다. `L_before`는 1단계 점수(`closing`, `align`), `L_grasp = 2 / N_STAGES`다. step 끝에서 큐브가 집게 밖이면 보간하지 않는다.

| 상태 (정식 lift 전) | 점수 | 단계 표시 |
|---|---|---|
| 양쪽 접촉, 큐브가 집게 밖 | 0단계 접근 점수(가산 없음) | 0 |
| 큐브가 집게 사이, 양쪽 접촉 없음 (`f = 0`) | 1단계 점수 | 1 |
| 큐브가 집게 사이, `0 < f < 1` | `L_before + f(L_grasp − L_before)` | 1, 항 이름 `grasp_hold` |
| 큐브가 집게 사이, 25 substep 모두 접촉 (`f = 1`) | 2단계 수준 0.5 | 2 |

- 정식 lift 전에는 25개 substep 모두 양쪽 접촉이고 step 끝 자세에서 큐브가 쐐기 안에 있으면 2단계로 표시한다. Go-Explore는 저장할 자세에서도 양쪽 접촉을 재확인한다.
- 0단계는 v16 접근 항이다(v19와 같음). 정식 lift, 운반, 해제, PDF 성공 판정, 저장 시 파지 재확인은 바꾸지 않았다.
- v19의 공중 파지(airborne) 항은 쓰지 않는다. 대조군이 v16 수정판이기 때문이다.

### 두 번째 실험군 (`reward_version: v20-fit`, 선택)

v20에 0단계 점수 `approach × fit`을 더한다. `fit = min(집게 끝 간격 / 큐브 폭, 1)`이다. 간격은 `gripperframe`와 `moving_fingertip` site 사이 거리, 큐브 폭은 `2 × CUBE_HALF`(PDF 25 mm)다.

| 그리퍼 각도 | 집게 끝 간격 |
|---|---:|
| −0.175 rad (닫힌 한계) | 5.6 mm |
| 0 rad | 19.2 mm |
| 0.2 rad (준비 자세) | 35.1 mm |
| 1.745 rad (열린 한계) | 135.8 mm |

- v18은 접근 항에 그리퍼 전체 범위의 개방 비율을 곱했다. pilot은 1.75 rad까지 열었고 움직이는 집게가 바깥으로 돌아 `e_pair`가 100 mm 이상에 머물렀다. 300k 동안 1단계에 들어가지 못했다(250k 추적: 큐브에서 100–200 mm 위에 머묾, `open_approach` 0.4–0.5).
- `fit`은 큐브가 들어갈 만큼 벌어지면 더 오르지 않는다. 그래서 더 많이 열어도 얻는 것이 없다.
- 0단계도 바꾸므로 두 번째 실험군으로만 돌린다.

### 새 지표

- `enclosed_grasp_rate`: 같은 제어 step에서 양쪽 집게의 동시 접촉이 한 번 이상 있었고, step 끝 자세에서 큐브가 집게 사이에 있던 회차 비율. 평가 요약과 `history.csv`(`clean_enclosed_grasp_rate`, `latency_enclosed_grasp_rate`)에 남는다.
- `grasp_rate`는 기존 정의를 유지한다. 두 값을 같이 보면 바깥 누르기가 얼마나 되는지 알 수 있다.

### 제약 확인

- 제약은 `TERM_PROJECT.pdf`와 교수님 답변뿐이다.
- 정책은 여전히 EEF xyz + 손목 + 그리퍼를 출력하고(week11 구조) 그리퍼도 스스로 정한다. 스크립트·고전 제어, residual RL, 사전 계산 행동은 없다.
- 새 보상 항은 특권 교사 보상에서 MJCF 형상(site, 집게 힌지), PDF 큐브 크기, 시뮬레이터 접촉 substep만 쓴다. 학생 57D 관측에는 아무것도 더하지 않았다.
- 손으로 정한 상수는 없다. `FRAME_SKIP`, `N_STAGES`, `CUBE_HALF`는 week11·PDF·모델 값이다. week11 하이퍼파라미터, 20 Hz, PDF 제한도 그대로다.

### 테스트

테스트: 100개 통과

새 테스트는 다음을 확인한다.
- 큐브 밖 접촉은 접촉이 없을 때와 같은 점수다.
- 동시 접촉 0/1/25 substep 순서로 점수가 오르고, 0은 1단계 점수, 25는 2단계 수준이다.
- 보간식이 맞다.
- v19는 여전히 바깥 접촉에 점수를 준다.
- `v20-fit`의 `fit`은 큐브 폭에서 1로 멈춘다.

### 다른 PC에서 실행 (당시 v20 pilot 명령. 지금은 위 v21 절의 명령을 쓴다)

```bash
git clone -b reward-v20-enclosed-hold https://github.com/yyouseong/so101-pure-rl-10hz.git && cd so101-pure-rl-10hz
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
PYTHONPATH=. MUJOCO_GL=egl python -m pytest -q tests
mkdir -p outputs

# pilot: seed 20060, 300k, 50k마다 검증
PYTHONPATH=. nohup python -m pure_rl.train --obs-mode privileged --seed 20060 --run-name teacher_v20_pilot_s20060 --steps 300000 --val-offset 50000 > outputs/teacher_v20_pilot_s20060.log 2>&1 &
```

- 두 번째 실험군은 설정 파일을 복사해 `reward_version: v20-fit`으로 바꾸고 `--config <파일>`을 넘긴다. 실행 이름은 `teacher_v20fit_pilot_s20060`이다.
- `n_envs`와 `eval_workers`는 그 PC의 코어 수에 맞춘다(설정의 `training` 절, 또는 `--n-envs`).
- 대조군 v16 수정판의 300k 값은 위 표에 있으므로 다시 돌리지 않는다.

### 확인 순서와 판단 기준

1. 보상 검증에서 동일한 자세의 동시 접촉을 0개, 1개, 25개로 바꿔 점수가 순서대로 올라가는지 확인한다. 0개는 기존 접근·오므리기 점수와 같고, 25개는 기존 2단계 점수와 같아야 한다. 정식 lift·성공 판정도 기존 사례와 대조한다.
2. 학습 seed `20060`에서 기존 12개 env와 50k 검증 간격을 쓰고 300k에 v16 수정판과 비교한다. 준비 자세 DEV `100–129`의 clean·latency를 각각 보고하며, 양쪽 집게 접촉률, `both_jaw_substep_frac`, `lift_rate`, `robot_floor_rate`를 함께 기록한다. 공식 seed `0–9`는 최종 영상에 사용한다.
3. 정식 lift가 반복되고 작업판 접촉률이 대조군 수준이면 `20036`, `20048`에서도 재현성을 확인한다. 접촉 지속만 늘고 정식 lift가 계속 0이면, 저장된 정책의 파지 직후 상승 명령과 실제 큐브 높이, IK·충돌 거부 기록을 대조해 들어 올리기 시도와 파지 이탈을 구분한다.

**300k 판단 (같은 seed, DEV `100–129` clean·latency):**

| 순서 | 지표 |
|---|---|
| 1차 | `enclosed_grasp_rate`, 1단계 진입(`max_stage`) |
| 2차 | `both_jaw_substep_frac`, `lift_rate`, `robot_floor_rate` |

| 결과 | 다음 행동 |
|---|---|
| 감싼 파지가 clean·latency 모두 반복되고 `lift_rate > 0`, `robot_floor_rate`가 대조군 수준 | seed `20036`, `20048`에서 재현 확인 |
| 감싼 파지는 나오지만 lift가 0 | 위 3번 진단(상승 명령과 큐브 높이, IK·충돌 거부 기록) |
| 감싼 파지가 계속 0 | 아래의 동시성 진단에서 놓친 파지가 있는지 보고, 접근 실패가 주된 원인이면 `v20-fit`을 비교한다 |

### 논문과 공개 실험을 반영한 후속 추천 (2026-12-04)

v16 수정판 진단에서는 양쪽 접촉 140 step 모두 step 끝에서 큐브가 집게 밖에 있었다. v20은 이 경우의 유지 보상을 차단한다. 다만 v20은 접촉을 물리 substep마다 세고 쐐기 검사는 제어 step 끝에서 한 번 한다. 한 step 중 접촉과 쐐기 조건이 서로 다른 순간에 성립해도 `enclosed_grasp_rate`에 잡힐 수 있고, 도중에 함께 성립했지만 마지막에 풀린 사례는 빠질 수 있다. 다른 PC의 v20 pilot 결과는 이 문서 작성 시점에 확인하지 못했다.

| 논문·실험 | 공개 구현에서 실제로 한 일 |
|---|---|
| Meta-World+ PickPlace (MuJoCo) | V2 보상은 각 집게와 물체의 상대 위치를 이용해 감싼 정도를 계산하고, 감싸기 조건이 충족된 자세에서 닫는 행동에 가산점을 준다. 초기 물체 높이보다 올라간 뒤 배치 보상을 더 주는 분기도 있다. 벤치마크는 V1·V2를 구분해 평가한다. [논문](https://proceedings.neurips.cc/paper_files/paper/2025/hash/da295a7037612bb3bfc1334a6f8fc8bd-Abstract-Datasets_and_Benchmarks_Track.html) · [PickPlace 보상 코드](https://github.com/Farama-Foundation/Metaworld/blob/main/metaworld/envs/sawyer_pick_place_v3.py) |
| ManiSkill3 `PickCubeSO100-v1` (SAPIEN) | SO100의 고정·이동 집게 각각에 대해 물체 접촉력의 크기와 방향을 검사하고 두 조건이 모두 맞을 때 파지로 본다. 목표 거리 보상은 파지 중에만 준다. [논문](https://arxiv.org/abs/2410.00425) · [SO100 파지 코드](https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/agents/robots/so100/so_100.py) · [PickCube 보상 코드](https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/pick_cube.py) |
| robosuite PickPlace (MuJoCo) | 파지가 검출된 경우에만 물체와 목표 들어 올리기 높이의 차이로 lift 보상을 준다. 접근·파지·lift·목표 위 이동의 점수를 따로 계산한다. [논문](https://arxiv.org/abs/2009.12293) · [PickPlace 보상 코드](https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/environments/manipulation/pick_place.py) |
| QT-Opt (실물 로봇) | 물체를 든 채 정해진 높이 위에 도달했는지로 후보 성공을 판단하고, 물체를 떨어뜨린 뒤 영상의 배경 차분으로 실제로 들어 올렸는지 확인했다. [논문 §5·부록 D.4](https://proceedings.mlr.press/v87/kalashnikov18a.html) |

1. **v20 체크포인트에서 접촉과 감싸기의 동시성부터 확인한다.** 같은 MuJoCo 물리 샘플의 접촉과 자세로 `양쪽 접촉 ∧ 큐브 쐐기 안`을 세고, 그중 `큐브–작업판 접촉 없음`까지 만족한 횟수도 기록한다. `mj_step`의 접촉은 적분 전 샘플이므로 기구 자세도 그 시점에 맞춘다. 기존 `enclosed_grasp_rate`와 같은 샘플 기준의 회차 수를 나란히 보고, 판정이 다른 step, 최장 연속 유지 길이, 정식 lift까지 이어진 회차를 기록한다. 특히 `f = 1` 후보에서 도중에 쐐기를 벗어났는지, 실제 저장 자세가 양쪽 접촉을 다시 통과하는지 확인한다.
2. **불일치가 보상이나 저장 후보를 바꾸면 시간 판정만 바꿔 v20과 비교한다.** 기존 쐐기 형상을 그대로 쓰고, 정식 lift 전 유지 보간은 `f = (양쪽 접촉과 쐐기 조건을 동시에 만족한 substep 수) / FRAME_SKIP`로 계산한다. 유지 보상은 이 값으로 판정하고 정식 lift 전 2단계 저장 후보는 기존처럼 `f = 1`에서 만든 뒤 저장 자세에서 접촉과 감싸기를 확인한다. 검증에는 접촉과 감싸기가 엇갈리는 step, 그리고 도중에 감싼 파지가 생겼지만 끝에 풀리는 step을 포함한다. 동일한 seed `20060`과 300k, 준비 자세 DEV `100–129`의 clean·latency 각각에서 `양쪽 접촉 → 같은 샘플에서 감싼 파지 → 정식 lift`의 회차 수와 `robot_floor_rate`를 비교한다. 기존 버전의 체크포인트에도 같은 진단을 적용해 지표 정의가 같은 상태로 대조한다.
3. **감싼 파지가 재현되는데 lift가 0이면 상승 실패 원인을 먼저 확인한다.** 파지 직후 상승 명령, IK·충돌 거부, 실제 손끝 높이, 작업판 윗면 대비 자세를 반영한 큐브 최저점 높이, 양쪽 접촉이 끊긴 순서를 기록한다. 큐브가 들리기 시작하지만 진행이 끊기는 경우에는 robosuite처럼 파지가 성립하는 동안의 높이 진행을 별도 실험군으로 검토한다. 정규화가 필요하면 PDF 큐브 한 변 `2 × CUBE_HALF`를 물리적 스케일로 쓴다. v19에서 보였던 순간 이탈은 계속 진단 지표로 보고 정식 `lift_rate`로 개선을 판단한다.
4. **집게 사이에 들어가지 못하는 사례가 주된 병목이면 `v20-fit`을 별도로 비교한다.** 현재 `fit`의 site 사이 거리는 개구의 근사치이고 25 mm에서 포화된다. 기울어진 큐브나 비스듬한 접근에서 `fit = 1`인데도 진입하지 못하는 장면이 반복되면, 닫힘 방향에 투영한 큐브의 폭과 해당 깊이에서 MJCF 집게 충돌면 사이의 여유를 진단에 쓴다. 폭은 큐브 자세와 실제 반변에서 계산한다. 이 비교는 파지의 시간 판정 실험과 별도로 진행한다.

후속안에서 쓰는 값은 기존 `FRAME_SKIP`, PDF 큐브 크기, MJCF 형상과 접촉 사실에서 가져온다. 변경 범위는 교사 보상·진단과 교사용 상태 저장이다. 실험에서는 동일한 week11 제어·학습 설정과 학생 관측, 기존 lift 판정과 PDF의 해제·2초 유지·30초 제한을 사용한다. 공개 벤치마크의 힘·각도 임계값, 동작 스크립트나 시연은 적용 범위에서 제외한다. 공식 seed `0–9`는 최종 평가에 사용한다.

## v19 파지 후 들어 올리기 실험 (`reward-v19-lift`, 기록)

- 대조군은 v16 수정판(`108b797`)이다. 이 브랜치는 2단계에서 정식 lift 전 `lifted` 항 하나를 바꾼다. 각 정책 step에서 **두 집게가 동시에 큐브에 닿고 큐브가 작업판에서 떨어져 있던 물리 substep 수 / `FRAME_SKIP`**를 쓴다. 기존 2단계 평균을 적용하므로 정식 lift 이후 운반 점수와 PDF 판정은 기존 식을 사용한다.
- 근거는 v16 수정판의 lift 후보 2개를 DEV 100–109에서 clean·latency로 평가한 결과다. 40회에서 동시 접촉 substep 5,998개 중 작업판에서 떨어진 것은 161개였다. 잠깐 뜬 장면은 있었지만 정식 lift에 도달하지 못한 회차는 13회였다.
- v18(`37ba2e2`, 원격 `main`의 병합 `a92f31f`)은 v16 수정판의 0단계에서 접근 점수와 그리퍼 개방 비율을 곱한다. v18과 v19는 각각 별도 worktree에서 학습한다.
- 이 코드에서 실험을 재현할 때는 `pure_rl/config.yaml`의 `reward_version`으로 선택한다. 당시 기본값 `v19`는 v16 수정판의 접근 항과 부분 lift 보상을 사용한다(지금 기본값은 v21). `v18`은 개방을 반영한 접근 항과 기존 lift 보상을 사용한다. 별도 YAML 파일을 쓸 때는 학습과 평가 모두 `--config <파일>`을 전달한다. 선택한 버전은 `run_config.yaml`과 평가 메타데이터에 기록된다.

| 실행 | 코드 | 학습 seed | 확인할 값 |
|---|---|---|---|
| 기존 대조군 | `108b797` | 20036·20048·20060 | 100만 step에서 clean·latency 중 한쪽이라도 lift 10% 미만이면 중단하고 `policy_best_lift.zip`과 체크포인트를 보존 |
| `teacher_v18_pilot_s20060` | `reward-v18` | 20060 | 300k에 1단계 진입과 파지율 |
| `teacher_v19_pilot_s20060` | `reward-v19-lift` | 20060 | 300k에 부분 lift·정식 lift·바닥 접촉률 |

두 pilot은 각 worktree에서 `python -m pure_rl.train --obs-mode privileged --seed 20060 --run-name <실행명> --steps 300000 --val-offset 50000`으로 시작한다. 정책 step당 업데이트 비율과 env 수는 기본 설정을 쓴다. 300k 버퍼는 이 pilot 예산 내에서 데이터를 덮어쓰지 않는다. 서버에서 동시에 실행할 때는 env worker 배치에 맞춰 `--core-offset`을 각각 설정한다.

비교에는 DEV seed 100–129의 `history.csv`에서 동일한 `validation_target`을 사용한다. v19의 `airborne_grasp_rate`는 양쪽으로 잡은 채 잠깐이라도 작업판에서 떨어진 회차 비율이며, `peak_airborne_grasp_frac`는 각 회차에서 가장 길었던 step의 비율을 평균한 값이다. `lift_rate`는 기존 정식 lift 판정으로 비교한다. 공식 seed 0–9는 최종 영상에 사용한다.

## 보상 v17 (`reward-v17`, 5be4b8b, 기록)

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

## v16 판정·진단 수정판 (`v16-judge-diagnostics`, 기록. 판정·저장 재확인은 현재 코드에 남아 있음)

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
- **기존 실행 (128코어 서버, CPU만 사용, 당시 기록):** v13은 비교용으로만 돌렸고, v14(약 1.07M)와 v15(약 1.05M)는 lift 0%로 중단했다.
  - v13 교사 3개 `teacher_v13_s20000`, `_s20012`, `_s20024` (22:40 시작, 코드 `6aa22c5`). 200k에서 성공·lift 0%, 충돌 60–100%라 실패 양상이지만 비교용으로 계속 돌립니다.
  - v14 교사 3개 `teacher_v14_s20036`, `_s20048`, `_s20060` (23:30 시작, 코드 `6d5ebfe`, main checkout). env worker 코어가 v13(32–67)과 겹치지 않도록 seed를 36 뒤에서 시작했습니다(68–103).
  - v15 교사 3개 `teacher_v15_s20072`, `_s20084`, `_s20096` (12-04 00:20경 시작, `../so101-pure-rl-10hz-b7`, 브랜치 `b7-fixes` `8ad6150`, B7 적용). 코어 104–127, 0–11.
  - v16 교사 3개 `teacher_v16_s20036`, `_s20048`, `_s20060` (12-04 00:45경 시작, `../so101-pure-rl-10hz-b8`, 브랜치 `b8-pair-approach` `695cdf7`, B8 적용). v14와 같은 seed이고 `--core-offset -56`으로 코어 12–47을 씁니다.
  - 모두 50k step마다 DEV seed 100–129에서 clean·latency로 검증합니다(`--val-offset 50000`).
- **v14 300k 확인 완료.** DEV에서 세 교사 모두 lift와 성공이 0%였고, 모든 조건의 평균 최고 단계가 0이었습니다. seed 20036은 clean·latency 둘 다 충돌 0%였습니다. 당시에는 v14를 대조군으로 두고 B8(v16)을 비교했습니다.

## v14 보상 (기록, 당시 대조군)

현재 코드에는 v14·v16 버전이 없습니다. 단계 구조와 종료 보상은 v21도 같고, 0단계는 아래 v16 접근 항, 정식 lift 전 2단계 진입은 v21의 같은 샘플 감싼 파지로 바뀌었습니다(맨 위 v21 절).

매 스텝 `r = L + b`입니다. 기본 점수 `L`은 `(현재 단계 번호 + 그 단계 항의 평균) / 4`입니다. 현재 상태와 판정기 래치(`lifted`, `resting_inside`)로 단계를 정하므로 조건을 벗어나면 점수도 내려갑니다. 유효한 성공에는 `b = +100`, 장애물 충돌·작업 영역 이탈에는 `b = −100`을 적용합니다. 로봇의 작업판 접촉은 `L`만 받고 종료하며 검증에서는 충돌로 집계합니다. [B5](redesign_plan.md#b5-v14-보상-기록-공통-구조는-현재-v21도-같음)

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
git checkout reward-v21-same-sample     # PR #6 병합 후에는 main
python -m venv .venv && source .venv/bin/activate      # 또는 conda (Python 3.10+)
pip install -r requirements.txt pytest
MUJOCO_GL=egl PYTHONPATH=. python -m pytest -q tests
python -m pure_rl.inspect_environment                            # 기본 설정의 보상 버전 및 관측 확인
```
- `outputs/`는 git에 없습니다. MJCF 바이너리 캐시(`outputs/model_cache/`)는 첫 실행 때 자동으로 다시 만듭니다.
- 예전 체크포인트(v10–v20)는 옮기지 않아도 됩니다. 보상이 바뀌어 이어서 학습하지 않고, 새 버전은 처음부터 학습합니다.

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

### v14 대조군 재현 예시 (기록)

지금 이 명령은 기본 설정(v21)으로 학습합니다. v14 자체를 재현하려면 v14 코드(`6d5ebfe`)를 checkout해야 합니다. 명령 형식은 그대로 쓸 수 있습니다.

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
run=teacher_v21_pilot_s20060
grep Progress "outputs/$run.log" | tail -1
column -s, -t < "outputs/$run/evaluations/history.csv"
pgrep -af "[p]ure_rl.train.*--run-name $run" | head -1
```

### v16 비교 당시의 판단 기준 (기록)

아래는 v14 대 v16 비교 때의 기준입니다. 지금의 판단 기준은 맨 위 v21 절에 있습니다. 300k 진단·1M go/no-go·B9 순서는 지금도 같습니다.


- [B8 접근 보상](redesign_plan.md#b8-양쪽-집게-접근-보상-적용-v16-695cdf7)은 v16으로 구현했고, v14와 같은 seed `20036`, `20048`, `20060`에서 처음부터 학습하고 있습니다. 첫 비교에서 바꾸는 항은 0단계 접근 거리입니다.
- v16과 v14는 같은 seed끼리 같은 step에서 비교합니다. 300k에는 파지와 첫 lift, 1M과 최종에는 lift와 성공을 봅니다. 바닥 접촉(`robot_floor`) 비율과 `mean_both_jaw_substep_frac`도 함께 봅니다.
- v15(B7)는 B8을 포함하지 않는 별도 변형이고, v16도 B7을 포함하지 않습니다.
- **300k 진단**은 `history.csv`의 DEV 최고 단계·lift·충돌을 clean과 latency로 각각 확인합니다. `training.monitor.csv`를 볼 때는 `reset_stage=ready`와 방문 상태에서 시작한 기록을 구분합니다. 1단계는 집게 사이 진입, 2단계는 양쪽 접촉 또는 lift입니다. 2단계에서 잡기만 하고 아직 들지 않았다면 두 보상 항이 0이므로 기본 점수 `L`은 0.5입니다.
- **1M 판단**은 두 DEV 조건 중 하나라도 lift 10% 미만이면 `go_no_go.flag`를 보고 중단 여부를 결정합니다. 자동 조기 종료는 clean·latency 각 30회가 모두 성공할 때입니다.
- 준비 자세 DEV에서 lift가 반복되면 [B9 운반 항](redesign_plan.md#b9-들어-올림-이후를-포함한-권장-보상식-미적용)을 비교합니다. 목표에 놓기가 반복되면 같은 성공 판정에서 B9 해제 항을 별도로 비교합니다.

## 참고: i7-12700 PC(WSL 7.6 GB)에서의 실행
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
