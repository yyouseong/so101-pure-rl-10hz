# 다음 학습 실행 안내

학습 실행 메모입니다. 설계 전체는 `docs/redesign_plan.md`를 봅니다.

맨 위 절부터 최근 실험입니다(hs5, hs4, hs3(3M 결과·진단 포함), hs2, hs1, v21-fit-align, v21-fit, v21 순). 그 아래 절(v20, v19, v17, v16, 이전 실행)은 당시 기록이며, "현재"·"기본값"·"학습 중" 같은 표현은 그때 기준입니다. 지금 기본 보상은 `pure_rl/config.yaml`의 `reward_version: v21-fit-align`이고, 설정에 보상 버전이 없을 때 쓰는 `reward.py`의 `REWARD_VERSION`은 v21입니다. hs1은 `pure_rl/config_hs1.yaml`, hs2는 `pure_rl/config_hs2.yaml`, hs3는 `pure_rl/config_hs3.yaml`, hs4는 `pure_rl/config_hs4.yaml`, hs5는 `pure_rl/config_hs5.yaml`로 씁니다. 학습은 CPU로만 합니다.

> **학습 길이 (사용자 결정, 2026-12-04):** 앞으로 모든 교사 학습은 3M step(`config.yaml`의 `training.total_timesteps: 3000000`, `--steps` 생략)까지 진행한다. 300k pilot은 따로 돌리지 않는다. 아래 예전 절의 `--steps 300000` 명령과 "300k 판단"은 기록으로만 남긴다. 300k 등 중간 시점의 비교는 50k마다 남는 검증 기록(`history.csv`)과 체크포인트로 한다.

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
