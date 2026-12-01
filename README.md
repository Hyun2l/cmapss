# C-MAPSS RUL Prediction with Calibrated Uncertainty

NASA C-MAPSS turbofan 데이터로 RUL(Remaining Useful Life)을 예측한 개인 프로젝트입니다.

**Live demo: [cmapss-rul.streamlit.app](https://cmapss-rul.streamlit.app)**

[![Live demo: which engines should be opened?](results/figures/demo.png)](https://cmapss-rul.streamlit.app)

"20 cycle 내 fail 가능 시 inspection" 기준으로 보면 point prediction은 13대 중 3대를 놓치고, conformal lower bound는 놓치지 않습니다 (false alarm 1 → 17).

![MC Dropout 90% interval coverage vs conformal](results/figures/hero_coverage.png)

MC Dropout 90% interval의 실제 coverage는 39–52%였고, 같은 모델에 split conformal을 적용해 92–97%로 맞췄습니다.

![Best vs runner-up RMSE difference, 95% CI](results/figures/test_resolution.png)

Test set이 엔진 100대라 RMSE 차이 ~1 미만은 noise와 구분되지 않습니다. 1·2등 모델 차이는 대부분 이 범위 안입니다.

**Limitations:** simulation data이며, SOTA 대비 RMSE가 약 1 높습니다.

---

## Details

### Conformal prediction

Calibration 엔진의 residual quantile로 interval 폭을 정합니다. 모델 가정 없이 calibration/test exchangeability만 필요하고, coverage 보장은 calibration draw에 대한 평균입니다.

<details>
<summary>Method · results by subset · limitations</summary>

**Setup**
- Train 엔진을 engine 단위로 train 60% / val 15% / calibration 25%로 나눴습니다 (calibration: FD001·FD003 25대, FD002·FD004 62–65대).
- Calibration score는 test와 같은 방식으로, 엔진마다 임의 시점에서 자른 마지막 window 하나로 계산합니다 (`protocol.truncated_windows`). 모든 sliding window를 쓰면 수명 초반이 과대 대표되고 같은 엔진 score끼리 correlated라 exchangeability가 깨집니다.
- Split: score $|y-\hat y|$의 $\lceil (n+1)(1-\alpha)\rceil$번째 값 $q$로 $\hat y \pm q$.
- Normalized: score를 $|y-\hat y|/\hat\sigma$로 바꿔 $\hat y \pm q\hat\sigma$. $\hat\sigma$는 HistGB에서는 val residual을 학습한 별도 HistGB, LSTM에서는 MC Dropout std입니다.

**90% interval, seed 5개 평균 (coverage / width)**

| | HistGB split | HistGB normalized | LSTM normalized | LSTM MC Dropout |
|---|---|---|---|---|
| FD001 | 0.90 / 46 | 0.92 / 72 | 0.94 / 58 | 0.50 / 15 |
| FD002 | 0.94 / 55 | 0.93 / 57 | 0.95 / 59 | 0.41 / 11 |
| FD003 | 0.93 / 56 | 0.94 / 69 | 0.97 / 74 | 0.52 / 16 |
| FD004 | 0.89 / 55 | 0.89 / 64 | 0.92 / 61 | 0.39 / 12 |

![Coverage by RUL range](results/figures/conformal_bin_coverage.png)

**Findings**
- MC Dropout std는 scale은 틀렸지만 ranking 정보는 있습니다. Normalized conformal의 $\hat\sigma$로 쓰면 coverage가 0.92–0.97로 돌아옵니다.
- 사전 가설과 반대로, 고장 직전(RUL<30)은 under-cover가 아니라 over-cover였습니다. Fixed-width interval이 평균 오차에 맞춰져 있어서 RUL<30은 0.99–1.00, 30–80은 0.79(FD001)입니다.
- Normalized는 구간별 coverage를 0.88–0.95로 고르게 맞추고, RUL<30 width를 줄입니다 (FD001 41 → 28). 대신 수명 중반 width가 늘어 전체 평균 width는 커집니다.

**Limitations**
- Coverage 보장은 calibration draw에 대한 평균입니다. Calibration 엔진 25대 기준 이론 SD는 5.1%p이고, cut 지점만 500번 다시 뽑아도 SD 2.2–5.1%p로 흔들렸습니다.
- 보장은 calibration에 쓴 label 기준입니다. Cap(125) 없는 raw RUL 기준으로는 FD002·FD004 coverage가 0.72–0.84로 떨어집니다.
- Cut 비율 분포 U(0.2, 0.97)는 NASA test set을 자른 방식을 추정한 값입니다. Test coverage가 목표 근처라는 점이 실측 근거이고, 증명은 아닙니다.

![FD001 engine 49 trajectory with 90% interval](results/figures/conformal_engine.png)

정답은 마지막 cycle에만 있어 이전 구간의 true RUL은 역산 후 125로 cap한 값입니다. Interval 경계가 들쭉날쭉한 것은 $\hat\sigma$를 smoothing하지 않았기 때문입니다.

Reproduce: `python scripts/conformal_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 5` → `python scripts/conformal_analysis.py`

</details>

<details>
<summary>Maintenance decision · all subsets</summary>

"20 cycle 내 fail 가능 시 inspection" 규칙을 point prediction 기준과 90% lower bound 기준으로 비교했습니다 (seed 0).

| | Fail within 20 | Missed (pred → lower) | False alarm (pred → lower) |
|---|---|---|---|
| FD001 | 13 | 3 → 0 | 1 → 17 |
| FD002 | 53 | 4 → 0 | 3 → 21 |
| FD003 | 13 | 1 → 0 | 0 → 33 |
| FD004 | 40 | 10 → 0 | 0 → 37 |

- Calibration 1회 결과라 다른 draw에서는 lower bound 기준도 miss가 생길 수 있습니다.
- 20 cycle은 예시 기준이며 실제 정비 규정이 아닙니다.
- [Demo](https://cmapss-rul.streamlit.app)에서 dataset, 기준(10–50 cycle), interval(90/80%)을 바꿔 볼 수 있습니다. 저장된 seed 0 결과만 읽어 torch 없이 실행됩니다.

</details>

### Test set resolution

FD001–FD004 × seed 10 × 모델 5개를 같은 protocol로 돌려, test 1·2등 RMSE 차이의 95% CI를 delta method와 bootstrap으로 계산했습니다. Seed std로는 이 불확실성이 2–3배 작게 잡힙니다.

<details>
<summary>Tables · pre-registered decision rule</summary>

**Protocol:** sensor 14개, window 30, RUL cap 125, 운전조건별 MinMax (train 엔진에서만 fit), engine 단위 split. 모델은 Ridge, RandomForest, HistGB, LSTM, 1D-CNN입니다.

| | Test 엔진 | 1·2등 차이 | 95% CI half-width | CI가 0 포함 | Half-width 0.5에 필요한 엔진 |
|---|---|---|---|---|---|
| FD001 | 100 | 0.29 | 1.07 | 10/10 | 448 |
| FD002 | 259 | 0.32 | 1.02 | 10/10 | 1030 |
| FD003 | 100 | 0.37 | 1.53 | 10/10 | 994 |
| FD004 | 248 | 0.48 | 0.94 | 9/10 | 887 |

- 1·2등 차이의 seed std는 0.2–0.3이지만, test sample에서 오는 SE는 0.5–0.8입니다. Seed를 바꿔도 test 엔진은 고정이기 때문입니다.
- 1등 모델은 subset마다 다릅니다. FD004(운전조건 6개, fault mode 2개)에서만 sequence model(LSTM)이 일관되게 앞섭니다.

**Pre-registered rule.** 판정 기준은 실험 전에 `scripts/judgement_analysis.py`에 고정했습니다.
- A: 1·2등 CI half-width 중앙값 ≥ 1.0
- B: test처럼 자른 val이 model selection regret을 2 SE 이상 줄임
- 2개 이상 subset에서 A 또는 B가 성립하면 논문화

| | 모델 4개 (사전 등록) | 모델 5개 (1D-CNN 추가) |
|---|---|---|
| A | 4/4 | 3/4 |
| B | 0/4 | 1/4 |

규칙상 GO였지만 threshold 바로 위였고, 모델 하나를 추가하자 두 기준이 모두 바뀌어 논문화는 보류했습니다.

Reproduce: `python scripts/judgement_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 10` → `python scripts/judgement_analysis.py` → `python scripts/delta_check.py`

</details>

<details>
<summary>Delta method derivation · sanity checks</summary>

엔진 $i$의 squared error를 $a_i, b_i$, $R_a=\sqrt{\bar a}$라 두고 $\sqrt u-\sqrt v$를 1차 근사하면

$$\mathrm{SE}(\text{RMSE}_a-\text{RMSE}_b)\approx\frac{1}{\sqrt n}\,\mathrm{sd}\!\left(\frac{a_i}{2R_a}-\frac{b_i}{2R_b}\right)$$

오차가 정규분포(std $\sigma$, 두 모델 오차 correlation $\rho$)라면

$$\mathrm{SE}\approx\sigma\sqrt{\frac{1-\rho^2}{n}}$$

RMSE는 squared error의 함수라 $\rho$가 아니라 $\rho^2$가 들어갑니다. Half-width는 $\sigma$에 비례하고, $\sqrt n$에 반비례하며, 두 모델이 비슷하게 틀릴수록($\rho$↑) 작아집니다. 같은 FD003에서도 RF vs HistGB($\rho\approx0.88$)는 1.51, RF vs 1D-CNN($\rho\approx0.67$)은 3.18입니다.

**Checks**
- Delta vs bootstrap half-width: 1.06/1.00/1.58/0.95 vs 1.07/1.02/1.53/0.94 (FD001–004).
- 정규 근사는 11–18% 작게 나옵니다. RUL 오차의 kurtosis가 4.4–5.0이라 tail이 두껍기 때문이며, 필요 엔진 수는 실측 delta 값에서 역산했습니다.
- $1/\sqrt n$ scaling: out-of-fold 예측에서 n대를 4,000번 resampling한 결과, log-log slope −0.43 ~ −0.47 (이론 −0.5)이었습니다 (`scripts/n_scaling.py`).
- 구현은 `src/cmapss/protocol.py`, 테스트는 `tests/test_protocol.py`에 있습니다.

</details>

<details>
<summary>What didn't work</summary>

val ranking이 test와 어긋나는 원인을 window 분포 차이로 보고, val도 test처럼 잘라서 평가해 봤습니다 (`protocol.truncated_windows`). Regret은 FD002·FD003에서 줄고 FD001·FD004에서 늘었고, 2 SE를 넘은 것은 FD003 하나였습니다. 후보 모델들이 test resolution 안에서 비슷하면 어떤 validation 방식으로도 차이가 드러나지 않습니다.

</details>

### Model comparison (FD001)

| Model | Test RMSE |
|---|---|
| Mean baseline | 40.58 |
| RandomForest (window stats, 42 features) | **12.65** |
| LSTM (raw sequence) | 13.72 |

LSTM은 seed 5개 모두 val에서는 앞서고 test에서는 뒤집니다.

<details>
<summary>Full table · seeds · MC Dropout · error by RUL range</summary>

Test는 엔진 100대의 마지막 window 1개씩이고, capped는 정답도 125로 cap한 값입니다 (seed 42).

| Model | Val RMSE | Test RMSE (capped) | Test RMSE (raw) | PHM score |
|---|---|---|---|---|
| Ridge | 18.34 | 17.73 | 19.03 | 605 |
| RandomForest | 12.28 | **12.65** | **13.90** | **260** |
| LSTM | **11.72** | 13.72 | 14.97 | 346 |
| LSTM + MC Dropout | — | 13.64 | 14.91 | 341 |

**Seed 5개:** RandomForest 12.64 ± 0.12, LSTM 13.80 ± 0.48 (test).

- FD001은 운전조건과 fault mode가 하나씩이라, slope feature를 넣은 tree model로 충분합니다. val(모든 window)과 test(마지막 window)의 RUL 분포 차이도 순위가 뒤집히는 원인입니다.
- MC Dropout 80% interval의 실제 coverage는 39%입니다. Epistemic uncertainty만 반영해 overconfident하지만, std와 절대오차의 correlation은 0.30입니다.
- LSTM은 RUL 0–50에서 RMSE 4.11로 가장 정확하고, 열화가 시작되는 50–100 구간(19.75)이 가장 어렵습니다.

</details>

<details>
<summary>Pitfall: LSTM outputs a constant (target scale)</summary>

Raw RUL(평균 ~81)을 그대로 target으로 쓰면 LSTM이 입력과 무관한 상수를 출력했습니다 (prediction std 0). 초기 출력은 0 근처인데 Adam은 step당 약 lr만큼만 움직여 81까지 가는 데 수천 step이 걸리고, 그동안 hidden state가 saturate됩니다.

| 설정 (8 epoch) | Val RMSE | Pred std |
|---|---|---|
| Raw target | 63.48 | 0.00 |
| Raw target + output bias를 평균으로 초기화 | 21.20 | 25.8 |
| Target / 125 (채택) | **13.10** | 40.8 |

Bias 초기화만으로도 학습되는 것으로 원인이 output scale임을 확인했습니다. 재현: `python scripts/diag_target_scaling.py`

</details>

## Development

설계와 검증은 직접 했고, 구현은 Claude의 도움을 받았습니다.

## Reproduce

<details>
<summary>Setup · structure · workflow</summary>

#### Setup

```bash
conda create -n cmapss python=3.11 -y
conda activate cmapss
pip install -r requirements.txt   # = pip install -e ".[dev]"
pip install -e ".[dl]"            # LSTM / MC Dropout 실험을 돌릴 때만
```

`src/cmapss`가 editable install되어 notebook과 test에서 `from cmapss... import ...`로 쓸 수 있습니다. Jupyter kernel은 `cmapss` env를 선택하면 됩니다.

#### Project structure

```
configs/config.yaml      # 데이터셋, 경로, 전처리 하이퍼파라미터 (단일 진실 공급원)
data/raw/                # 원본 CMAPSS txt (git 추적)
data/interim/            # RUL 라벨링된 DataFrame (생성물, git 제외)
data/processed/          # 모델 입력 배열 .npy (생성물, git 제외)
notebooks/
  01_EDA.ipynb
  02_preprocessing.ipynb # interim/processed 생성
  03_baseline_models.ipynb
src/cmapss/
  config.py              # load_config(), raw_files()
  data.py                # 컬럼 정의, 로더
  features.py            # 죽은 센서, RUL 라벨, split, 스케일링, 윈도우
  models.py              # 베이스라인 모델 (Ridge, RandomForest, HistGB)
  lstm.py                # LSTM + MC Dropout 불확실성 추정, 시퀀스 모델 공용 학습 루프
  cnn.py                 # 1D-CNN (시간축 합성곱 + flatten)
  protocol.py            # 검증 프로토콜, paired bootstrap, delta method 구간
  conformal.py           # split·normalized conformal 구간, coverage 분포, 구간별 coverage
  evaluate.py            # RMSE, PHM score, naive baseline, coverage
  viz.py                 # 시각화
scripts/
  run_experiment.py      # 베이스라인 vs LSTM vs MC Dropout 비교 → results/experiment_results.json
  seed_stability.py      # RF vs LSTM을 seed 5개로 반복 (결과가 우연인지 확인)
  diag_target_scaling.py # LSTM 학습 실패(상수 출력) 진단
  judgement_experiment.py, judgement_analysis.py  # FD001–FD004 × seed 10 → results/judgement/
  delta_check.py         # delta method 반폭 vs bootstrap 검산
  plot_resolution.py     # README 그림 → results/figures/
  n_scaling.py           # test 엔진 수에 따른 delta SE 축소 실측
  conformal_experiment.py, conformal_analysis.py  # conformal 구간 → results/conformal/, 그림
app/
  streamlit_app.py       # 데모: 예측값 vs 구간 하한으로 정비 판단 비교 + 엔진별 궤적 (미리 계산한 결과만 읽음)
  requirements.txt       # 데모 배포용 최소 의존성 (torch 없음)
results/                 # 실험 결과 JSON
tests/                   # pytest
```

#### Workflow

1. `notebooks/02_preprocessing.ipynb` 실행 → `data/interim`, `data/processed` 생성
2. `notebooks/03_baseline_models.ipynb` 실행 → 베이스라인 성능 확인
3. `python scripts/run_experiment.py` → 베이스라인 + LSTM + MC Dropout 비교
4. `python scripts/seed_stability.py` → RF vs LSTM seed 5개 반복
5. `python scripts/conformal_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 5` → `python scripts/conformal_analysis.py` → conformal 구간 결과와 그림
6. 데모: `pip install -r app/requirements.txt` 후 `streamlit run app/streamlit_app.py`
7. 테스트: `pytest`

</details>

<details>
<summary>Sensor descriptions</summary>

| Column | Symbol | Description |
|---|---|---|
| sensor_1 | T2 | Fan inlet temperature (팬 입구 온도) |
| sensor_2 | T24 | LPC outlet temperature (저압압축기 출구 온도) |
| sensor_3 | T30 | HPC outlet temperature (고압압축기 출구 온도) |
| sensor_4 | T50 | LPT outlet temperature (저압터빈 출구 온도) |
| sensor_5 | P2 | Fan inlet pressure (팬 입구 압력) |
| sensor_6 | P15 | Bypass-duct pressure (바이패스 덕트 압력) |
| sensor_7 | P30 | HPC outlet pressure (고압압축기 출구 압력) |
| sensor_8 | Nf | Physical fan speed (팬 물리적 회전속도) |
| sensor_9 | Nc | Physical core speed (코어 물리적 회전속도) |
| sensor_10 | epr | Engine pressure ratio (엔진 압력비) |
| sensor_11 | Ps30 | HPC outlet static pressure (고압압축기 출구 정압) |
| sensor_12 | phi | Fuel flow / Ps30 (연료유량 대 정압비) |
| sensor_13 | NRf | Corrected fan speed (보정 팬속도) |
| sensor_14 | NRc | Corrected core speed (보정 코어속도) |
| sensor_15 | BPR | Bypass ratio (바이패스비) |
| sensor_16 | farB | Burner fuel-air ratio (연소기 연료-공기비) |
| sensor_17 | htBleed | Bleed enthalpy (블리드 엔탈피) |
| sensor_18 | Nf_dmd | Demanded fan speed (요구/설정 팬속도) |
| sensor_19 | PCNfR_dmd | Demanded corrected fan speed (요구/설정 보정 팬속도) |
| sensor_20 | W31 | HPT coolant bleed (고압터빈 냉각공기 블리드) |
| sensor_21 | W32 | LPT coolant bleed (저압터빈 냉각공기 블리드) |

</details>
