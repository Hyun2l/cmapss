"""Conformal 예측 구간: coverage 보장이 test에서도 성립하는가, RUL 구간별로 고르게 덮는가.

실행:
  python scripts/conformal_experiment.py --subsets FD001 --seeds 1 --quick   # 동작 확인
  python scripts/conformal_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 5

각 (서브셋, seed)마다 train 엔진을 엔진 단위로 학습 60% / 검증 15% / calibration 25%로 나눈다.
  - 학습: HistGB와 LSTM (판정 실험과 같은 전처리: 센서 14개, 윈도우 30, RUL cap 125)
  - 검증: LSTM early stopping, HistGB 오차 모델(|잔차|를 예측) 학습
  - calibration: test와 같은 방식으로 엔진마다 임의 지점에서 잘라 마지막 윈도우 하나 → 점수
    (모든 슬라이딩 윈도우를 쓰면 초기 수명 구간이 과대 대표되고 같은 엔진의 점수끼리 상관이 있어
     test 점과 교환 가능하지 않다)
방법: split(고정 폭), normalized(HistGB: 오차 모델, LSTM: MC Dropout 표준편차), MC Dropout 정규 근사.
자르는 지점을 다시 뽑아(엔진당 하나, 500회) calibration만 바꿨을 때 test coverage가 얼마나 흔들리는지도 잰다.
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from cmapss.config import load_config
from cmapss.conformal import binned_coverage, conformal_quantile, coverage_spread
from cmapss.data import FD001_DEAD_SENSORS, SENSOR_COLS, load_data, load_rul_labels
from cmapss.features import (add_rul_column, apply_regime_scaler, create_sequences,
                             create_test_sequences, fit_regime_scaler)
from cmapss.lstm import mc_dropout_predict, predict, train_lstm
from cmapss.models import sequences_to_tabular, train_hist_gb
from cmapss.protocol import rmse_np, truncated_windows

FEATURES = [c for c in SENSOR_COLS if c not in FD001_DEAD_SENSORS]
ALPHAS = (0.1, 0.2)
Z = {0.1: 1.6449, 0.2: 1.2816}          # MC Dropout 정규 근사 구간
N_CUTS, N_REDRAWS, SIGMA_FLOOR = 20, 500, 1.0


def split3(units, seed, val=0.15, cal=0.25):
    u = np.random.default_rng(seed).permutation(units)
    n_cal, n_val = round(len(u) * cal), round(len(u) * val)
    return set(u[n_cal + n_val:]), set(u[n_cal:n_cal + n_val]), set(u[:n_cal])


def all_test_windows(df, window):
    """test 엔진마다 모든 시점의 마지막 윈도우 (궤적 그림용). 앞이 모자라면 첫 행 반복."""
    X, units, cycles = [], [], []
    for unit, g in df.groupby("unit"):
        data = g.sort_values("cycle")[FEATURES].to_numpy()
        for end in range(1, len(data) + 1):
            w = data[max(0, end - window):end]
            if len(w) < window:
                w = np.vstack([np.repeat(w[:1], window - len(w), axis=0), w])
            X.append(w); units.append(unit); cycles.append(end)
    return np.array(X), np.array(units), np.array(cycles)


def interval_rows(name, y_cap, y_raw, pred, lo, hi, alpha, extra=None):
    lo = np.maximum(lo, 0.0)                         # RUL ≥ 0: coverage는 그대로, 폭만 줄어든다
    return {"method": name, "alpha": alpha,
            "coverage": float(np.mean((y_cap >= lo) & (y_cap <= hi))),
            "coverage_raw": float(np.mean((y_raw >= lo) & (y_raw <= hi))),
            "width": float(np.mean(hi - lo)), "rmse": rmse_np(y_cap, pred),
            "bins": binned_coverage(y_cap, lo, hi), **(extra or {})}


def redraw_coverage(cal_scores, test_scores, alpha, rng):
    """cal_scores: (엔진 수, N_CUTS). 엔진마다 자른 지점 하나를 다시 뽑아 test coverage 분포."""
    n = cal_scores.shape[0]
    covs = []
    for _ in range(N_REDRAWS):
        q = conformal_quantile(cal_scores[np.arange(n), rng.integers(0, N_CUTS, n)], alpha)
        covs.append(np.mean(test_scores <= q))
    return {"mean": float(np.mean(covs)), "sd": float(np.std(covs)),
            "min": float(np.min(covs)), "max": float(np.max(covs))}


def run_one(subset, seed, cfg, quick, keep):
    raw = cfg["paths"]["raw_dir"]
    cap, window = cfg["preprocess"]["rul_cap"], cfg["preprocess"]["window_size"]
    train = add_rul_column(load_data(raw / f"train_{subset}.txt"), cap)
    test = load_data(raw / f"test_{subset}.txt")
    y_raw = load_rul_labels(raw / f"RUL_{subset}.txt").astype(float)
    y_cap = np.minimum(y_raw, cap)

    tr_u, va_u, ca_u = split3(train["unit"].unique(), seed)
    tr, va, ca = (train[train["unit"].isin(s)] for s in (tr_u, va_u, ca_u))
    scalers = fit_regime_scaler(tr, FEATURES)
    tr_s, va_s, ca_s, te_s = (apply_regime_scaler(d, scalers, FEATURES) for d in (tr, va, ca, test))

    rng = np.random.default_rng(1000 + seed)
    X_tr, y_tr, _ = create_sequences(tr_s, FEATURES, window)
    X_va, y_va, _ = create_sequences(va_s, FEATURES, window)
    X_vt, y_vt, _ = truncated_windows(va_s, FEATURES, window, n_per_engine=N_CUTS, rng=rng)
    X_ct, y_ct, _ = truncated_windows(ca_s, FEATURES, window, n_per_engine=N_CUTS, rng=rng)
    X_te, _ = create_test_sequences(te_s, FEATURES, window)
    n_cal = len(ca_u)
    tab = {k: sequences_to_tabular(x) for k, x in (("tr", X_tr), ("vt", X_vt), ("ct", X_ct), ("te", X_te))}

    # ---- HistGB + 오차 모델 ----
    hgb = train_hist_gb(tab["tr"], y_tr, seed=seed)
    p = {k: hgb.predict(tab[k]) for k in ("vt", "ct", "te")}
    err = HistGradientBoostingRegressor(random_state=seed, max_iter=200)
    err.fit(tab["vt"], np.abs(y_vt - p["vt"]))
    sig = {k: np.maximum(err.predict(tab[k]), SIGMA_FLOOR) for k in ("ct", "te")}
    models = {"HistGB": {"pred_ct": p["ct"], "pred_te": p["te"], "sig_ct": sig["ct"], "sig_te": sig["te"]}}

    # ---- LSTM + MC Dropout ----
    net, info = train_lstm(X_tr, y_tr, X_va, y_va, seed=seed, y_scale=float(cap), verbose=False,
                           **({"max_epochs": 6, "patience": 2} if quick else {}))
    mc_ct, sd_ct, _ = mc_dropout_predict(net, X_ct, n_samples=50, seed=seed)
    mc_te, sd_te, _ = mc_dropout_predict(net, X_te, n_samples=50, seed=seed)
    models["LSTM"] = {"pred_ct": predict(net, X_ct), "pred_te": predict(net, X_te),
                      "sig_ct": np.maximum(sd_ct, 1e-3), "sig_te": np.maximum(sd_te, 1e-3),
                      "mc_mean_te": mc_te, "mc_sd_te": sd_te}

    first = np.arange(n_cal) * N_CUTS                    # 엔진마다 첫 번째 자른 지점 = 기본 calibration
    records = []
    for mname, m in models.items():
        r_ct = np.abs(y_ct - m["pred_ct"])
        r_te = np.abs(y_cap - m["pred_te"])
        for alpha in ALPHAS:
            base = {"subset": subset, "seed": seed, "model": mname, "n_cal": n_cal,
                    "n_test": len(y_cap), "theory": coverage_spread(n_cal, alpha)}
            q = conformal_quantile(r_ct[first], alpha)
            records.append({**base, **interval_rows("split", y_cap, y_raw, m["pred_te"],
                                                    m["pred_te"] - q, m["pred_te"] + q, alpha,
                {"q": q, "redraw": redraw_coverage(r_ct.reshape(n_cal, N_CUTS), r_te, alpha,
                                                   np.random.default_rng(seed))})})
            s_ct, s_te = r_ct / m["sig_ct"], r_te / m["sig_te"]
            qn = conformal_quantile(s_ct[first], alpha)
            records.append({**base, **interval_rows("normalized", y_cap, y_raw, m["pred_te"],
                                                    m["pred_te"] - qn * m["sig_te"],
                                                    m["pred_te"] + qn * m["sig_te"], alpha,
                {"q": qn, "redraw": redraw_coverage(s_ct.reshape(n_cal, N_CUTS), s_te, alpha,
                                                    np.random.default_rng(seed))})})
            if mname == "LSTM":
                lo, hi = m["mc_mean_te"] - Z[alpha] * m["mc_sd_te"], m["mc_mean_te"] + Z[alpha] * m["mc_sd_te"]
                records.append({**base, **interval_rows("mc_dropout", y_cap, y_raw, m["mc_mean_te"],
                                                        lo, hi, alpha)})

    if seed == 0:                                         # 그림·데모용: seed 0의 test 예측과 HistGB 궤적
        q_h = {a: conformal_quantile((np.abs(y_ct - models["HistGB"]["pred_ct"]) / sig["ct"])[first], a)
               for a in ALPHAS}
        X_all, u_all, c_all = all_test_windows(te_s, window)
        t_all = sequences_to_tabular(X_all)
        keep[f"{subset}|y_cap"], keep[f"{subset}|y_raw"] = y_cap, y_raw
        for mname, m in models.items():
            keep[f"{subset}|{mname}|pred"], keep[f"{subset}|{mname}|sig"] = m["pred_te"], m["sig_te"]
        keep[f"{subset}|traj|unit"], keep[f"{subset}|traj|cycle"] = u_all, c_all
        keep[f"{subset}|traj|pred"] = hgb.predict(t_all)
        keep[f"{subset}|traj|sig"] = np.maximum(err.predict(t_all), SIGMA_FLOOR)
        keep[f"{subset}|traj|q"] = np.array([q_h[a] for a in ALPHAS])
        last = test.groupby("unit")["cycle"].max().sort_index().to_numpy()
        keep[f"{subset}|traj|last_cycle"] = last
    return records, info["epochs_run"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD001"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="짧은 LSTM 학습으로 동작 확인")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = load_config()
    out = cfg["paths"]["results_dir"] / ("conformal_quick" if args.quick else "conformal")
    out.mkdir(parents=True, exist_ok=True)
    keep = {}
    with open(out / "runs.jsonl", "w") as f:
        for subset in args.subsets:
            for seed in range(args.seeds):
                t0 = time.time()
                records, epochs = run_one(subset, seed, cfg, args.quick, keep)
                for r in records:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{subset} seed {seed} done ({time.time() - t0:.0f}s, LSTM {epochs} epochs)", flush=True)
    np.savez_compressed(out / "seed0_test.npz", **keep)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
