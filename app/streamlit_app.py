"""C-MAPSS RUL 데모: test 엔진 하나를 고르면 예측 궤적과 conformal 예측 구간을 보여준다.

실행: streamlit run app/streamlit_app.py
예측은 scripts/conformal_experiment.py가 미리 계산한 seed 0 결과(results/conformal/seed0_test.npz)를 읽는다.
앱에서는 모델을 학습하거나 불러오지 않으므로 numpy·pandas·streamlit만 있으면 된다.
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "conformal"
CAP = 125
LEVELS = {"90%": 0, "80%": 1}           # seed0_test.npz의 q 순서 = α (0.1, 0.2)


@st.cache_data
def load():
    keep = dict(np.load(RESULTS / "seed0_test.npz"))
    summary = json.loads((RESULTS / "summary.json").read_text())
    return keep, summary


def engine_frame(keep, subset, engine, level):
    unit = keep[f"{subset}|traj|unit"]
    m = unit == engine
    i = int(np.searchsorted(np.unique(unit), engine))
    q = keep[f"{subset}|traj|q"][LEVELS[level]]
    pred, sig, cycle = keep[f"{subset}|traj|pred"][m], keep[f"{subset}|traj|sig"][m], keep[f"{subset}|traj|cycle"][m]
    last, y_raw = int(keep[f"{subset}|traj|last_cycle"][i]), float(keep[f"{subset}|y_raw"][i])
    return pd.DataFrame({"cycle": cycle, "prediction": pred, "lower": np.maximum(pred - q * sig, 0),
                         "upper": pred + q * sig,
                         "true RUL (capped)": np.minimum(y_raw + last - cycle, CAP)}), y_raw


def chart(df):
    base = alt.Chart(df).encode(x=alt.X("cycle:Q", title="cycle"))
    band = base.mark_area(opacity=0.2, color="#2a78d6").encode(
        y=alt.Y("lower:Q", title="RUL (cycles)"), y2="upper:Q")
    pred = base.mark_line(color="#2a78d6", strokeWidth=2).encode(y="prediction:Q")
    truth = base.mark_line(color="#52514e", strokeDash=[5, 4], strokeWidth=1.5).encode(y="true RUL (capped):Q")
    hover = base.mark_rule(opacity=0).encode(
        tooltip=[alt.Tooltip("cycle:Q"), alt.Tooltip("prediction:Q", format=".1f"),
                 alt.Tooltip("lower:Q", format=".1f"), alt.Tooltip("upper:Q", format=".1f"),
                 alt.Tooltip("true RUL (capped):Q", format=".0f")])
    return (band + pred + truth + hover).properties(height=360)


def main():
    st.set_page_config(page_title="C-MAPSS RUL with guarantees", layout="wide")
    keep, summary = load()
    s = summary["FD001"]["HistGB|normalized|0.1"]
    st.title("Turbofan engine remaining useful life, with calibrated intervals")
    st.markdown(
        f"- **Problem:** from 14 sensor readings of a NASA C-MAPSS turbofan engine, predict how many cycles remain before failure.\n"
        f"- **Model:** gradient-boosted trees on 30-cycle window statistics, plus a normalized split-conformal interval "
        f"calibrated on held-out engines cut the same way as the test set.\n"
        f"- **Result (FD001, 5 seeds):** test RMSE {s['rmse_mean']:.1f} cycles; the 90% interval covered "
        f"{100 * s['coverage_mean']:.0f}% of {s['n_test']} test engines (range {100 * s['coverage_min']:.0f}–"
        f"{100 * s['coverage_max']:.0f}%).")

    c1, c2, c3 = st.columns(3)
    subset = c1.selectbox("Dataset", ["FD001", "FD002", "FD003", "FD004"])
    engines = np.unique(keep[f"{subset}|traj|unit"]).astype(int)
    engine = c2.selectbox("Test engine", engines)
    level = c3.radio("Interval", list(LEVELS), horizontal=True)

    df, y_raw = engine_frame(keep, subset, engine, level)
    end = df.iloc[-1]
    covered = end["lower"] <= min(y_raw, CAP) <= end["upper"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted RUL at last observed cycle", f"{end['prediction']:.0f}")
    m2.metric(f"{level} interval", f"{end['lower']:.0f} – {end['upper']:.0f}")
    m3.metric("True RUL (capped at 125)", f"{min(y_raw, CAP):.0f}", "inside interval" if covered else "outside interval",
              delta_color="normal" if covered else "inverse")
    st.altair_chart(chart(df), use_container_width=True)

    a = 0.1 if level == "90%" else 0.2
    rows = summary[subset][f"HistGB|normalized|{a}"]
    st.caption(
        f"{subset}: over {rows['n_test']} test engines and 5 calibration draws, this interval covered "
        f"{100 * rows['coverage_mean']:.0f}% on average (target {level}). The guarantee is an average over "
        f"calibration draws; with {rows['n_cal']} calibration engines a single draw can land a few points either side. "
        "Earlier cycles have no ground truth in the dataset; the dashed line extrapolates the final label backwards "
        "and caps it at 125, the same convention used in training.")


if __name__ == "__main__":
    main()
