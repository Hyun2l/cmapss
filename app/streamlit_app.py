"""C-MAPSS RUL 데모: test 엔진 하나를 고르면 예측 궤적과 conformal 예측 구간을 보여준다.

실행: streamlit run app/streamlit_app.py
예측은 scripts/conformal_experiment.py가 미리 계산한 seed 0 결과(results/conformal/seed0_test.npz)를 읽는다.
앱에서는 모델을 학습하거나 불러오지 않으므로 numpy·pandas·streamlit만 있으면 된다.
"""
import base64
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


STATUS = [  # (구간 하한이 이 값 미만이면, 이름, 색): 보수적으로 "최악이면 몇 cycle 남았나"로 판단
    (20, "Maintenance due", "#d03b3b"),
    (60, "Watch", "#fab219"),
    (np.inf, "Healthy", "#0ca30c"),
]


def img(svg, width, alt):
    """st.html은 <svg> 태그를 걸러내므로 data URI 이미지로 넣는다 (SVG 안의 CSS 애니메이션은 그대로 동작)."""
    data = base64.b64encode(svg.encode()).decode()
    w = width if isinstance(width, str) else f"{width}px"
    return f'<img src="data:image/svg+xml;base64,{data}" alt="{alt}" style="width:{w};display:block">'


def status_of(lower):
    return next((name, color) for limit, name, color in STATUS if lower < limit)


def _polar_path(edges):
    """(r, 각도°) 점 목록을 중심 (120,120), 위쪽이 0°인 SVG 경로로."""
    pts = [(120 + r * np.sin(np.radians(a)), 120 - r * np.cos(np.radians(a))) for r, a in edges]
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)


_T = np.linspace(0, 1, 10)
# 넓은 시위(wide-chord) 팬 블레이드 하나: 앞전·뒷전이 끝으로 갈수록 회전 방향으로 휘어진다
BLADE = _polar_path([(27 + 72 * t, -8 + 14 * t ** 1.2) for t in _T]
                    + [(27 + 72 * t, 7 + 15 * t ** 0.8) for t in _T[::-1]]) + "Z"
# 스피너의 흰 나선: 실제 엔진에서 정비사가 회전 여부를 보는 표시
SWIRL = _polar_path([(3 + 22 * t, 400 * t) for t in np.linspace(0, 1, 30)])


def engine_svg(pred, lower, name, color, ink):
    """정면에서 본 터보팬 엔진. 팬 회전 속도는 예측 RUL에 비례하고(고장이 가까울수록 느림),
    RUL<30이면 회전이 고르지 않다. 빠르게 돌수록 블레이드가 흐려진다. 상태는 구간 하한으로 정한다."""
    # 블레이드 20장(간격 18°): 한 프레임에 9° 이상 돌면 거꾸로 도는 것처럼 보이므로 1회전 ≥ 1초
    period = float(np.clip(1.1 * CAP / max(pred, 5.0), 1.0, 12.0))
    blur = 0.4 * float(np.clip((3.0 - period) / 2.0, 0, 1))
    keyframes = ("0%{transform:rotate(0)}35%{transform:rotate(140deg)}50%{transform:rotate(160deg)}"
                 "100%{transform:rotate(360deg)}") if pred < 30 else "to{transform:rotate(360deg)}"
    blades = "".join(f'<path d="{BLADE}" transform="rotate({i * 18} 120 120)"/>' for i in range(20))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240">
<defs>
 <linearGradient id="nac" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#fbfbfc"/><stop offset=".55" stop-color="#cfd3d8"/><stop offset="1" stop-color="#8d9298"/></linearGradient>
 <radialGradient id="intake" cx=".5" cy=".5" r=".5">
  <stop offset=".25" stop-color="#2a2e34"/><stop offset="1" stop-color="#0b0c0e"/></radialGradient>
 <linearGradient id="ti" x1="0" y1="0" x2="1" y2="0">
  <stop offset="0" stop-color="#4f555d"/><stop offset=".45" stop-color="#d3d9df"/>
  <stop offset=".7" stop-color="#99a0a8"/><stop offset="1" stop-color="#454a51"/></linearGradient>
 <radialGradient id="spin" cx=".38" cy=".32" r=".75">
  <stop offset="0" stop-color="#6a7079"/><stop offset=".45" stop-color="#262a30"/><stop offset="1" stop-color="#0c0d0f"/></radialGradient>
 <radialGradient id="light" cx=".35" cy=".28" r=".7">
  <stop offset="0" stop-color="#fff" stop-opacity=".22"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>
 <radialGradient id="rim" cx=".5" cy=".5" r=".5">
  <stop offset=".72" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".6"/></radialGradient>
 <linearGradient id="hood" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#000" stop-opacity=".55"/><stop offset=".4" stop-color="#000" stop-opacity="0"/></linearGradient>
</defs>
<style>@keyframes fanspin{{{keyframes}}}
.fan{{transform-origin:120px 120px;animation:fanspin {period:.2f}s linear infinite}}
@media (prefers-reduced-motion: reduce){{.fan{{animation:none}}}}</style>
<circle cx="120" cy="120" r="116" fill="url(#nac)" stroke="#6e737a" stroke-width="1"/>
<circle cx="120" cy="120" r="104" fill="none" stroke="#fff" stroke-opacity=".7" stroke-width="2"/>
<circle cx="120" cy="120" r="100" fill="url(#intake)"/>
<g class="fan">
 <g fill="url(#ti)" stroke="#202328" stroke-width=".7">{blades}</g>
 <circle cx="120" cy="120" r="28" fill="url(#spin)"/>
 <path d="{SWIRL}" fill="none" stroke="#f4f4f2" stroke-width="2.6" stroke-linecap="round"/>
</g>
<circle cx="120" cy="120" r="64" fill="none" stroke="#9aa1a9" stroke-opacity="{blur:.2f}" stroke-width="70"/>
<circle cx="120" cy="120" r="100" fill="url(#light)"/>
<circle cx="120" cy="120" r="100" fill="url(#rim)"/>
<circle cx="120" cy="120" r="100" fill="url(#hood)"/>
<ellipse cx="112" cy="110" rx="9" ry="5" fill="#fff" fill-opacity=".18" transform="rotate(-30 112 110)"/>
<circle cx="120" cy="120" r="100.5" fill="none" stroke="#000" stroke-opacity=".5" stroke-width="2"/>
</svg>"""
    return f"""
<div style="display:flex;align-items:center;gap:20px">
  {img(svg, 190, f"Turbofan engine front view, status {name}, predicted RUL {pred:.0f} cycles")}
  <div>
    <div style="font-size:0.85rem;opacity:.7">Status (from interval lower bound)</div>
    <div style="font-size:1.3rem;font-weight:600;white-space:nowrap"><span style="color:{color}">&#9679;</span> {name}</div>
    <div style="font-size:0.85rem;opacity:.7">fan speed &#8733; predicted RUL ({period:.1f} s per turn)</div>
  </div>
</div>"""


def interval_svg(pred, lower, upper, truth, level, ink):
    """0–max 축 위에 구간(띠), 예측(세로선), 정답(삼각형)."""
    top = max(150.0, upper, truth) * 1.05
    x = lambda v: 10 + 380 * v / top
    ticks = "".join(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="44" y2="48" stroke="currentColor" stroke-opacity=".4"/>'
                    f'<text x="{x(t):.1f}" y="60" font-size="10" text-anchor="middle" fill="currentColor" '
                    f'fill-opacity=".6">{t}</text>' for t in range(0, int(top) + 1, 25))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 64" font-family="Source Sans Pro, Helvetica, Arial, sans-serif">
  <line x1="10" x2="390" y1="44" y2="44" stroke="currentColor" stroke-opacity=".3"/>
  {ticks}
  <rect x="{x(lower):.1f}" y="22" width="{x(upper) - x(lower):.1f}" height="16" rx="4" fill="#2a78d6" fill-opacity=".22"/>
  <line x1="{x(pred):.1f}" x2="{x(pred):.1f}" y1="18" y2="42" stroke="#2a78d6" stroke-width="3" stroke-linecap="round"/>
  <path d="M{x(truth) - 5:.1f} 8 L{x(truth) + 5:.1f} 8 L{x(truth):.1f} 17Z" fill="currentColor"/>
  <text x="{x(truth):.1f}" y="6" font-size="10" text-anchor="middle" fill="currentColor">true</text>
</svg>""".replace("currentColor", ink)
    return f"""{img(svg, "100%", f"{level} interval {lower:.0f} to {upper:.0f}, prediction {pred:.0f}, true {truth:.0f}")}
<div style="font-size:0.8rem;opacity:.7">RUL (cycles) at the last observed cycle: shaded = {level} interval,
blue line = prediction, triangle = true RUL (capped at 125)</div>"""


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
    name, color = status_of(end["lower"])
    ink = "#f0efec" if st.context.theme.type == "dark" else "#0b0b0b"     # 이미지 안에서는 테마 글자색을 못 물려받음
    left, right = st.columns([2, 3])
    with left:
        st.html(engine_svg(end["prediction"], end["lower"], name, color, ink))
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted RUL", f"{end['prediction']:.0f}")
        m2.metric(f"{level} interval", f"{end['lower']:.0f} – {end['upper']:.0f}")
        m3.metric("True RUL", f"{min(y_raw, CAP):.0f}", "inside interval" if covered else "outside interval",
                  delta_color="normal" if covered else "inverse")
        st.html(interval_svg(end["prediction"], end["lower"], end["upper"], min(y_raw, CAP), level, ink))
    st.altair_chart(chart(df), use_container_width=True)

    a = 0.1 if level == "90%" else 0.2
    rows = summary[subset][f"HistGB|normalized|{a}"]
    st.caption(
        f"{subset}: over {rows['n_test']} test engines and 5 calibration draws, this interval covered "
        f"{100 * rows['coverage_mean']:.0f}% on average (target {level}). The guarantee is an average over "
        f"calibration draws; with {rows['n_cal']} calibration engines a single draw can land a few points either side. "
        "Status reads the interval conservatively: maintenance is due when the lower bound is under 20 cycles, "
        "watch under 60 (illustrative thresholds, not an airline policy). "
        "Earlier cycles have no ground truth in the dataset; the dashed line extrapolates the final label backwards "
        "and caps it at 125, the same convention used in training.")


if __name__ == "__main__":
    main()
