"""Conformal 실험 요약과 README 그림 2장.

실행: python scripts/conformal_analysis.py
  → results/conformal/summary.json
  → results/figures/conformal_bin_coverage.png  (RUL 구간별 coverage, α=0.1)
  → results/figures/conformal_engine.png        (FD001 test 엔진 하나의 예측 궤적과 90% 구간)
  → results/figures/conformal_decision.png      (정비 판단: 예측값 기준 vs 90% 구간 하한 기준, FD001)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cmapss.config import load_config

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = {("HistGB", "split"): ("#2a78d6", "HistGB · split (fixed width)"),
          ("HistGB", "normalized"): ("#eb6834", "HistGB · normalized"),
          ("LSTM", "mc_dropout"): ("#1baf7a", "LSTM · MC Dropout (no calibration)")}


def summarize(runs):
    out = {}
    for (subset, model, method, alpha), g in runs.groupby(["subset", "model", "method", "alpha"]):
        bins = pd.DataFrame([b for bs in g.bins for b in bs]).groupby("bin", sort=False).mean(numeric_only=True)
        row = {"coverage_mean": g.coverage.mean(), "coverage_min": g.coverage.min(),
               "coverage_max": g.coverage.max(), "coverage_raw_mean": g.coverage_raw.mean(),
               "width_mean": g.width.mean(), "rmse_mean": g.rmse.mean(), "n_cal": int(g.n_cal.iloc[0]),
               "n_test": int(g.n_test.iloc[0]), "theory_sd": g.theory.iloc[0]["sd"],
               "bins": {b: {k: round(float(v), 3) for k, v in r.items()} for b, r in bins.iterrows()}}
        if g.redraw.notna().all():
            row["redraw_sd_mean"] = float(np.mean([r["sd"] for r in g.redraw]))
            row["redraw_range"] = [float(min(r["min"] for r in g.redraw)), float(max(r["max"] for r in g.redraw))]
        out.setdefault(subset, {}).setdefault(f"{model}|{method}|{alpha}", {
            k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot_bins(summary, out):
    subsets = list(summary)
    fig, axes = plt.subplots(1, len(subsets), figsize=(3.1 * len(subsets), 3.8), facecolor=SURFACE, sharey=True)
    for ax, subset in zip(np.atleast_1d(axes), subsets):
        style(ax)
        bins = list(summary[subset]["HistGB|split|0.1"]["bins"])
        x = np.arange(len(bins))
        for k, ((model, method), (color, label)) in enumerate(SERIES.items()):
            b = summary[subset][f"{model}|{method}|0.1"]["bins"]
            cov = [b[n]["coverage"] for n in bins]
            se = [b[n]["se"] for n in bins]
            ax.bar(x + (k - 1) * 0.27, cov, 0.25, color=color, label=label, edgecolor=SURFACE, linewidth=2)
            ax.errorbar(x + (k - 1) * 0.27, cov, yerr=se, fmt="none", ecolor=MUTED, elinewidth=1, capsize=0)
        ax.axhline(0.9, color=INK, lw=1, ls="--")
        n = [round(summary[subset]["HistGB|split|0.1"]["bins"][b]["n"]) for b in bins]
        names = {"-30": "RUL <30", "30-80": "30–80", "80-": "≥80"}
        ax.set_xticks(x, [f"{names[b]}\n(n={m})" for b, m in zip(bins, n)], color=MUTED, fontsize=8)
        ax.set_title(subset, loc="left", color=INK, fontsize=10)
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("coverage of 90% interval (mean of 5 seeds)", color=MUTED)
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               fontsize=9, labelcolor=INK)
    fig.suptitle("Where do 90% intervals cover? dashed = target 0.9, whisker = ±1 SE from test size",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out, dpi=160, facecolor=SURFACE)


def plot_engine(keep, out, subset="FD001"):
    unit, cyc = keep[f"{subset}|traj|unit"], keep[f"{subset}|traj|cycle"]
    pred, sig, q = keep[f"{subset}|traj|pred"], keep[f"{subset}|traj|sig"], keep[f"{subset}|traj|q"][0]
    last, y_raw = keep[f"{subset}|traj|last_cycle"], keep[f"{subset}|y_raw"]
    units = np.unique(unit)
    # 관측이 길고 마지막 RUL이 작은 엔진: 열화가 보이는 구간 전체가 그림에 들어간다
    cand = [i for i in range(len(units)) if y_raw[i] < 30]
    i = max(cand, key=lambda j: last[j])
    m = unit == units[i]
    t = cyc[m]
    truth = np.minimum(y_raw[i] + last[i] - t, 125)
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    style(ax)
    lo, hi = np.maximum(pred[m] - q * sig[m], 0), pred[m] + q * sig[m]
    ax.fill_between(t, lo, hi, color="#2a78d6", alpha=0.18, lw=0, label="90% normalized conformal interval")
    ax.plot(t, pred[m], color="#2a78d6", lw=2, label="HistGB prediction")
    ax.plot(t, truth, color=INK, lw=1.5, ls="--", label="true RUL (capped at 125)")
    ax.set_xlabel("cycle", color=MUTED)
    ax.set_ylabel("RUL (cycles)", color=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    ax.set_title(f"{subset} test engine {int(units[i])}: interval narrows as failure approaches "
                 f"(last observed RUL {int(y_raw[i])})", loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    return int(units[i])


def decision_counts(keep, subset, horizon=20, level=0):
    """'horizon cycle 안에 고장 날 엔진을 연다'를 예측값으로 판단할 때와 구간 하한으로 판단할 때."""
    pred, sig, y = keep[f"{subset}|HistGB|pred"], keep[f"{subset}|HistGB|sig"], keep[f"{subset}|y_raw"]
    lo, hi = np.maximum(pred - keep[f"{subset}|traj|q"][level] * sig, 0), pred + keep[f"{subset}|traj|q"][level] * sig
    need, by_pred, by_low = y < horizon, pred < horizon, lo < horizon
    return {"pred": pred, "lo": lo, "hi": hi, "y": y, "need": need, "by_pred": by_pred, "by_low": by_low,
            "n_need": int(need.sum()), "miss_pred": int((need & ~by_pred).sum()), "miss_low": int((need & ~by_low).sum()),
            "extra_pred": int((~need & by_pred).sum()), "extra_low": int((~need & by_low).sum())}


def plot_decision(keep, out, subset="FD001", horizon=20):
    c = decision_counts(keep, subset, horizon)
    colors = {"both open": "#0ca30c", "only the interval opens": "#d03b3b", "neither opens": "#7a1d1d",
              "fine, opened anyway": "#fab219", "fine, left alone": "#b9b8b3"}
    names = list(colors)
    cat = np.select([c["need"] & c["by_pred"], c["need"] & c["by_low"], c["need"], c["by_low"]], names[:4], names[4])
    order = np.argsort(c["y"], kind="stable")
    zone = np.flatnonzero(cat[order] != names[4])
    order = order[: zone.max() + 1 + 8]
    fig, ax = plt.subplots(figsize=(9, 4.4), facecolor=SURFACE)
    style(ax)
    x = np.arange(len(order))
    for name, color in colors.items():
        m = cat[order] == name
        if m.any():
            ax.vlines(x[m], c["lo"][order][m], c["hi"][order][m], color=color, lw=4, label=name, capstyle="round")
    ax.scatter(x, c["pred"][order], s=14, color="#2a78d6", zorder=3, label="prediction")
    ax.scatter(x, c["y"][order], s=40, color=INK, marker="_", lw=1.6, zorder=4, label="true RUL")
    ax.axhline(horizon, color=MUTED, lw=1, ls="--")
    ax.text(0, horizon + 3, f"open if below {horizon}", color=MUTED, fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel(f"{subset} test engines, most urgent first ({len(c['y']) - len(order)} more on the right: fine, left alone)",
                  color=MUTED)
    ax.set_ylabel("RUL (cycles)", color=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, ncol=4, loc="upper left")
    ax.set_title(f"Open the engine if it may fail within {horizon} cycles.\nTrusting the prediction misses "
                 f"{c['miss_pred']} of {c['n_need']} failures; the 90% lower bound misses {c['miss_low']}, "
                 f"at {c['extra_low'] - c['extra_pred']} more openings ({c['extra_pred']} → {c['extra_low']}).",
                 loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)


def main():
    d = load_config()["paths"]["results_dir"]
    runs = pd.read_json(d / "conformal" / "runs.jsonl", lines=True)
    summary = summarize(runs)
    (d / "conformal" / "summary.json").write_text(json.dumps(summary, indent=1))
    keep = np.load(d / "conformal" / "seed0_test.npz")
    plot_bins(summary, d / "figures" / "conformal_bin_coverage.png")
    engine = plot_engine(keep, d / "figures" / "conformal_engine.png")
    plot_decision(keep, d / "figures" / "conformal_decision.png")
    for subset in summary:
        c = decision_counts(keep, subset)
        print(subset, {k: v for k, v in c.items() if isinstance(v, int)})
    print("saved; engine", engine)


if __name__ == "__main__":
    main()
