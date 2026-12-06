# C-MAPSS RUL Prediction with Calibrated Uncertainty

[English](README.md) · [한국어](README.ko.md)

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

Method, tables and reproduction steps는 [English README](README.md#details)에 있습니다.

구현에는 Claude Code를 활용했습니다.
