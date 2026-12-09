# Plan

The original five-line plan, from `PROMPT.md`:

1. Generate ~5,000 seeded synthetic transfers, seasons 2015-2025, with a hidden
   pricing formula and a few zero-fee loans/free transfers.
2. Build pre-transfer features and a `log1p(fee_eur)` target; drop unpaid rows.
3. Split by time (fit <= 2021, 2022 for early stopping, test 2023+) and fit the
   market-value baseline, linear regression and LightGBM.
4. Score MAE on the log and EUR scales, report feature importance and the ten
   worst errors, with a noise floor the models must not beat.
5. Run everything from `main.py` and write `reports/results.md`.

The Streamlit dashboard (seven synthetic pages) and the real-player stack
(Kaggle valuations plus football-data.org tables, crests and trophies) came
later as extensions. They reuse the same pipeline, theme and metric formatters.
