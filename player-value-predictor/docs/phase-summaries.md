# Phase summaries (retrospective)

These summaries were written after the phases were completed and after PR #1 was
merged. They record what happened, not plans or promises of future work. The approved
blueprint remains [PLAN.md](../PLAN.md).

## Phase 0 — Data check (retrospective)

Inspected the frozen `dcaribou/transfermarkt-datasets` DuckDB revision
`e44f186d...`: valuations end 2026-06-12, the top-five-league scope is workable, and
the upstream CC0 1.0 licence was recorded with its local text. Raw data stayed out of
Git; findings live in `docs/data-findings.md` and the retained verification logs.

## Phase 1 — Training table (retrospective)

Built the filtered training table with a strict 365-day feature window, mapped
position groups and excluded snapshot columns. Shared `src/features.py` keeps training
and serving transforms aligned, and leakage fixtures cover same-day and future data.

## Phase 2 — Baselines and model (retrospective)

Implemented median, league/position median and previous-value baselines, then selected
a HistGradientBoosting model on early validation, refitted it and calibrated an 80%
nominal log1p range. Dense baselines were frozen before evaluation; final test rows
were loaded only after freezing, and results are reported honestly, including wider
ranges and mixed baseline comparisons in the model card.

## Phase 3 — API (retrospective)

Shipped FastAPI readiness, predict, search and per-player estimate endpoints with
strict pydantic validation, historical-lookup semantics, per-peer rate limiting and a
daily LLM-call cap. Serving defaults to the checksummed `artifacts/release/` bundle.

## Phase 4 — Explanations (retrospective)

Added grounded what-if factors, a facts object with pre-formatted numbers, a number
check, and deterministic fallback wording. All automated faithfulness checks are
mocked; the live Groq review was deferred by user decision (ADR-0003).

## Phase 5 — Ship (retrospective)

Packaged the slim Docker image (src + release artifacts only), GitHub Actions CI with
in-image smoke test, and a Render free-tier Blueprint. Actual Render service creation
and the public health check still need account access (see `docs/deployment.md`).

## Phase 6 — Buffer and review (retrospective)

Reviewed the merged PR, fixed the top findings (serving default, stale test count,
incomplete bundle hashing, proxy rate limiting), then closed remaining documentation
findings: glossaries, ADRs, tracker issues, and these summaries.
