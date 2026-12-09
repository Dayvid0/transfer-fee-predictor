# Production-readiness plan

Goal: take the live player-value API (and decide the fate of the Streamlit
dashboard) from "working demo" to a maintainable public service.

Current state (verified 2026-12-09): API live on Render free tier
(https://player-value-predictor-api.onrender.com), CI green for the
subproject only, LLM wording verified locally but disabled in production,
root `/` redirects to `/docs`, 162 + 73 tests passing locally.

## Phase 0 — Scope and SLO freeze (decision)

- [x] Decide production scope: public API only, or API + hosted dashboard. **Decided 2026-12-09: API only, portfolio demo (ADR-0004).**
- [x] Decide tier: Render free (sleeps when idle, 50s+ cold starts, ephemeral
      disk) vs a paid instance (no sleep, persistent disk). Free cannot meet
      any latency SLO; record the choice in a new ADR. **Decided: free tier (ADR-0004).**
- [ ] Freeze SLOs that match the tier, e.g. availability excluding cold
      starts, p95 latency on warm instances, error rate < 1%.
- [ ] Decide LLM in production: OFF for v1 (deterministic fallback is the
      production wording) unless Phase 3 is funded.

Exit: ADR-0004 records scope, tier, SLOs, and the LLM decision.

## Phase 1 — CI/CD parity

- [x] Add a root workflow for the top-level suite (`pytest tests`, pinned
      `requirements.txt`); today only the subproject has CI.
- [x] Require CI checks on `main` (branch protection) for both workflows. **Done 2026-12-09: both checks required, 0 approvals (solo repo), force-push/delete off.**
- [x] Update deprecated action majors (Node 20 warnings on
      `actions/checkout@v4` / `actions/setup-python@v5`) and pin by major.
- [x] Add Dependabot for pip (root + subproject) and github-actions.
- [x] Add a post-deploy smoke job/workflow: after merge, curl live
      `/health`, one search, and one estimate; fail loudly on non-200. **Done: `live-smoke.yml` (daily + manual), first manual run passed.**

Exit: a broken top-level or subproject change cannot reach `main` untested,
and every merge is smoke-verified against the live URL.

## Phase 2 — API hardening

- [x] Split liveness from readiness: keep `/health` for Render, add a
      readiness signal that reports model/lookup load state (already in the
      payload) without making liveness depend on the model.
- [x] Give 404s a stable error code (`not_found`) instead of generic
      `http_error`; document error codes in `docs/api.md`.
- [x] Add a request ID (echoed in response + JSON logs) for supportability.
- [x] Add baseline security headers (e.g. `X-Content-Type-Options`,
      `Referrer-Policy`) via middleware; keep responses cookie-free.
- [x] Keep the one-worker constraint explicit. Scaling beyond one worker
      requires a shared rate-limit/cap store (external KV); do not scale
      workers until that exists.
- [x] CORS: stays closed (same-origin docs only) unless Phase 4 adds a
      frontend, in which case allowlist that exact origin.

Exit: abuse/edge behaviour (404s, headers, tracing) is explicit and tested.

## Phase 3 — LLM production decision (only if enabled)

Default for v1: stay disabled. To enable later:

- [ ] Replace the SQLite daily-cap store with a persistent/external KV
      (Render free disk is ephemeral, so the cap would reset on restart).
- [ ] Handle provider 429s with pacing: the 2026-12-09 eval showed burst
      calls falling back after ~6 rapid requests. Retry-after aware pacing
      or a small queue, with `provider_error` rate alerting.
- [ ] Set a reviewed daily cap and budget alert; document key rotation.

Exit (if enabled): 20-call burst test with no silent fallback storm.

## Phase 4 — Frontend / demo surface (decision)

- [ ] Preferred: a small static page (search → estimate, predict form, link
      to `/docs`) hosted as a static site, calling the public API. No keys
      or secrets in client code.
  Detailed in `FRONTEND_PLAN.md` (chosen approach: same-origin static
  frontend served by the API service; no build toolchain, no CORS).
- [ ] Streamlit dashboard: either host it (with `FOOTBALL_DATA_KEY` as a
      platform secret; it already degrades offline) or document it as
      local/demo-only. Do not leave its status ambiguous.

Exit: a visitor landing on the service URL reaches a usable demo, not raw
API docs alone (or raw docs are an explicit, documented choice).

## Phase 5 — Observability and operations

- [ ] External uptime check on `/health` (scheduled workflow or monitor
      service) with an alert to a monitored channel.
- [ ] Alert thresholds: 5xx rate, p95 latency, deploy failures, and (if LLM
      enabled) fallback rate.
- [ ] Weekly log review habit documented; JSON logs already ship to stdout.
- [ ] Add live-status links (service URL, CI badge) to the root README.

Exit: the next outage is detected by monitoring, not by a user report.

## Phase 6 — Data and model freshness

- [ ] Document staleness explicitly: dataset frozen 2026-06-12, lookup and
      calibration through 2025-06-30; ranges are retrospective, not live.
- [ ] Write the re-freeze runbook: new dataset revision → rebuild training
      table → retrain/select on validation only → freeze bundle → evaluate
      test once → rehash release → deploy → smoke test.
- [ ] Decide refresh cadence (e.g. per season) and owner.

Exit: a refresh is a followable procedure, not a research project.

## Phase 7 — Release safety

- [ ] Exercise rollback once: redeploy the previous commit on Render and
      verify `/health` + one estimate, then roll forward.
- [ ] Secrets inventory: Render env vars, local `.env` keys, rotation dates.
- [ ] Decide on preview/staging (only if the tier supports it affordably);
      otherwise rely on PR CI + post-deploy smoke (Phase 1).

Exit: rollback is proven, not just documented.

## Phase 8 — Launch documentation

- [ ] Runbook: deploy, rollback, rotate Groq/football-data keys, respond to
      rate-limit bursts, check service health.
- [ ] Architecture diagram (pipeline → artifacts → API → Render) in docs.
- [ ] Root README: live API link, status, and which parts are production
      vs demo/local.

## Definition of done

- [ ] Both test suites run in CI on every PR; merges are smoke-verified live.
- [ ] Tier/SLO/LLM decisions recorded (ADR-0004); docs match reality.
- [ ] Uptime + error alerting live; rollback exercised.
- [ ] A visitor can use the service end-to-end from the root URL.
- [ ] No secrets in git; every secret has an owner and rotation path.

## Main risks

- Render free sleeps and cold-starts; in-memory limiter/cap state resets.
- Groq free-tier per-minute limits make burst LLM traffic fall back.
- Dataset and calibration windows go stale without a refresh cadence.
- Two stacks in one repo need both CIs kept green or neither is trusted.
