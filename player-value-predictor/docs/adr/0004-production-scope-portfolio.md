# ADR-0004: Production scope is portfolio-only on the free tier

- **Status:** Accepted
- **Date:** 2026-12-09
- **Area:** api

## Context

`PRODUCTION_PLAN.md` Phase 0 requires freezing scope before hardening work.
The player-value API is live on Render's free tier; the choice was between
treating it as a production service (paid tier, latency/availability SLOs,
LLM enabled) or as a portfolio demonstration. The owner decided
portfolio-only for now.

## Decision

- **Public surface:** the player-value API only, on the Render free tier.
  Best-effort availability: the instance sleeps when idle and cold-starts
  can exceed 50 seconds, so no latency SLO is promised. Warm-instance
  behaviour is what the tests and CI smoke checks verify.
- **LLM wording:** disabled in production (`PVP_LLM_ENABLED=false` in
  `render.yaml`). The deterministic fallback is the production wording.
  Live Groq wording was verified locally on 2026-12-09 (ADR-0003) and stays
  local-only: the free tier's ephemeral disk cannot hold the daily-cap
  store, and burst traffic hits free-tier rate limits.
- **Streamlit dashboard:** local/demo only. It is not deployed; the API
  `/docs` page is the public demo surface.
- **Scaling:** one worker. In-memory rate-limit state is per-process;
  adding workers requires a shared store first (Phase 2 of the plan).

Revisit triggers: real users beyond portfolio reviewers, a latency or
uptime requirement, enabling LLM wording in production, or hosting the
dashboard. Any of these reopens the tier decision.

## Consequences

Costs stay at $0. Cold starts and sleep are accepted and documented rather
than hidden. Hardening work (CI parity, smoke checks, runbook) is sized
for a demo that must stay green and explainable, not for traffic.

## Alternatives considered

- Paid tier now — rejected for now: no user base yet; revisit on trigger.
- Enable LLM in production on the free tier — rejected: ephemeral cap
  store resets daily limits, and burst fallbacks would look like errors.
- Host the Streamlit dashboard too — deferred: two public surfaces double
  the secrets/ops surface for a portfolio piece.

## References

`PRODUCTION_PLAN.md`, [deployment guide](../deployment.md),
`render.yaml`, ADR-0002 (proxy trust), ADR-0003 (live Groq eval executed).
