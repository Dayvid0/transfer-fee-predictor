# ADR-0003: Live Groq faithfulness check deferred

- **Status:** Accepted; executed 2026-12-09
- **Date:** 2026-11-23
- **Area:** api

## Context

The blueprint calls for a manual live-LLM faithfulness evaluation. No Groq credentials
are available in CI or the free deployment, and the user explicitly deferred the live
review. Mocked grounding checks already cover acceptance/rejection behaviour.

## Decision

Ship the constrained wording layer with deterministic fallback and mocked faithfulness
tests only. Do not claim live faithfulness, acceptance rates, or latency. Run the live
review later with real credentials and a human reviewer, then record results in
`docs/explanations.md` and close the `.scratch` issue.

## Consequences

Initially live wording remained optional and unproven; numbers and fallback text
were unaffected. Executed 2026-12-09 locally: all 10 reviewed profiles were
accepted live (`source: groq`) after retrying a rate-limited burst, latency
1.9-3.9s, and the user confirmed sample faithfulness. Results are recorded in
`docs/explanations.md`. Burst traffic still hits the free-tier per-minute limit,
so live use should pace calls; Render free stays fallback-only.

## Alternatives considered

- Block release on a live check — rejected: needs credentials and adds cost/time for a
  portfolio MVP whose LLM only words pre-computed facts.
- Claim mocked results as live evidence — rejected: misleading.

## References

[Explanations](../explanations.md), `scripts/check_explanations.py`,
`.scratch/review-closeout/live-groq-faithfulness-eval.md`.
