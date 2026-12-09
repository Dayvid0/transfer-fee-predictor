# ADR-0003: Live Groq faithfulness check deferred

- **Status:** Accepted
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

Live wording remains optional and unproven; numbers and fallback text are unaffected.
The deferral is visible in docs rather than silently omitted.

## Alternatives considered

- Block release on a live check — rejected: needs credentials and adds cost/time for a
  portfolio MVP whose LLM only words pre-computed facts.
- Claim mocked results as live evidence — rejected: misleading.

## References

[Explanations](../explanations.md), `scripts/check_explanations.py`,
`.scratch/review-closeout/live-groq-faithfulness-eval.md`.
