---
title: Run live Groq faithfulness evaluation
status: done
labels: [ready-for-human]
---

Acceptance criteria: with real Groq credentials, review a small set of responses,
confirm `source: groq` acceptance, fallback rate and latency, and record the result.

**Why `ready-for-human`:** the user deferred this by decision (ADR-0003); it needs
account credentials and human judgement. It is not `wontfix`, because it may still be
done later; it is not agent-ready because no live credentials are available.

Mocked grounding checks already ship in pytest and `scripts/check_explanations.py`.
See [ADR-0003](../../docs/adr/0003-live-groq-faithfulness-deferred.md).

Completed 2026-12-09 locally with real Groq credentials: 10/10 profiles accepted
live (`source: groq`) after retrying 4 rate-limited burst fallbacks; latency
1.9-3.9s (avg ~2.9s); user reviewed samples and confirmed faithfulness. See
`docs/explanations.md` and ADR-0003.
