---
title: Complete Render deployment and public health check
status: done
labels: [ready-for-human]
---

Acceptance criteria: create/link the Render Blueprint service, confirm CI passes,
verify `GET /health` returns 200 on the public URL, smoke-test predict/search/estimate,
and confirm proxy-trust env vars are set with direct origin access blocked.

**Why `ready-for-human`:** service creation and account linking require Render account
access; no code blocker remains. See the checklist in `docs/deployment.md`.

Completed 2026-12-09: live at https://player-value-predictor-api.onrender.com;
`/health`, search, estimate and predict all verified publicly. See `docs/deployment.md`.
