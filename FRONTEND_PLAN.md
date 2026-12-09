# Frontend plan — player-value predictor

Status: proposed (2026-12-09). Companion to `PRODUCTION_PLAN.md` Phase 4.
Scope decided in ADR-0004 is unchanged: portfolio-only, Render free tier,
LLM wording disabled in production (fallback explanations are the live
wording), Streamlit dashboard stays local/demo-only.

## Decision: serve the frontend from the existing API service

**Recommended: same-origin static frontend served by FastAPI** from the
existing Render web service. No build toolchain, no new service, no CORS.

| Option | Verdict |
|---|---|
| A. FastAPI serves static files (this plan) | **Chosen for v1.** One deploy, same origin, keeps the current Blueprint/Docker flow. Page load does not cold-start separately from the API. |
| B. Separate Render static site | Rejected for v1: second service to configure, needs an exact-origin CORS allowlist (reopens the Phase 2 CORS decision). Revisit only if the frontend outgrows the API container. |
| C. GitHub Pages | Rejected for v1: same CORS issue as B, plus path/subpath constraints. |

Consequences: `GET /` stops redirecting to `/docs` and serves the app;
`/docs` remains available and linked from the UI. The Docker image gains a
`frontend/` copy; nothing else about deployment changes.

## Goals / non-goals

Goals:

- A visitor can search a player, see listed-vs-estimate with the calibrated
  range, read the grounded explanation, and run a what-if prediction from a
  submitted profile — all from the root URL.
- Cold-start behaviour (free tier sleeps; first call can take 50s+) is
  handled honestly in the UI instead of looking broken.
- Zero runtime dependencies: no CDN scripts/fonts, no npm build step.
  Works offline once loaded except for API calls.

Non-goals: accounts/auth, editing data, live/current squads (lookup data is
historical, through 2025-06-30), chat, i18n, theming beyond one deliberate
design, any write operations.

## Design direction (from reference mockups)

Two references supplied by the owner (2026-12-09) set the visual language:

- Dark analytics dashboard ("Soccerstats"): charcoal-navy surfaces, left
  sidebar navigation, player hero card, circular contract ring, radar
  chart, market-value line chart, performance table, red/orange gradient
  accents on dark red shapes.
- Purple player card (Real Madrid / Bellingham): deep purple gradient
  background, gold arch backdrop behind the player, "Price prediction
  €180M" hero pill against "Current market value €100M", area chart,
  circular stat rings (goals/assists/appearances), attribute radar.

Adapted to our data and constraints (inspiration only — no photos, crests,
or third-party assets copied; we have no licensed player images and no
skill-attribute data):

| Reference element | Our version |
|---|---|
| Left sidebar nav | Slim sidebar (desktop) with Search / Predict / Docs and a status block; collapses to a top bar on mobile. League rail becomes text chips (GB1/ES1/IT1/L1/FR1), never club crests. |
| Player photo + gold arch | Gradient panel (gold→transparent arch/blob) with a large initials avatar and the player's position code as ghost text. No fabricated photos. |
| Name + facts column (Age/Height/Contract…) | Name, position group, league, age at valuation, height, valuation date. No contract/dob/nationality fields — the API does not expose them. |
| "Price prediction €180M" pill vs listing | Estimate hero card (gold accent, compact €M) with the historical listing below it and a truthful diff badge (↑/↓ € and %). |
| Market-value history area chart | **Not faked.** We have one valuation per lookup row, not a time series. Substitute: log-scale range bar (lower–estimate–upper) plus what-if factor bars from `explanation.factors`. |
| Circular stat rings | Stat tiles for goals/assists/appearances/minutes. A ring is used only with a labelled denominator (e.g. minutes vs 3,600 = 40 full matches), never as a made-up skill score. |
| Attribute radar (pace/shooting/…) | **Skipped.** The profile has no skill attributes; a radar would imply data we do not have. |
| Contract ring | **Skipped.** Contract expiry is an excluded snapshot column by design. |

Theme tokens (CSS variables, system font stack only — no webfonts):

- Background: deep purple-charcoal gradient (`#171021` → `#241436`).
- Surface cards: `#211a33` / `rgba(255,255,255,0.04)` with 1px light borders.
- Accent gold: `#f5c542` (estimate hero, key numbers).
- Accent gradient: `#ff5a3c` → `#ffb347` (range bar, factor bars, highlights).
- Text: `#f2eefc`; muted: `#a79fc0`. Focus ring: gold, 2px, offset.

Layout: max-width content, card grid (hero | estimate | stats | factors),
single-column stack under ~860px. Motion: subtle only, disabled under
`prefers-reduced-motion`.

## Information architecture (one page, hash-routed views)

- **Home / status + search** (`#/`) — service status pill (from `/ready`:
  model version, players, lookup-as-of), search box, results list with
  pagination (`limit`/`offset`, default 10).
- **Player estimate** (`#/player/{id}`) — calls
  `GET /players/{id}/estimate`: listed value vs estimate, difference in EUR
  and %, range bar, profile facts, explanation text, what-if factors, notes.
- **Predict** (`#/predict`) — profile form calling `POST /predict`, reuses
  the estimate result layout (`profile_source: submitted_profile`).
- **Docs** — plain link to `/docs` (Swagger UI lives there).

Hash routing only; no router library. Back/forward and deep links work via
`hashchange`.

## API contract mapping (from `src/schemas.py`, verified live)

- Search: `GET /players/search?q=&limit=&offset=` → `total`, `players[]`
  (`player_id`, `name`, `league`, `position_group`, `age_years`,
  `as_of_date`). Display league labels: GB1 Premier League, ES1 La Liga,
  IT1 Serie A, L1 Bundesliga, FR1 Ligue 1 (verify against
  `src/config.py` TOP5 order at build time).
- Estimate: `GET /players/{id}/estimate` → `player`, `profile`,
  `prediction` (`estimate_eur`, `prediction_range{lower,upper,coverage}`,
  `notes`, `explanation{text, source, factors[]}`),
  `listed_value_eur`, `listing_minus_estimate_eur`.
- Predict: `POST /predict` with `PlayerProfile` + `as_of_date`:
  age 15–46, height 140–220 (optional), minutes 450–9000, appearances
  1–100, goals/assists 0–100, yellow 0–200, red 0–100; league/position
  enums as above; cross-field rules (minutes ≤ 130 × appearances,
  red ≤ appearances, yellow ≤ 2 × appearances) are validated client-side
  with the same messages and re-validated by the server (422 `details[]`
  rendered per-field).
- Dates: default `as_of_date` to the `lookup_as_of` returned by `/ready`
  (inside the calibrated window), with helper text that later dates are
  retrospective estimates, not forecasts.
- Errors: render `error.code`/`message` (e.g. `not_found`,
  `service_unavailable`, `rate_limited` with its 60s guidance) in a single
  error region; never show stack traces or paths (API already hides them).

## Files

```
player-value-predictor/frontend/
  index.html          # shell: header/status, view containers, templates
  assets/style.css    # all styling, no external fonts
  assets/app.js       # app entry: routing, views, API client
  assets/format.js    # pure helpers (EUR, %, dates, range scale) — node-tested
```

Backend touchpoints (small, in `src/api.py` unless noted):

- `FRONTEND_DIR` (config, default `<project>/frontend`), `StaticFiles`
  mounted at `/static`, `GET /` returns `index.html`.
- Dockerfile: `COPY frontend/ ./frontend/`.
- Headers: existing security headers stay; add a CSP for documents/assets
  (`default-src 'self'; script-src 'self'; style-src 'self';
  connect-src 'self'; frame-ancestors 'none'`), `Cache-Control: no-cache`
  for `/`, `max-age=3600` for `/static/*`.

## UX details that matter on the free tier

- On load, poll `/ready` with backoff and show a status pill:
  "Waking the service…" → "Model ready · 6,725 players · data to 2025-06-30".
  First API calls use a ≥120s timeout with a visible retry affordance.
- Range visualisation: horizontal bar on a log scale (lower — estimate —
  upper) with the numeric values always rendered as text alongside.
- Money formatting: full EUR with separators in hero figures, compact
  (e.g. €79.8M) in lists. Dates shown as-is (`as_of_date`), ages labelled
  "age at valuation", never date of birth.
- Empty states (no search hits), loading skeletons/spinners per view, and
  429 handling ("Too many requests — wait a minute") are designed, not
  afterthoughts.
- Accessibility: landmarks, labelled controls, `aria-live` result region,
  visible focus, sufficient contrast, `prefers-reduced-motion` respected,
  fully usable at mobile widths (single column) and desktop.

## Security

- Render all API strings via `textContent`/DOM creation — no `innerHTML`
  interpolation of server data (player names included).
- No keys, tokens, or analytics in client code. No external requests
  except same-origin API calls (CSP enforces this).
- No cookies/storage beyond in-memory state (optionally sessionStorage for
  the last search is out of scope for v1).

## Phases

### F1 — Shell and serving plumbing (~2–3h)

- `frontend/` skeleton (index, css, js entry), status pill wired to `/ready`.
- `/` serves the app; `/static` mount; CSP/cache headers; Dockerfile copy.
- Tests: `GET /` 200 HTML with app landmarks, `/static/app.js` 200 with JS
  content-type, header assertions. Existing root-redirect test updated.

Acceptance: local `uvicorn` and Docker both serve the shell at `/`;
`/docs` still works; 167-test suite green (plus new tests).

### F2 — Search and estimate views (~4–6h)

- Search with debounce + pagination; player view with listed-vs-estimate,
  range bar, factors list, notes; loading/empty/error states; cold-start
  handling on first call.

Acceptance: search "Haaland" → estimate view matches the live API payload;
keyboard-only navigation works; no console errors.

### F3 — Predict builder (~3–4h)

- Full form with enum selects, numeric bounds, cross-field validation,
  422 detail rendering; result reuses the estimate layout.
- Helper text for date semantics and the calibrated-window default.

Acceptance: submitting the sample profile from `docs/api.md` reproduces
the documented estimate locally; invalid combos explain themselves before
any request is sent.

### F4 — Polish (~2–3h)

- Responsive/a11y pass (screen-reader check of results region, focus
  order), visual consistency with the API's dark docs theme is *not*
  required — pick one clean light or dark design and keep contrast ratios.
- `format.js` pure-helper tests via `node --test` (no dependencies);
  wire into CI only if it stays dependency-free.

Acceptance: Lighthouse-style checks by hand (labels, contrast, keyboard);
mobile viewport usable; helpers unit-tested.

### F5 — Verify, deploy, document (~1h)

- Docker smoke incl. frontend assets; full CI both workflows.
- Merge, wait for Render redeploy, verify live in a real browser at desktop
  and mobile widths (search, estimate, predict, cold-start path if lucky).
- Update `docs/api.md` (frontend section + `/` behaviour), tick
  `PRODUCTION_PLAN.md` Phase 4, link the demo from the root README.

Acceptance: root URL is a usable demo; docs match behaviour; rollback is
"redeploy previous commit" as before.

## Definition of done

- [ ] Root URL serves the app; search/estimate/predict work live.
- [ ] Cold-start, empty, error, and 429 states are designed and tested.
- [ ] No external requests, no secrets, no `innerHTML` with API data.
- [ ] Tests: backend serving/header tests + helper unit tests in CI.
- [ ] Docs updated (`api.md`, production plan Phase 4 ticked, README link).

## Risks

- Free-tier sleep makes first-load latency the main UX risk — mitigated by
  the status pill, generous timeouts, and honest copy.
- Vanilla JS at this size is fine; resist adding a framework/build step
  unless the UI outgrows ~1,500 lines of hand-written JS.
- Served-from-API coupling: frontend changes redeploy the API. Acceptable
  at this scale; revisit Option B if release cadences diverge.
