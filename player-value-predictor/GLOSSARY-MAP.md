# Glossary map

Read this entry point first, then the glossary for the area you are working in. Terms are
defined once in the area that owns them; other docs link to that definition.

| Feature area | Context file | Covers |
|---|---|---|
| `api` | [docs/area/api/GLOSSARY.md](docs/area/api/GLOSSARY.md) | Listing versus estimate, what-if factors, historical lookup, fallback wording, trusted proxy hop, request and call limits |
| `modeling` | [docs/area/modeling/GLOSSARY.md](docs/area/modeling/GLOSSARY.md) | Candidate selection, range calibration, frozen bundle, full source hashing, development/test isolation |
| `data` | [docs/area/data/GLOSSARY.md](docs/area/data/GLOSSARY.md) | Dataset revision, valuation row, 365-day window, excluded snapshot columns, training table, lookup cutoff |

Decisions are recorded in [docs/adr/](docs/adr/): ADR-0001 (frozen release bundle),
ADR-0002 (opt-in trusted-proxy rate limiting), ADR-0003 (live Groq check, executed)
and ADR-0004 (portfolio-only production scope).
New terms belong in the relevant area glossary, not in this map.
