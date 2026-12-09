# ADR-0001: Frozen release bundle with full source hashing

- **Status:** Accepted
- **Date:** 2026-11-23
- **Area:** modeling

## Context

The API serves a pre-trained model from committed artifacts. If serving code changes
without re-recording its hash, the served behaviour silently diverges from the evaluated
bundle while release verification still passes.

## Decision

The release bundle (`artifacts/release/`) is the serving default. `selection.json`
records SHA-256 hashes of all nine training/serving modules (`SOURCE_MODULES` in
`src/train.py`) and the Python version; `load_bundle` rejects any mismatch. Training
still writes to `artifacts/phase2b/`; only a reviewed re-freeze promotes a new bundle.
Docs are not release-hashed; code and artifact changes require a bundle refresh.

## Consequences

Source edits fail closed until the bundle is re-frozen and re-checksummed, which adds a
deliberate release step. Version pinning across dev/Docker/CI remains mandatory.

## Alternatives considered

- Hash only training modules — rejected: serving-only edits (wording, schemas) escaped checks.
- Refit on startup — rejected: breaks frozen test isolation and reproducibility.

## References

`src/train.py` (`SOURCE_MODULES`, `load_bundle`), `scripts/verify_release.py`,
[model card](../model-card.md).
