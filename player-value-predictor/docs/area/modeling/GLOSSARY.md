# Modeling glossary

- **Candidate selection**: choosing among model families/histories on the early-validation
  period only, before the test period is opened.
- **Range calibration**: an empirical log-radius around the estimate with nominal 80%
  coverage, calibrated on the later validation slice. Nominal coverage is not guaranteed
  under temporal drift or repeated players.
- **Frozen bundle**: the checksummed release artifacts (`model.joblib`, schema, metrics,
  lookup, selection metadata) loaded read-only by the API.
- **Full source hashing**: the release records SHA-256 hashes of every serving/training
  source module plus the Python version; `load_bundle` rejects mismatches (ADR-0001).
- **Development/test isolation**: test-period rows are not read until the bundle is frozen;
  evaluation is a separate, one-off step.
