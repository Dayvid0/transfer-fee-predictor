# API glossary

- **Listing (listed value)**: the Transfermarkt value stored with a historical valuation.
  The model predicts this listing; it is not a claim about true worth.
- **Estimate**: the model's prediction for a profile. `listing_minus_estimate_eur` is the
  signed gap between a historical listing and its estimate.
- **Historical lookup**: the frozen player table served by search/estimate endpoints. Rows
  are eligible historical valuations, not live current profiles.
- **What-if factor**: the change in estimate when one input is recomputed against the
  frozen model, holding the rest of the profile fixed.
- **Fallback wording**: deterministic local text used when the optional LLM is disabled,
  unconfigured, over budget, or produces ungrounded output. Numbers still return.
- **Trusted proxy hop**: a rightmost `X-Forwarded-For` entry written by a configured
  deployment proxy. Discarded entries are never trusted as the client (see ADR-0002).
- **Rate limit / daily cap**: per-peer request limiting per minute, and a persistent
  per-day cap on optional LLM calls. Neither is a currency budget.
