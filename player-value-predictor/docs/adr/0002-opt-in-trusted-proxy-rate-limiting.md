# ADR-0002: Opt-in trusted-proxy rate limiting

- **Status:** Accepted
- **Date:** 2026-11-23
- **Area:** api

## Context

The rate limiter keys on the socket peer by default. Behind a reverse proxy that peer
is the proxy, so all users would share one bucket; blindly trusting `X-Forwarded-For`
would let any client choose its own bucket. Uvicorn's own proxy handling is not needed
for this portfolio API.

## Decision

Make forwarded-header trust explicit: by default the socket peer is the key. Only when
`PVP_TRUST_PROXY_HEADERS=true` is set may the limiter read `X-Forwarded-For`, discarding
`PVP_TRUSTED_PROXY_COUNT` (0-10, default 0) rightmost entries written by trusted proxies;
the next entry left is the key. Malformed or too-short chains fall back to the socket
peer. Keep Uvicorn `proxy_headers=False`. Enable only where every request passes through
that proxy and direct origin access is blocked; the Render Blueprint sets it for its proxy.

## Consequences

Per-client limits work behind a known proxy without accepting arbitrary headers.
Wrong hop count or direct origin access gives incorrect keys, so configuration is a
deployment responsibility. Per-worker in-memory state still resets on restart.

## Alternatives considered

- Always trust `X-Forwarded-For` — rejected: trivial spoofing.
- Drop the limiter behind a proxy — rejected: leaves prediction/search unbounded.

## References

[API contract](../api.md), [deployment guide](../deployment.md),
`src/api.py` (`trusted_proxy_hops`, `rate_limit_key`).
