# TSMF deployment and evaluation runbook

## Status

TSMF is an algorithm-development and research-validation system, not a regulated clinical product.

## Architecture

1. Process raw video as close to the source as practical.
2. Select a task-conditioned candidate representation.
3. Evaluate identity leakage using independent attackers.
4. Evaluate task utility on actor-disjoint held-out subjects.
5. Estimate cumulative leakage across prior and proposed releases.
6. Check confidence bounds, temporal risk, freshness and latency.
7. Return RELEASE, RESTRICT or BLOCK and emit a privacy–utility attestation.

## Release evidence

Every operating point must include:
- Identity attack metric and upper confidence bound.
- Task utility and lower confidence bound.
- Repeated-release/temporal attack metric and upper confidence bound.
- Latency evidence.
- Evaluator/model identifiers.
- Sample and actor counts.
- Dataset and split identifiers.

The controller must fail closed if evidence is missing, invalid, stale or outside the configured gates.

## Current empirical warning

The existing static visual transformation is not considered deployment-eligible. Earlier CREMA-D FaceNet experiments indicated that sequence identity remained highly separable after the current transform. Prefer task-sufficient derived representations and block release until the configured attacker ensemble passes.

## Pre-deployment requirements

- Full-corpus CREMA-D dataset audit and reproducible actor-disjoint evaluation.
- At least two independent modern face-recognition attackers.
- Repeated-release aggregation tests at budgets 2, 4 and 8.
- Calibrated confidence bounds on held-out data.
- Target-device latency, memory, power, thermal and FPS benchmarks.
- External security review.
- Separate ethical, privacy and clinical validation before any healthcare use.

## Decision vocabulary

- `RELEASE`: all configured empirical constraints are satisfied.
- `RESTRICT`: a less revealing output is available and passes all constraints.
- `BLOCK`: one or more required constraints fail.
- `UNVERIFIED`: evidence is incomplete; production policy must treat this as BLOCK.
