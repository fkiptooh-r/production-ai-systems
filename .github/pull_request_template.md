Closes #

## What changed
-

## Results
<!-- Numbers, not adjectives: scores, latency, before → after. Delete if not applicable. -->
-

## What I learned
-

## Verification
- [ ] `./scripts/local-ci.sh --require-db` (or `uv run ruff check . && uv run ruff format --check . && uv run pytest`) passes in every touched package
- [ ] DB tests ran, not skipped (or noted why if Postgres wasn't available)
- [ ] Project README updated (milestone ticked, results table)
- [ ] No secrets, `.env`, private notes or real user data in the diff
