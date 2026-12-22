# Free deployment: elite-agent-lab

A standard-library-only library of agent patterns (orchestration, RAG evaluation, episodic memory, guardrails) with a runnable demo in `examples/demo.py`. No HTTP server, no dependencies.

There is no long-running server to host, so "deployment" means three honest
options: run it in a container anywhere, publish a static docs/demo site,
or ship it as a package/release. The configs here support exactly that --
nothing pretends this is a hosted web service.

## Container (runs anywhere Docker runs, free locally)

```bash
docker build -t elite-agent-lab .
docker run --rm elite-agent-lab
python scripts/health_check.py   # local smoke check, exit 0 = healthy
```

The image is `python:3.12-slim`, non-root, with a `HEALTHCHECK` that runs
the same smoke check. It needs no secrets, no network and no cloud account.

## Static docs/demo site (optional, future)

Build HTML into `site/` (not committed yet), then use the Vercel / Netlify /
Cloudflare Pages / Render-static examples in `deploy/examples/`. Until a
site exists, those files are templates, not live configuration.

## Package / release

`pyproject.toml` already describes the package. Publishing to PyPI or
attaching a GitHub Release is free; do it deliberately (version bump,
changelog, tag) rather than from every CI run.


## GitHub Actions

- Existing CI (`.github/workflows/ci.yml`) already runs the test suite on push
  and pull request with read-only permissions. Deployment is deliberately
  **not** automatic: a green test run should not silently publish anything.
- `deploy/examples/github-actions-deploy.yml.example` is a manual
  (`workflow_dispatch`) skeleton: it runs tests, then probes the deployed URL
  with `scripts/health_check.py`. Copy it to `.github/workflows/deploy.yml`
  only after the hosting account exists.
- Provider tokens, if ever needed, go in GitHub **Actions secrets**
  (Settings -> Secrets and variables -> Actions) and are referenced as
  `${{ secrets.NAME }}`. Never commit a token, and never echo one in a step.
- Prefer the host's own Git integration (Vercel/Netlify/Cloudflare Pages/
  Render auto-deploy from the repo) over storing deploy tokens in Actions.

## Truthful free-tier limits (checked December 2026; providers change these)

Free tiers are for demos and personal projects, not production SLAs. Always
re-check the provider's current pricing/limits page before relying on a number.

- **Render (free web service):** spins down after ~15 minutes without inbound
  traffic and takes about a minute to wake; the filesystem is ephemeral (local
  files and in-memory state are lost on spin-down/restart/redeploy); free
  instance hours are capped per workspace per month. Render's own FAQ:
  https://render.com/docs/faq
- **Vercel (Hobby):** free for personal, non-commercial use only; monthly
  transfer/request/function allowances apply and exceeding them pauses the
  feature rather than billing you.
- **Netlify (free):** usage is metered in credits (deploys, bandwidth and
  requests all draw from the same pool); when credits run out, sites pause
  until the next cycle.
- **Cloudflare Pages (free):** static asset requests are free and unmetered;
  limits sit on builds per month, files per site, max file size, and any
  server-side Functions usage.
- **GitHub Actions (free for public repos):** standard runners are free for
  public repositories; private repos have a monthly minutes allowance. Keep
  jobs short, cache where useful, and never print secrets in logs.

No free tier here gives backups, uptime guarantees, or support. Anything that
must survive a restart belongs in a real database/object store, and anything
private needs authentication in front of it first.
