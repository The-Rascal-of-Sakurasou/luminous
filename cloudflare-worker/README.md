# Luminous Cloud AI Worker

This Worker provides the cloud inference endpoint for the GitHub Pages application.

## Fixed free-tier design

- Model: `@cf/zai-org/glm-4.7-flash`
- Uses the Workers AI binding; no API token is placed in the browser or repository.
- No fallback to another provider or paid model.
- Maximum output: 700 tokens.
- Maximum question/context/research sizes are enforced in the Worker.
- Approximate per-IP rate limit: 8 requests per 60 seconds.
- CORS accepts only `https://the-rascal-of-sakurasou.github.io`.
- No prompt logging or storage is implemented.

Cloudflare documents a 10,000-Neuron daily free allocation for Workers AI on Workers Free. Keep the account on the Workers Free plan. Do not enable a paid plan, add prepaid credits, or configure paid-model fallbacks. On the Free plan, quota exhaustion should cause requests to fail rather than automatically switch to paid inference. The account owner must verify billing settings before deployment.

The rate limiter is approximate and local to Cloudflare locations; it is an abuse-reduction measure, not a strict global quota. Do not treat it as a guarantee against all overuse.

## Deploy (account owner)

1. The account owner signs in to Cloudflare and confirms the account is on the Workers Free plan.
2. Deploy this folder as a Worker using Wrangler from this directory:
   `npx wrangler deploy`
3. In the Cloudflare dashboard, confirm that the Worker has the Workers AI binding named `AI` and the rate-limit binding named `LUMINOUS_RATE_LIMITER`.
4. Open the Worker `/health` URL. It should return a small JSON health response without running an AI inference.
5. Give the deployed Worker URL to the Luminous maintainer so the static GitHub Pages app can be configured to call it.

The Worker URL is not yet configured in `index.html`. Until the account owner deploys it and the URL is added, Luminous will not generate AI answers.

## Privacy

Questions and the bounded context/research excerpts are sent to Cloudflare Workers AI for inference. Do not submit passwords, secrets, or sensitive personal information. No prompt history is stored by this Worker.
