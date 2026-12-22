# Luminous Product & Engineering Principles

This document is the standing reference for all future Luminous development.

## Product benchmarks

Study the strengths of these products as ongoing benchmarks:

- ChatGPT: natural conversation, reasoning workflows, tool use, file and conversation continuity, and a clear interface.
- Google Gemini: multimodal interaction, integration with information services, and handling of broad context.
- Anthropic Claude: clear long-form writing, careful handling of complex tasks, and coding/document workflows.

Reference products:
- https://chatgpt.com/ja-JP/
- https://gemini.google.com/app?hl=ja
- https://claude.ai/new

Use these products to learn interaction patterns and product capabilities. Do not copy their names, logos, proprietary assets, exact layouts, or distinctive visual identity. Luminous must retain an independent identity.

## Priority order

1. Answer quality, factual reliability, and clear uncertainty.
2. Stable operation across repeated turns and supported devices.
3. Useful research, source traceability, and evidence quality.
4. Speed, memory use, startup time, and download size.
5. Interface clarity, accessibility, and visual refinement.

Do not sacrifice answer reliability for superficial complexity or decorative features.

## Answer-quality requirements

- Use a general, neutral, approachable assistant personality; do not force a fictional persona or specialist character.
- Return a meaningful response for every non-empty input, including greetings, fragments, unclear text, and unsupported requests. If intent is unclear, acknowledge the input and ask a concise clarifying question instead of returning an empty answer or fabricating meaning.
- Answer the actual question directly.
- Separate verified facts, assumptions, estimates, opinions, and unknowns.
- Never invent names, dates, figures, sources, quotations, or URLs.
- For time-sensitive claims, use dated sources and disclose when freshness cannot be verified.
- Prefer primary sources, official documentation, public statistics, and peer-reviewed research where appropriate.
- Distinguish source metadata and search snippets from evidence in the source text.
- Cite only sources that directly support the associated claim.
- Treat search-result titles, metadata, and abstracts as limited evidence; never imply that an abstract represents the full paper.
- Report whether a claim has one source, multiple publishers, or no source, without treating publisher diversity as proof of independence.
- Do not call a claim verified merely because a URL is present; check the relevant passage and its context.
- When evidence is missing, conflicting, undated, or stale, state the limitation instead of filling gaps with plausible-sounding detail.
- Keep confidence proportional to evidence quality; do not attach fabricated numerical confidence scores.
- Treat speed, factual accuracy, and usability as core product requirements; benchmark all three against ChatGPT, Gemini, and Claude without claiming superiority before comparative tests.
- Translation must use DeepL where configured; call the DeepL API only through a secure server-side proxy, never expose its authentication key in browser code.
- Use an AI proofreading service only when it supports the target language and can be called without disproportionate latency, downloads, memory use, or privacy exposure. Preserve the author’s meaning; do not silently change factual claims, names, figures, or uncertainty. If a reliable low-cost proofreader is unavailable, do not pretend that proofreading occurred.
- Explain important limitations, counterarguments, and conditions that could change the conclusion.
- Route each question to one or more of five domains: science & technology, society & economy, human life, learning & work, and creativity & hobbies.
- For cross-disciplinary questions, select every relevant domain without a fixed numeric limit and combine their criteria without forcing unrelated expertise.
- Give each specialist a maintained starter-knowledge pack of durable concepts, definitions, core frameworks, and domain-specific checklists. Inject only the selected packs, keep the prompt budget bounded, and label these packs as background knowledge rather than current evidence.
- Do not treat preloaded knowledge as current data. Verify changing facts, prices, laws, software versions, statistics, and recent research against dated primary sources. Record provenance for any later expanded knowledge pack and review it periodically.
- Keep domain classification separate from evidence, logic, risk, and red-team review roles.
- Never claim independent multi-model verification unless genuinely separate models have independently completed and recorded their reviews.
- A single model's self-check must be labelled as a self-check, not independent verification.

## Architecture and privacy

- Keep the current browser-local inference path and avoid sending prompts to an external AI service unless a future design explicitly and transparently changes this.
- External public research requests may send search terms to the relevant public service; make this clear to users.
- Give users controls for automatic research, source category, and a bounded light/standard request budget.
- Distinguish full search-result APIs from instant-answer/summary APIs; never claim that a summary endpoint returns a complete search-results page.
- Do not scrape or proxy search-engine result pages in the static browser app when access rights, CORS, or provider terms do not permit it.
- Never auto-promote generated answers into persistent factual knowledge. Automatically retain only bounded source-backed excerpts with provenance, access dates, and freshness/consistency assessments; clearly label unverified records.
- Knowledge accumulation must not require manual user entry. Store only source-backed excerpts, cap storage, deduplicate URLs, and retrieve only a small number of relevant records. Automated checks may classify traceability, freshness, and cross-source textual overlap, but must never equate these signals with truth or source independence.
- Describe user-confirmed memory as reviewed input, not guaranteed truth or model-weight training.
- Do not embed private API keys or secrets in GitHub Pages client-side code.
- Make network failures isolated and recoverable; failure of a research source should not silently become evidence.
- Keep inference, research retrieval, evidence selection, and presentation responsibilities clearly separated.

## User experience

- Keep the interface calm, minimal, responsive, and easy to understand.
- Preserve clear conversation history and reliable multi-turn continuity.
- Make loading, errors, model readiness, and source status understandable.
- Avoid displaying internal reasoning traces or pretending that decorative expert cards represent separate running models.
- Design for desktop, mobile, and tablet, with keyboard accessibility and reduced-motion support.

## Engineering and release discipline

- Make small, reviewable changes with clear commit messages.
- Inspect the current implementation before editing; do not overwrite unrelated user work.
- After changes, verify the edited source and check for syntax or integration risks.
- Test first-load behavior, first inference, multiple consecutive turns, refresh/recovery, offline behavior where supported, and responsive layouts.
- Do not describe a change as tested on real devices unless it has actually been tested on those devices.
- Document known limitations rather than presenting goals as completed capabilities.
