# OpenMythos — Core Guardrails

> This document is binding on all code, data, documentation, model artifacts, and
> contributions to this repository. It sits alongside `LICENSE` and the `README.md`
> project disclaimer. If any file, PR description, issue, or model card appears
> to contradict it, this document wins and the conflicting artifact must be
> brought into compliance before merge.

OpenMythos is a **community-driven, speculative reconstruction** of a *theorised*
transformer architecture, built from public papers and public commentary only.
It is **not** affiliated with, endorsed by, or connected to Anthropic or any
other model vendor. The guardrails below exist to keep the project safe, honest,
and useful in that capacity.

---

## 1. Scope & Provenance (non-negotiable)

1. **Public-sources-only rule.** Every architectural claim, hyperparameter
   guess, training recipe, and design note must trace to a *publicly
   published* source: a paper, preprint, patent, blog post, or public social
   post. Cite it in the file where it is used. If a claim cannot be cited to
   something public, mark it `# speculative` inline and keep it out of model
   cards and release notes.
2. **No reverse engineering of proprietary systems.** Do not disassemble,
   decompile, trace, instrument, extract weights from, dump memory of, or
   otherwise statically or dynamically analyse any closed-source model binary,
   container, driver, or API response in order to inform this codebase. This
   includes — but is not limited to — Anthropic, OpenAI, Google DeepMind,
   Meta, Mistral, DeepSeek, Alibaba, Microsoft, and xAI products.
3. **No reverse-engineering tooling in the repository.** Binaries such as
   Ghidra, IDA, Binary Ninja, radare2 builds, Frida gadgets, Hopper, JEB,
   etc. **must not** be committed. The existing `tools/ghidra_12.0.4.zip`
   (~500 MB) is slated for removal; do not add similar artifacts. If a
   contributor needs such tooling for their own *unrelated* work, it lives on
   their machine, not in this tree.
4. **No scraped model outputs as training data.** Do not train, fine-tune, or
   distill OpenMythos on outputs harvested from a closed commercial model in
   violation of that model's terms of service. "Distilling Claude / GPT / etc.
   into Mythos" is explicitly out of scope and will be rejected at review.
5. **No implied endorsement.** The strings "Claude", "Anthropic", "Mythos" (as
   a product), and comparable vendor marks must appear only in contexts that
   make clear this project is an independent reconstruction. Never use vendor
   logos, product banners, or branding assets. Keep the README disclaimer in
   place; a PR that removes or weakens it is blocked.

---

## 2. Model & Training Invariants

These are correctness invariants of the architecture. Changes that silently
violate them are treated as HIGH-severity bugs.

| # | Invariant | Where enforced |
|---|-----------|----------------|
| 2.1 | LTI injection spectral radius `ρ(A) < 1` strictly. `A` must be parameterised so this holds by construction (e.g. `A := Diag(-exp(log_A)) · Δt` with learned `Δt > 0`). | `open_mythos/main.py :: LTIInjection` |
| 2.2 | `max_loop_iters ≥ 1` and the runtime `n_loops` passed to `forward` / `generate` must be clipped to `[1, max_loop_iters_hard_cap]`. The hard cap defaults to `128` and must be configurable. | `open_mythos/main.py :: OpenMythos.forward`, `.generate` |
| 2.3 | ACT halting (`act_threshold ∈ (0, 1]`) must actually gate the loop in `generate`. A silent regression that always runs the max loop count is a bug. | `open_mythos/main.py :: ACTHalting` |
| 2.4 | MoE router must preserve the "shared experts always active" invariant and cannot route zero experts per token. Router load-balancing bias updates must not touch the loss gradient path. | `open_mythos/main.py :: MoEFFN` |
| 2.5 | RoPE is applied to `Q` and `K` *before* caching — cached values are never re-rotated on retrieval. | `apply_rope`, attention classes |
| 2.6 | No `NaN` / `Inf` may be introduced by in-house ops. Any new op added to the recurrent block must have a unit test that checks `torch.isfinite(...)` on the output for a representative input at `fp16`, `bf16`, and `fp32`. | `tests/` |

A regression test for 2.1 (compute `ρ(A)` and assert `< 1`) must exist and
stay green; the README usage example already demonstrates the check and must
not be removed.

---

## 3. Resource & Safety Guardrails for Scaled Configs

The `variants.py` presets scale up to `mythos_1t`. Naive instantiation of
large variants on consumer hardware crashes machines and dev containers.

1. **Default to small.** Example scripts, tests, and README snippets must use
   `mythos_1b` or smaller, or a reduced `MythosConfig` with `dim ≤ 512`.
   Larger presets are opt-in only.
2. **Guard rails on construction.** `OpenMythos.__init__` should refuse to
   construct a configuration whose estimated parameter count exceeds a
   configurable `max_param_budget` (default: 20 B) unless an explicit
   `allow_large=True` flag is passed. The refusal is a clear `ValueError`,
   not a silent allocation.
3. **No implicit CUDA allocation at import.** Importing `open_mythos` must
   not move anything to GPU, allocate RoPE caches at full `max_seq_len`, or
   download tokenizer assets. Any such side effects must be deferred to
   explicit constructor calls.
4. **Training scripts guard themselves.** `training/3b_fine_web_edu.py` and
   any future training entry point must:
   - Detect GPU VRAM and refuse to proceed with a config that will OOM,
     printing a suggested smaller variant.
   - Checkpoint at a cadence of at most every 2 000 steps.
   - Never auto-push weights to any remote without an explicit flag.

---

## 4. Data & Licensing

1. **Only openly licensed datasets.** Default is `HuggingFaceFW/fineweb-edu`
   (ODC-By 1.0). Any new dataset added to `training/` must have its licence
   listed in [`docs/datasets.md`](docs/datasets.md) and be compatible with
   MIT redistribution of code (the data itself stays under its own licence).
2. **No PII collection or de-anonymisation.** Do not add preprocessing steps
   that attempt to recover removed names, emails, addresses, or identifiers
   from a dataset. Do not add scrapers targeting user-generated personal data.
3. **No benchmark leakage.** Do not add evaluation benchmarks to the training
   corpus. If a dataset is known to contain a benchmark (MMLU, HumanEval,
   GSM8K, etc.), document the contamination risk in the dataset notes.
4. **Tokenizer provenance.** The tokenizer is sourced via Hugging Face
   (`openai/gpt-oss-20b` at time of writing). Any change of upstream
   tokenizer must note the licence and version in `open_mythos/tokenizer.py`.

---

## 5. Model Release Conduct

If and when pretrained weights are released from this repository:

1. **Model card is mandatory.** No release without a model card covering:
   training data, compute, known failure modes, a statement that the model
   is a research artifact, and the public-sources-only provenance claim
   from §1.
2. **No safety-washing.** Do not describe the model as "safe", "aligned",
   "harmless", or "Anthropic-equivalent". It is an untuned research model
   and should be labelled as such.
3. **Dual-use content.** Do not release checkpoints fine-tuned to produce
   CBRN uplift, functional malware, mass-targeted harassment content, CSAM,
   or non-consensual sexual content of real people. This holds even for
   "jailbreak research" framings — publish the methodology, not a ready-made
   weighted artifact.
4. **Evaluation honesty.** Reported benchmark numbers must come from a
   reproducible script in `tests/` or `training/`. Cherry-picked single runs
   are flagged as HIGH-severity review issues.

---

## 6. Repository Hygiene

1. **No binaries in git.** Do not commit `.zip`, `.exe`, `.dll`, `.so`,
   `.dylib`, `.bin`, `.pt`, `.safetensors`, `.onnx`, or similar binaries.
   Model weights go to Hugging Face / release assets, not the tree. The
   existing `tools/ghidra_12.0.4.zip` must be removed in a follow-up commit
   and added to `.gitignore`'s rejection list via explicit rule or a
   `pre-commit` size cap (default: 5 MB).
2. **No secrets.** `.env`, `*.key`, `*.pem`, cloud credentials, and personal
   access tokens must never be committed. The `.gitignore` already excludes
   `.env` — do not add overrides. Run `git log -p -S'sk-' -S'AKIA' -S'ghp_'`
   or an equivalent scan before any release tag.
3. **Formatting & linting.** Code passes `black` (line length 88) and `ruff`
   before merge, per `pyproject.toml`. CI must enforce this; a PR that
   disables lint rules to make a diff fit is rejected.
4. **Type hints.** All new public functions in `open_mythos/` carry type
   annotations on parameters and return values.
5. **Testing floor.** Aim for ≥ 80 % line coverage on `open_mythos/`. New
   modules land with tests in the same PR, not a follow-up. Numerical-op
   tests cover `fp16`, `bf16`, and `fp32`.
6. **No `print` in library code.** Use `logging` in `open_mythos/`. `print`
   is acceptable only in `examples/` and `training/` entry points.
7. **File size soft ceiling.** Target < 800 lines per source file; split
   `open_mythos/main.py` (currently > 1 000 lines) into focused modules in a
   dedicated refactor PR rather than letting it grow further.

---

## 7. Dependencies

1. **Pinned core.** `torch` is pinned exactly (currently `2.11.0`).
   `transformers` and `datasets` carry `>=` floors and are upgraded
   deliberately.
2. **Optional heavy deps are optional.** `flash-attn` lives in the `flash`
   extra. Core `import open_mythos` must succeed with only the base
   dependency set.
3. **New dependencies go through review.** Any new runtime dependency
   needs a justification in the PR description: why it is necessary, licence,
   maintenance status (last release < 18 months old), and security record.
4. **No post-install scripts that fetch remote code.** Do not add setup
   hooks that `curl | sh`, download pickles, or pull "tokenizers" from
   arbitrary remotes at import time.

---

## 8. Contributor Conduct

1. **Attribution.** Commits authored by AI assistants include a
   `Co-Authored-By:` trailer naming the assistant.
2. **Issues and PRs.** Use the public tracker; do not DM maintainers private
   security findings — use GitHub's private vulnerability reporting instead.
3. **Discussion tone.** This is a speculative reconstruction. Confident
   claims about what a *real* vendor's model "actually is" must be worded as
   hypotheses and cited; don't post insider claims the project can't verify.

---

## 9. Non-goals

For clarity, OpenMythos **does not** aim to:

- Replicate the behaviour, outputs, or capabilities of any specific
  commercial model.
- Serve as a production LLM runtime, inference server, or deployment target.
- Provide safety or alignment guarantees.
- Be API-compatible with any vendor SDK.

Treat scope-creep PRs in those directions as out of scope and close them
with a pointer to this document.

---

## 10. Changing These Guardrails

This file is itself under source control. Changes require:

1. A PR that touches **only** `CORE_GUARDRAILS.md` (not mixed with code
   changes that would benefit from the new rules).
2. A rationale in the PR description.
3. Explicit sign-off from a project maintainer.

Weakening §1 (Scope & Provenance) requires a stated reason that is
compatible with the project's "public research reconstruction" framing. A PR
that removes §1 without replacement will be rejected.
