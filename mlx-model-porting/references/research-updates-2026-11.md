# Research decisions reviewed 2026-11-05

Use this reference after source-to-MLX parity to select a falsifiable experiment.
Publication dates below identify the reviewed work; a recent paper is not an
MLX support declaration. No results in this review were reproduced locally.
Keep experimental candidates opt-in and preserve the existing exact fallback.

## Contents

- [1. Match the workload before transferring a kernel](#1-match-the-workload-before-transferring-a-kernel)
- [2. Account for compressed-cache execution](#2-account-for-compressed-cache-execution)
- [3. Require speculative break-even and state parity](#3-require-speculative-break-even-and-state-parity)
- [4. Treat hybrid state as a first-class porting artifact](#4-treat-hybrid-state-as-a-first-class-porting-artifact)
- [5. Test compressed attention at boundaries](#5-test-compressed-attention-at-boundaries)
- [6. Separate media reuse from LM prefix reuse](#6-separate-media-reuse-from-lm-prefix-reuse)
- [7. Evaluate learned low-bit weights as a conversion contract](#7-evaluate-learned-low-bit-weights-as-a-conversion-contract)
- [8. Use kernel search with an independent oracle](#8-use-kernel-search-with-an-independent-oracle)
- [9. Use native runtimes as controlled external baselines](#9-use-native-runtimes-as-controlled-external-baselines)
- [10. Keep diffusion and audio approximations task-specific](#10-keep-diffusion-and-audio-approximations-task-specific)
- [11. Identify what a distributed system actually distributes](#11-identify-what-a-distributed-system-actually-distributes)
- [November 12 upstream watchlist (unmerged at review)](#november-12-upstream-watchlist-unmerged-at-review)
- [November 19 upstream follow-up (release-aware)](#november-19-upstream-follow-up-release-aware)
- [November 26 release and architecture follow-up](#november-26-release-and-architecture-follow-up)
- [December 3 state and conversion follow-up](#december-3-state-and-conversion-follow-up)
- [December 10 source follow-up](#december-10-source-follow-up)
- [December 17 source follow-up](#december-17-source-follow-up)
- [December 24 source follow-up](#december-24-source-follow-up)

## 1. Match the workload before transferring a kernel

**Evidence:** MacPaw's [author report](https://research.macpaw.com/publications/llm-optimizations-apple-silicon)
(September 30, 2026) and [paper](https://arxiv.org/abs/2610.31479v1)
(October 22, 2026) report that KV
pruning, speculative decoding, quantization, and ported kernels behave
differently across Apple devices and workload regimes. Source-reported
Apple measurements do not establish a universal winning configuration.

**Decision:** Separate batch-one decode, small verification matrices, prefill,
and concurrent serving. For each proposed CUDA idea, record the bottleneck,
the required hardware operation, the available Metal equivalent, and whether
the runtime already removes the targeted cost. Check device capabilities;
do not infer them from a chip-family label or a blog's fixed limits.

**Gate / rollback:** Pass source parity and a paired end-to-end benchmark for
the chosen regime. Reject that experiment when its complete workload regresses;
do not blacklist the technique for unmeasured regimes. Apply the dispatch gate
in [the MoE runbook](runbook-moe-transformer.md).

## 2. Account for compressed-cache execution

**Evidence:** [TurboQuant](https://arxiv.org/abs/2504.19874v1), April 2025 / ICLR
2026, is a vector-quantization algorithm. The [vLLM authors' study](https://vllm-project.github.io/2026/05/11/turboquant.html),
May 2026, reports capacity/latency trade-offs in its NVIDIA implementation.
[Double KV Cache Optimization on Apple Silicon](https://arxiv.org/abs/2610.33076v1),
October 2026, reports long-context reconstruction and allocation problems in
its experimental MLX paths. The latter's abstract was reviewed; its results
remain an unreplicated preprint observation.

**Decision:** Record packed storage, metadata, recent-token regions, and live
reconstruction workspace separately. Identify whether attention consumes
packed data, bounded tiles, or a full reconstructed history. Reduced persistent
bytes do not imply lower peak memory or less total execution time.

**Gate / rollback:** Follow [the compressed-cache execution gate](attention-and-kv.md#compressed-cache-execution-gate).
Sweep context and allocation boundaries, enforce the task quality budget, and
include every conversion in timing. Revert on quality, memory, or objective
failure; retain a slower capacity mode only as an explicit measured trade-off.

## 3. Require speculative break-even and state parity

**Evidence:** [EAGLE-3 v3](https://arxiv.org/abs/2503.01840v3), April 2025, and
[DFlash v2](https://arxiv.org/abs/2602.06036v2), May 2026 / ICML 2026, introduce
different trained target-feature drafting contracts. Their server-GPU gains
are algorithm evidence. The MacPaw report above supplies contrasting
source-reported local-workload outcomes, including configuration-specific wins.

**Decision:** Pin the target, feature taps, drafter, tokenizer mapping, precision,
and sampling policy together. Compute elapsed round time per committed output
token, including rejection recovery and stop handling. Sweep block size; do
not use accepted-token count as a proxy for wall-time gain.

**Gate / rollback:** Exercise forced rejection at every block position, EOS,
and continuation after rejection. Compare all KV/recurrent state with the
baseline. Require valid sampling semantics and a matched end-to-end improvement;
otherwise keep autoregressive generation. Use [the serving gate](decoding-and-serving.md#speculative-acceptance-and-cost-gate).

## 4. Treat hybrid state as a first-class porting artifact

**Evidence:** [Qwen3-Next's author release](https://qwen.ai/blog?id=qwen3-next),
September 2025, combines recurrent linear attention with standard attention.
[Gated DeltaNet-2](https://arxiv.org/abs/2605.22791v1), May 2026, changes the
erase/write gate structure. These are architecture contracts, not interchangeable
implementations or proof of the repository's scaffold coverage.

**Decision:** Build a layer-indexed state manifest and a readable recurrence.
Preserve gate dimensions, update order, accumulator precision, convolution
history, attention offsets, and the actual configured layer schedule.

**Gate / rollback:** Compare full prefill, one-token execution, unequal chunks,
nonzero initial state, reset, save/restore, and divergent suffixes. Check terminal
state as well as logits. Revert an optimized scan on any failed schedule;
retain the source-equivalent recurrence. See [the hybrid state gate](runbook-ssm-hybrid.md#modern-hybrid-state-gate).

## 5. Test compressed attention at boundaries

**Evidence:** DeepSeek-V4 was [released by its authors](https://api-docs.deepseek.com/news/news260424/)
on April 24, 2026. The [Transformers reference documentation](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
describes heterogeneous attention/cache state and hash-selected versus
learned-routed MoE layers. This establishes source semantics, not MLX support.

**Decision:** Preserve local and compressed branches, partial compression
buffers, indexer state, position transforms, and routing tables. Derive masks
from the source rather than treating compressed entries as ordinary tokens.

**Gate / rollback:** Use tiny fixtures around every window/stride boundary,
including no completed compressed block and invalid top-k sentinels. Verify
future-token exclusion, chunked continuation, and selection/scoring separately.
Keep the readable reference on failure. Use [attention](attention-and-kv.md#compressed-attention-state-contract)
and [MoE](runbook-moe-transformer.md) runbooks together.

## 6. Separate media reuse from LM prefix reuse

**Evidence:** [Native LLM and MLLM Inference at Scale on Apple Silicon v2](https://arxiv.org/abs/2601.19139v2),
January 2026, reports content-based image reuse and continuous batching in the
third-party vLLM-MLX runtime. Its repeated-media workload is not evidence for
arbitrary text prefixes or generic audio reuse.

**Decision:** Key encoder features by processed content and processor/model
identity; key LM state by the complete ordered token/media prefix and its
position/configuration contract. Keep the two cache-hit types visible.

**Gate / rollback:** Test identical media with changed text/order, changed media
with identical text, and cold/warm equality. Report cold, encoder-hit,
prefix-hit, and mixed-request timing. Treat an incompatible identity as a miss;
recompute when parity fails. Follow [prefix caching](decoding-and-serving.md#prefix-caching).

## 7. Evaluate learned low-bit weights as a conversion contract

**Evidence:** [GSQ v2](https://arxiv.org/abs/2604.18556v2), May 2026, jointly
optimizes scalar grid assignments and scales. This motivates an optional
quality experiment; scalar-grid compatibility is not an MLX checkpoint ABI.

**Decision:** Inspect the exported packing, signedness, group axis, scale and
bias convention, per-layer bits, and actual target kernel. Preserve the teacher
and calibration provenance. Compare with a native MLX baseline from the same
floating-point checkpoint before introducing a custom decoder.

**Gate / rollback:** Check dequantized tensors and held-out task quality, not
just calibration loss. Count calibration/export cost separately from inference.
Reject a format that requires silent reinterpretation or unbounded unpacking;
revert on quality or the chosen deployment objective. Keep it experimental
until the complete conversion and execution path is reproduced.

## 8. Use kernel search with an independent oracle

**Evidence:** [K-Search v2](https://arxiv.org/abs/2602.19128v2), February 2026,
separates plan search from implementation. The [July 29 MLX author study](https://bair.berkeley.edu/blog/2026/07/29/cuda-to-mlx-k-search/)
reports attention approaching its native baseline and Mamba prefill gains
against a sequential implementation. Neither establishes a general advantage
over the current MLX kernels.

**Decision:** Describe canonical math, layouts, legal target operations, and
the measured bottleneck before generating candidates. Preserve an independent
oracle and a bounded search log with one hypothesis per trial. Treat source
mapping tables and fast-math identities as hypotheses to verify against Metal
documentation and numerical tests; do not copy fixed hardware limits.

**Gate / rollback:** Test held-out shapes, non-contiguous inputs, partial tiles,
dtypes, and long reductions/scans. Reject incorrect candidates before timing.
Compare with the best installed native path and measure full-model impact.
Keep a native fallback and bounded search budget. Apply [the scan gate](runbook-ssm-hybrid.md#parallel-scan-promotion-gate)
and [kernel checks](compile-and-kernels.md).

## 9. Use native runtimes as controlled external baselines

**Evidence:** [BaseRT's author report](https://huggingface.co/blog/basecompute/basert-release),
July 2026, describes a separate native Metal runtime, reusable buffers, and
inline dequantization. It is not an MLX backend or an implementation supplied
by this skill; its rankings are source-reported for its benchmark setup.

**Decision:** Use allocation/movement/dispatch profiling to form a local MLX
hypothesis. If comparing runtimes, match checkpoint lineage, quantization
recipe, prompt tokens, output policy, context length, and quality budget.

**Gate / rollback:** Include load/compile costs separately and retain raw timing
and memory. Mark an unmatched comparison as exploratory. Revert a proposed
fusion or preallocation policy when parity, peak memory, or the target metric
fails; do not replace the runtime merely because an external headline is newer.

## 10. Keep diffusion and audio approximations task-specific

**Evidence:** [SVDQuant v4](https://arxiv.org/abs/2411.05007v4), November 2025,
combines low-bit computation and a high-precision low-rank branch, with NVIDIA
kernel results. [TeaCache v2](https://arxiv.org/abs/2411.19108v2), March 2025 /
CVPR 2025, estimates denoising change to reuse outputs. These remain useful
candidate designs; neither establishes an MLX speed or audio-quality claim.

**Decision:** Preserve an exact scheduler/denoiser baseline. Separate storage
quantization, low-precision arithmetic, and approximate timestep reuse.
Reusing outputs is lossy even when no retraining is required.

**Gate / rollback:** Fix prompts, seeds, schedules, guidance, shapes, and model
revision. Evaluate full-generation quality and latency, including encoder and
decoder/vocoder. For audio add first-audio time, RTF, and continuity/intelligibility
checks. Disable the candidate when the predeclared task budget is exceeded;
never substitute text perplexity for perceptual quality.

## 11. Identify what a distributed system actually distributes

**Evidence:** Apple's [Minions paper](https://arxiv.org/abs/2610.12970v1), October
9, 2026, distributes independent inference subtasks across intermittently
available Macs. It is task scheduling evidence, not a shared-memory model
parallelism result or an MLX distributed API release.

**Decision:** Distinguish complete-request distribution from tensor/pipeline
partitioning before choosing a design. Record per-machine model capacity,
transport, retries, and data/result identity; pooled RAM does not imply one
address space accessible to a kernel.

**Gate / rollback:** For a multi-Mac experiment, test single-node parity,
interrupted/retried work, duplicate result handling, and end-to-end transfer
costs. Preserve a local execution path when coordination costs exceed the
chosen objective. Consult [distributed execution](runtime-compatibility.md#distributed-execution)
for MLX APIs.

## November 12 upstream watchlist (unmerged at review)

These primary-source MLX-LM changes were **open, not merged or included in a
verified release** on November 12, 2026. Preserve the review-time commit, avoid
promoting performance numbers, and do not silently enable them as supported
features. The latest verified stable source releases remain
[MLX 0.32.4 (October 14)](https://github.com/ml-explore/mlx/releases/tag/v0.32.4)
and [MLX-LM 0.32.2 (October 16)](https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2).

- **Cache correctness:** [draft #2041](https://github.com/ml-explore/mlx-lm/pull/2041)
  (opened November 7; [source snapshot](https://github.com/ml-explore/mlx-lm/commit/acddc4f35dbf31574ce7d73d5cf112d16557ca96))
  targets retained attention-sink visibility during chunked rotating-KV
  prefill. Add split-prefill, sink/window-eviction and cached-vs-full parity
  fixtures before claiming that a local configuration is safe. See the
  [rotating cache gate](attention-and-kv.md#rotating-or-sliding-window-cache).
- **Grouped low-bit experts:** [#2044](https://github.com/ml-explore/mlx-lm/pull/2044)
  (opened November 7; [source snapshot](https://github.com/ml-explore/mlx-lm/commit/42e5d30061a959c888c58d6ff5d0b9f898a62359))
  proposes grouped-expert Metal kernels for 4-bit MoE. Its author-reported
  throughput is specific to an implementation and concurrency regime, not
  reproduced MLX-porting-skill evidence. Before experimenting, compare expert
  selection, dequantization/layout, fused output and logits to the existing
  MLX reference, then measure matched prompts, expert shapes, precision,
  batch/concurrency and cold/warm paths; roll back on quality or cost regressions.
- **DSA indexing:** [#2046](https://github.com/ml-explore/mlx-lm/pull/2046)
  (opened November 9; [source snapshot](https://github.com/ml-explore/mlx-lm/commit/e2115d96ce7e68ff3551379a8352e220ae29c7f5))
  proposes a fused indexer head sum. Treat as a candidate only when the exact
  DSA indexer and intermediate state are present. Compare selected indices,
  scores, masks and logits against the unfused reference; benchmark the full
  selection-and-attention path rather than a microkernel alone.

This update records reviewed upstream *candidate status*, not a fresh research
collector run, successful model port, device execution or promoted claim.

## November 19 upstream follow-up (release-aware)

**Source-reviewed only; not a new collector run, model port or reproduced MLX
measurement.** As checked November 19, 2026, GitHub's latest tagged releases
are [MLX 0.32.4 (October 14)](https://github.com/ml-explore/mlx/releases/tag/v0.32.4)
and [MLX-LM 0.32.2 (October 16)](https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2).
A fix merged on upstream `main` is not yet contained in either tagged release.
The reviewed 40-character commit links below are source snapshots, not promises
about what an installed wheel supports.

- **New, separate batched rotating-cache correctness issue:**
  [MLX-LM #2076](https://github.com/ml-explore/mlx-lm/pull/2076) (opened
  November 18; [reviewed commit](https://github.com/ml-explore/mlx-lm/commit/88df6e796caeaf59eb98af3f4564c8b119fac177);
  **unmerged at review**) reports that after the ring wraps,
  `BatchRotatingKVCache.make_mask` can use the ring cursor to trim padding
  even though the keys were reordered chronologically. This can hide the
  oldest *real* key in a left-padded row during a multi-token update.
  Compare batched against independent single-row masks, logits and outputs
  across repeated wraps, mixed-length rows, 1- and 3-token updates, and
  speculative verification. This differs from #2041's attention-sink bug.
  See [rotating cache](attention-and-kv.md#rotating-or-sliding-window-cache).
- **Half-precision backward safety:** [MLX #4910](https://github.com/ml-explore/mlx/pull/4910)
  (opened November 19; [reviewed commit](https://github.com/ml-explore/mlx/commit/1c117492fd66047c0bfe5433f4a5a47f6119d214);
  **unmerged at review**) reports fused SDPA VJP wrong gradients for large
  bf16/fp16 scores despite a correct forward path. Verify dQ/dK/dV against
  float32/eager across causal/unmasked, GQA and irregular tiles, and measure
  the higher-precision score intermediate's memory/latency cost. An
  inference-only parity test cannot establish training correctness.
  See [backward gate](compile-and-kernels.md#half-precision-sdpa-backward-gate).
- **Recurrent checkpoint training memory:** [MLX #4907](https://github.com/ml-explore/mlx/pull/4907)
  (opened November 17; [reviewed commit](https://github.com/ml-explore/mlx/commit/bbc8c5d0c17b375bc4534e53ed8c740e573400ac);
  **unmerged at review**) proposes cotangent-arrival and VJP-completion
  barriers for chunked recurrence backward scheduling. The author reports
  CPU checks only; Metal remains unvalidated. Compare full gradients and
  growing-length peak memory, including per-step and initial-state gradients,
  before claiming a bounded-memory training path. See
  [training memory gate](runbook-ssm-hybrid.md#checkpointed-training-memory-gate).
- **Distributed NVFP4 expert scales:** [MLX-LM #2077](https://github.com/ml-explore/mlx-lm/pull/2077)
  (opened November 18; [reviewed commit](https://github.com/ml-explore/mlx-lm/commit/77b5eb61800785a7ec219e75cccd8890e0e5b864);
  **unmerged at review**) keeps per-expert `global_scale` vectors replicated
  across tensor-parallel ranks while ordinary scales/biases follow weight
  sharding. Test varying expert counts, gate/up/down projections, rank
  reconstruction, checkpoint reload and single-rank parity; the author's
  two ranks ran on one physical GPU, **not** multiple Macs.
- **Merged on upstream main, not yet in a tagged MLX-LM release:**
  [MLX-LM #1788](https://github.com/ml-explore/mlx-lm/pull/1788) merged
  **November 16** ([reviewed commit](https://github.com/ml-explore/mlx-lm/commit/e4c4af820905a2c660d7e4879a1cce5cc912b1f4))
  for Qwen3.8-Flash-Next (`qwen4_exp`). Its conversion convention folds the
  source RMSNorm `+1` **once** into selected non-gated norm weights from the
  raw Hugging Face layout; converted checkpoints must not be re-folded or
  have the offset subtracted. Check idempotent conversion, intermediate norms,
  padded-batch and cached-continuation parity. Previously converted weights
  with the old convention can silently degrade and require re-conversion.
  This upstream result is not a completed port by this repository.

On a failed correctness, task-quality or memory gate, revert to the tested
full-cache, eager-gradient, single-rank or readable recurrence reference.
Benchmark only matched model/input/software/hardware conditions after those
gates pass. No numeric result or runtime capability is promoted here.

## November 26 release and architecture follow-up

Source review on November 26, 2026; no collector run, new device execution or
promoted numeric claims. MLX [0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5)
was published November 25 at [cfc675e](https://github.com/ml-explore/mlx/tree/cfc675e9e59cb6ee29a647cf8fe87ef844eff879).
MLX-LM [0.32.2](https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2)
(October 16) remains the latest tagged MLX-LM release reviewed. Main-branch
merges below do not imply inclusion in that release.

- **Released:** native SDPA window semantics, gated-delta precision and
  per-channel indexing, affine signed-group correctness, the NAX availability
  probe and NumPy same-width dtype conversion. See
  [release-specific gates](runtime-compatibility.md#0325-release-specific-correctness-gates).
  The November 19 [half-precision SDPA VJP fix](https://github.com/ml-explore/mlx/commit/25f42f69c76bf5a5db6570df423abf9087fbfb0e)
  merged November 23, and [recurrence checkpoint scheduling](https://github.com/ml-explore/mlx/commit/6793c9ac4d641fea33247d49828ec68e4168b184)
  merged November 24; both appear in the release notes. Keep the original
  gradient and peak-memory gates; release inclusion is not device validation.
- **Merged, not released in MLX-LM 0.32.2:** the DSA head sum from November 12
  landed November 21 at [1bf8da0](https://github.com/ml-explore/mlx-lm/commit/1bf8da05a1ef30a3eb2e8a634180be6557fd3ca0).
  The reviewed test checks compiled head-order accumulation against unfused
  values across shapes/dtypes. Compare top-k selections and downstream logits
  as well; do not promote author-reported throughput.
- **Server V2:** [#2040](https://github.com/ml-explore/mlx-lm/pull/2040)
  merged November 24 at [6fe0ce4](https://github.com/ml-explore/mlx-lm/commit/6fe0ce48c90cec11f2c305830ceba461051c33b2).
  At that revision V2 is batch-only, serves one model without swapping, and
  lacks image input, speculative decoding and KV quantization; the old server
  coexists. Do not migrate a workload solely for reported throughput.
  Compare the same requests, parsing/streaming, stops, cancellations, cache
  isolation, tail latency and memory; keep the old server for missing features.
- **Open correctness candidates:** [speculative prompt cache #2083](https://github.com/ml-explore/mlx-lm/pull/2083)
  and [Nemotron-H padding #2100](https://github.com/ml-explore/mlx-lm/pull/2100)
  ([reviewed commit](https://github.com/ml-explore/mlx-lm/commit/38278c69a4cea3beebad94e609251ac91ffb3376))
  expose two distinct state-boundary risks. The latter passes cache lengths
  into the SSM update; compare independent versus mixed-length padded batch
  continuation and final recurrent state, holding TF32/backend and dtype
  fixed. If parity fails, disable batched execution rather than relaxing
  tolerance without an oracle.
- **Open architecture candidate:** [Inkling 2 Mini #2086](https://github.com/ml-explore/mlx-lm/pull/2086),
  opened November 20, implements repeated middle-layer execution with
  distinct per-visit cache state. See
  [the serving-state gate](decoding-and-serving.md#speculative-cache-publication-and-looped-layer-state).
  No new scaffold or validated checkpoint port is claimed.

These notes leave the existing executable recommendation and numeric-claim
registries unchanged. Recheck the exact installed package and the cited
revision before adopting a path; retain the previous implementation when
correctness, memory or workload-specific performance gates fail.

## December 3 state and conversion follow-up

As of December 3, 2026 the latest tagged releases checked through the official
release endpoints remain [MLX 0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5)
(November 25) and [MLX-LM 0.32.2](https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2)
(October 16). The following are **open upstream proposals**, reviewed at the
pinned commits below, not released features or locally reproduced results.

- **Native window dispatch:** [MLX-LM #2131](https://github.com/ml-explore/mlx-lm/pull/2131)
  (December 1; [snapshot](https://github.com/ml-explore/mlx-lm/commit/78371ba308a51230fb0155739bce79ddec817a8c))
  wires MLX 0.32.5 window_size into Gemma 3/4 text and GPT-OSS. The
  helper selects native windows for the Metal GPU and recognized cache types;
  batch caches still supply their padding mask. Explicit-array requests,
  single-token decode, retained sinks, custom or quantized caches and
  non-Metal execution retain the explicit-mask path. The attention wrapper
  disables the native window when keys already fit. Before adoption, compare
  native and explicit masks around the window boundary, cached unequal chunks,
  mixed-length batches, sink retention, shared KV and gradient parity.
  Benchmark chunked prefill separately from unchunked forward and decode;
  roll back to the explicit mask on any semantic or workload regression.
- **Recurrent padding:** [#2132](https://github.com/ml-explore/mlx-lm/pull/2132)
  (December 1; [snapshot](https://github.com/ml-explore/mlx-lm/commit/17aae3e3a41f7b9ffc5f8c51f8f81543816346bf))
  proposes a Mamba/Falcon-Mamba fix for padding affecting recurrent and
  convolution state. Require independent unpadded versus padded continuation,
  unequal chunks, first-step empty state and nonzero initial state, both
  convolution history and terminal recurrence, and cache advancement.
  Disable mixed-length batching until all gates pass. This is distinct from
  the earlier Nemotron-H padding proposal.
- **Cache lifecycle:** [#2110](https://github.com/ml-explore/mlx-lm/pull/2110)
  (November 26; [snapshot](https://github.com/ml-explore/mlx-lm/commit/7811e33aeef6240ae7c477ab6c1f7b5c4e98d760))
  guards empty KV extraction and partial ArraysCache slots. Test cancellation
  before first prefill, populated later slots with an empty first slot, merge
  and extract round trips, and resumed logits against independent requests.
  [#2129](https://github.com/ml-explore/mlx-lm/pull/2129) (November 30;
  [snapshot](https://github.com/ml-explore/mlx-lm/commit/a20deafc7254b5517ed757daf7c75a0756610e33))
  proposes compacting common left padding after finished rows are filtered
  from a rotating cache. Test repeated admission/eviction across wraparound
  with distinct K/V values, absolute positions, masks, zero/empty batches and
  continuation parity. Measure live cache bytes and peak allocation over
  sustained churn as well as throughput and tail latency; discard a corrupt
  cache and replay the verified prefix, or disable the candidate.
- **Serialized architecture aliases:** [#2128](https://github.com/ml-explore/mlx-lm/pull/2128)
  (November 30; [snapshot](https://github.com/ml-explore/mlx-lm/commit/12b1250da59bdd9c915b3a4b6973fc868f6d58cb))
  proposes mapping Qwen QSA's Transformers-serialized indexed_attention to
  the existing qwen4_exp full_attention route. Do not generalize this alias to
  other architectures. Test original and reserialized configs, identical
  state layout, active sparse selection, weight coverage and continuation
  logits; reject unknown layer types rather than silently choosing a route.
- **Config-driven rotated quantization:** [#2127](https://github.com/ml-explore/mlx-lm/pull/2127)
  (November 30; [snapshot](https://github.com/ml-explore/mlx-lm/commit/a6c6c7089aaf3105105424ff35bb41c0485025cf))
  proposes a native HadamardLinear for recognized MACaQ metadata. The reviewed
  implementation limits substitution to declared bias-free linear modules
  and applies input scaling and block rotation before quantized matmul.
  Treat packing, format version, scale convention, module paths, block/group
  divisibility and rotation as part of the conversion ABI. Validate known
  packed weights against an independent trusted reference, malformed
  metadata, unknown formats, strict tensor coverage and held-out task
  quality. Never enable remote checkpoint code to bypass missing support;
  keep the existing trusted conversion or stop. Measure complete layer and
  model latency including the input transform, and roll back on regression.

The code and selected test diffs above were inspected; upstream test and
benchmark reports remain author-reported. These are runbook experiment
gates, not new executable registry entries, a new collector receipt, new
scaffold coverage or numeric claims. Keep prior evidence and claim gates
unchanged.

## December 10 source follow-up

Source review on December 10, 2026. The official release endpoints still list
[MLX 0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5) (November
25) and [MLX-LM 0.32.2](https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2)
(October 16) as the latest tagged releases. The changes below are merged
source snapshots, not evidence that an installed stable package contains them.
The vLLM Metal December 9
[development release](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0.dev20261209092934)
is not its November 25 stable v0.34.0 release.

- **NVFP4 tensor scale (December 9):** [MLX #5066, merged source](https://github.com/ml-explore/mlx/commit/2e16d349189b335e3934f7d36db54229a093940f)
  adds optional `global_scale` to the Python `mx.quantized_matmul` binding
  for NVFP4 weights. The scale is float32 and belongs to the weight
  quantization contract; do not reinterpret it as an affine bias or pass
  it to an older binding. The selected source tests sweep transposed and
  non-transposed, vector/matrix, partial-tile and batched dispatch with
  FP32/FP16/BF16. Check against independently decoded weights, include
  small/non-unit scales and invalid metadata, and measure the complete
  layer before selecting it. See [the quantization gate](quantization.md#nvfp4-tensor-scale-gate).
- **Expert/batch strides (December 9):** [MLX #5060](https://github.com/ml-explore/mlx/commit/4e0437464040a0ae12e57edf694bcfaedca75921)
  corrects batch-stride handling in GEMM and indexed gathers. The upstream
  tests split fused expert weights, transpose or reverse batch views, and
  exercise sorted/unsorted indices. A contiguous matrix within each expert
  does not establish that the entire batch is packed. Compare explicit
  gathers against the optimized path, including quantized strided input;
  see [MoE dispatch](runbook-moe-transformer.md#workload-shaped-dispatch-gate).
- **Convolution boundaries (December 8):** [MLX #5079](https://github.com/ml-explore/mlx/commit/06c31423f0de75ab53e24d142d431cecea1ea1f0)
  corrects asymmetric padding in Metal Winograd and small-depth-kernel
  convolutions. The selected tests use `mx.conv_general(..., padding=(lo, hi))`
  with different low/high padding and an input view backed by NaN sentinel
  storage. Include asymmetric padding, partial output tiles and short depth
  boundaries in vision/audio/diffusion ports; check shape and values against
  the independent source or CPU reference. On older runtimes, explicit
  zero-padding plus a verified zero-padding convolution is a candidate
  fallback, not a guaranteed equivalent for every dilation/stride.
- **Imported functions across threads (December 9):**
  [MLX #5094](https://github.com/ml-explore/mlx/commit/d50428e497a7e8ff16ea850cf23043826930f726)
  binds imported functions to the executing thread's stream. Its C++
  regression exports on one thread, imports/evaluates on another, then
  clears that thread's streams. If using serialized function graphs in a
  worker pool, exercise export/reload, fresh and reused workers, explicit
  device placement, synchronization, error handling and teardown. Measure
  compilation/load separately from warm execution; fall back to a verified
  in-thread or eager path on failure.
- **Looped serving (December 7):** vLLM Metal
  [#1495](https://github.com/vllm-project/vllm-metal/commit/6244dad49dc86c256c257d9a1eb9e3a71d2df845)
  and [#1497](https://github.com/vllm-project/vllm-metal/commit/e4d1d070797fa8b00f7e20df2e65ba3e0805c1c7)
  add Inkling 2 Mini text serving and batch the short-convolution streams and
  MoE tokens in MLX-VLM's layout. The inspected recipe specifies Apple
  Silicon, macOS 15 or later and a verified 64 GB machine; its approximate
  checkpoint headroom is not a concurrency or context-length memory budget.
  The inspected implementation requires FP16/BF16 KV, legal GQA head/block
  combinations, and the GQA decode path. The recipe explicitly excludes
  image input and DSpark speculative decoding. The separate MLX-LM
  [proposal #2086](https://github.com/ml-explore/mlx-lm/pull/2086) remained
  open at review and its December 8 head changed to
  [de9a97b](https://github.com/ml-explore/mlx-lm/commit/de9a97b3080b56a8f8de5846c0562c7a84ffba85);
  that new head is not independently source-reviewed here. Do not infer
  feature equivalence or availability from another engine. Follow the
  [per-visit state gate](decoding-and-serving.md#speculative-cache-publication-and-looped-layer-state).

These additions are a dated manual source review, not a fresh automated
collector receipt. Selected upstream source/test diffs were inspected, not
executed. No hardware-specific speedup, new registry capability, supported
scaffold or measured benchmark is promoted. Record the installed versions,
exact immutable model/runtime revisions, chip, OS, dtype, shapes and workload;
run parity and task quality first, then matched end-to-end timing and peak
memory. Roll back to the verified baseline on any correctness, quality or
objective regression. The other December 3 MLX-LM proposals remain open as
of this review; no change to their recommendation eligibility is justified.

## December 17 source follow-up

Source review on December 17, 2026. The latest tagged releases remain
[MLX 0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5)
(November 25) and [MLX-LM 0.32.2](https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2)
(October 16). [vLLM Metal 0.35.0](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0)
was released December 12 ([tagged commit](https://github.com/vllm-project/vllm-metal/commit/9755ab9c67ac3f51f5211297396e0d5d1759af3d)).
It requires Apple Silicon, macOS 15 or later, native arm64 Python 3.12 or
3.13 and vLLM 0.35.0, not 0.34.0. Its native extension pins MLX 0.32.5.
Do not transplant the plugin into an incompatible MLX or vLLM environment.

- **External KV residency:** [vLLM Metal #1518](https://github.com/vllm-project/vllm-metal/commit/cf7bcdceece5086e9a51704010d726069e219853)
  (merged December 10) adds a residency set for imported PyTorch-backed
  KV regions, requested from first use rather than startup/wake. The
  planner rejects a KV pool that exceeds the Metal working set alongside
  model memory and overhead. Check shared-buffer lifetime, synchronization,
  peer pools, sleep/wake and concurrent memory pressure, not just idle
  latency. See [serving validation](decoding-and-serving.md#serving-validation).
- **RoPE config propagation:** [MLX-LM #2187](https://github.com/ml-explore/mlx-lm/commit/c99e51b51c2914022b053df4c9dab71de7cfe123)
  (merged December 14) routes Mixtral, StableLM, Phi, StarCoder2, Gemma and
  Cohere through `initialize_rope` with scaling and maximum positions,
  preserving the original rotary dimensions and layout flags. This is
  merged source, not verified in the latest tagged MLX-LM release. Test
  serialized config to actual frequency construction, scaled and unscaled
  logits, partial dimensions and nonzero offsets; see [attention](attention-and-kv.md#native-fast-sdpa).
- **Exact prefix hit:** [MLX-LM #2193](https://github.com/ml-explore/mlx-lm/pull/2193)
  (opened December 15; [reviewed head](https://github.com/ml-explore/mlx-lm/commit/c159b76ab513842278bfcbad54e962ff7fccadc4))
  is open. Its helper retains a token for first-logit computation,
  trimming only a trimmable cache or retrieving a shorter prefix otherwise.
  The recurrent/non-trimmable branch has mock coverage, not a demonstrated
  real recurrent-model fix. See [prefix caching](decoding-and-serving.md#prefix-caching).
- **SSM tail coverage:** [MLX-LM #2172](https://github.com/ml-explore/mlx-lm/pull/2172)
  (opened December 12; [reviewed head](https://github.com/ml-explore/mlx-lm/commit/1f54ad02cc7be059a238fc8831052723428cc480))
  is open. It replaces integer division of state entries among 32 lanes
  with a strided iteration; proposed tests compare output and terminal
  state for dimensions 16 and 48. See [hybrid state](runbook-ssm-hybrid.md#modern-hybrid-state-gate).
- **MoE top-1 normalization:** [MLX-LM #2192](https://github.com/ml-explore/mlx-lm/pull/2192)
  (opened December 15; [reviewed head](https://github.com/ml-explore/mlx-lm/commit/c64645272306e269aba07e0216a8f27a65b87252))
  is open. It removes the top-k-greater-than-one guard for normalization
  where the model config requests it. The selected expert and its scalar
  weight are separate correctness obligations; do not generalize this
  normalization to models whose source does not request it. See
  [MoE parity](runbook-moe-transformer.md#parity-traps).
- **Packed ternary kernels:** [MLX-LM #2169](https://github.com/ml-explore/mlx-lm/pull/2169)
  (opened December 11; [reviewed head](https://github.com/ml-explore/mlx-lm/commit/efd0f44645031d71035f50434039e26e31f8880d))
  is open. The inspected BitLinear candidate uses the existing uint8
  packing, retains single-row dispatch, and gates new FP16/BF16 paths on
  feature divisibility by four; its SIMD-matrix path additionally requires
  at least seven rows and input features divisible by sixteen. These are
  proposal-specific conditions, not generic Metal limits. Independently
  decode ternary weights and both scale conventions; test strided input,
  extreme BF16 magnitudes, partial tiles and rows on either side of dispatch
  boundaries. Match checkpoint, quality, chip, dtype and workload; compare
  full prefill/verification/decode and peak memory with the stock kernel.
  Keep stock dispatch if a condition, parity or objective fails.
- **Distributed prefill:** [MLX-LM #2189](https://github.com/ml-explore/mlx-lm/pull/2189)
  (opened December 14; [reviewed head](https://github.com/ml-explore/mlx-lm/commit/79e2bb2726530479d26508d57ad27c1a8dcb6773))
  is open. Muse Spark splits token rows across tensor-parallel ranks using
  sum-scatter/all-gather and retains a replicated tail. It also proposes
  blocked sliding-window SDPA with separate geometry gates. It is not
  generic tensor-parallel or quantized-cache support. See
  [distributed execution](runtime-compatibility.md#distributed-execution).

The stable release also reports GDN-only hybrid KV offload and opt-in
Whisper FP16/BF16 serving via PyTorch MPS with explicit language; neither
establishes general recurrent offload, automatic language detection, or
native MLX audio acceleration. Keep those backend and state contracts
separate. No local measurements, support declarations or benchmark claims
are added by this manual source review. Record immutable runtime/model
revisions, hardware, software, shape, precision and workload; apply parity,
task quality, paired timing and peak-memory gates before choosing a candidate.
Roll back on any failure. Historical collector and benchmark receipts are
unchanged.

## December 24 source follow-up

[MLX 0.33.0](https://github.com/ml-explore/mlx/releases/tag/v0.33.0)
was released December 18 ([immutable revision](https://github.com/ml-explore/mlx/tree/e3bfb83227c593f289824ee011d1e13e1f44ceb7)).
This dated manual review inspected the released installation, indexing,
quantized backend and compiler sources and selected open MLX-LM diffs.

- [Runtime migration](runtime-compatibility.md#0330-release-specific-correctness-gates):
  macOS 15+/native Python 3.11+ wheel requirements are separate from the
  offline skill contract.
- [Cache indexing](attention-and-kv.md#0330-indexed-cache-write-migration):
  December 20's downstream report exposed a setter-layout migration;
  distinct-value equal-size fixtures matter.
- [INT8 NAX](quantization.md#0330-affine-int8-nax-experiment):
  use the final environment-gated dispatch, not the proposal's API.
- [Backward recomputation](training-and-finetuning.md#0330-compiled-backward-recomputation):
  default-off training experiment, with gradient and state parity.
- Open [batch-cache offset](https://github.com/ml-explore/mlx-lm/commit/330a6f3685ef64c111bfe7dcdad523d85234b5bc)
  and [adapter removal](https://github.com/ml-explore/mlx-lm/commit/8259cd00766f74556fbd4fccc33938b04b18b13a)
  proposals remain review candidates, not released support.

No collector receipt was regenerated and no historical receipt, registry
support declaration or numeric claim was changed. Require actual target
execution, parity and quality, matched measurement and rollback before
adopting any experiment.
