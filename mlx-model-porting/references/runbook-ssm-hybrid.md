# Runbook: state-space, recurrent, and hybrid models

## Contents

- [Applies to](#applies-to)
- [Architecture fingerprint](#architecture-fingerprint)
- [Source oracle checkpoints](#source-oracle-checkpoints)
- [Weight conversion](#weight-conversion)
- [Minimal MLX path](#minimal-mlx-path)
- [Scaffolder support boundary](#scaffolder-support-boundary)
- [Parity traps](#parity-traps)
- [Modern hybrid state gate](#modern-hybrid-state-gate)
- [Optimization ladder](#optimization-ladder)
- [Parallel-scan promotion gate](#parallel-scan-promotion-gate)
- [Checkpointed training memory gate](#checkpointed-training-memory-gate)
- [Completion gates](#completion-gates)

## Applies to

Mamba/Mamba2, RWKV, RecurrentGemma, Jamba, Zamba, DeltaNet/linear-attention, Kimi-linear, LFM-style and other recurrent/SSM/attention hybrids.

## Architecture fingerprint

Document each layer type and sequence:

- convolutional state and kernel width;
- recurrent/SSM state shape and update equations;
- discretization, scan, gates, and normalization;
- attention layers mixed into the stack;
- chunked parallel training path versus recurrent inference path;
- state initialization/reset and dtype;
- position handling and cache/state sharing;
- fused upstream kernels whose math must be reconstructed.

## Source oracle checkpoints

For a single layer capture:

1. projected/gated inputs;
2. convolution state before/after update;
3. SSM parameters after input dependence;
4. one-step recurrent state update;
5. chunk/scan output;
6. gate/output projection;
7. attention cache for hybrid layers;
8. full-sequence versus recurrent outputs.

## Weight conversion

- map packed projections with explicit split order;
- preserve convolution orientation and padding;
- preserve A/B/C/D or equivalent parameter transforms;
- verify log/exponential parameterizations;
- preserve per-head/group state dimensions;
- distinguish training-only fused packing from canonical weights;
- map layer-type schedule exactly.

## Minimal MLX path

1. Write a readable one-step recurrence.
2. Verify it against source for several steps.
3. Write a full-sequence loop oracle.
4. Compare source parallel/chunk path to the loop oracle.
5. Assemble hybrid stack with explicit state object.
6. Add generation/reset/save/reload.
7. Only then implement vectorized scan or custom kernel.

## Scaffolder support boundary

`scripts/scaffold_port.py` supports one deliberately narrow, synthetic-only
`minimal_selective` variant for pure SSM recurrence tests. The required identity
fields are `ssm_variant="minimal_selective"`, `model_type` equal to `mamba` or
`mamba2`, and `architectures` exactly `['MambaForCausalLM']` or
`['Mamba2ForCausalLM']`, respectively. Beyond those identity fields, the
allowed computation fields are `d_model`, `d_state`, `d_conv`, `expand`,
`n_layer`, `vocab_size`, `rms_norm_eps`, convolution bias, and embedding tying.
The block uses a direct per-channel dt, token-dependent B/C, `A=-exp(A_log)`,
and exact zero-order-hold input discretization `dt * exprel(dt*A)` with a
guarded analytic limit at zero.

This support does not imply Mamba, Mamba2, RWKV, RecurrentGemma, Griffin,
Jamba, or Zamba checkpoint compatibility. Attention-mixed layer schedules fail
closed. The checked-in tests compare MLX with an independent NumPy recurrence
and check full-sequence versus carried-state equivalence on deterministic FP32
fixtures. Upstream torch-mamba or
checkpoint parity remains a separate completion gate.

## Parity traps

- off-by-one state update;
- convolution state rolled in wrong direction;
- continuous-to-discrete parameter transform mismatch;
- state initialized in wrong dtype/device/value;
- packed projection split order;
- chunk boundary state not carried;
- source fused kernel uses numerically stabilized formulation;
- hybrid layer schedule differs from simple periodic assumption;
- cache/state accidentally copied each token.

## Modern hybrid state gate

[Qwen3-Next](https://qwen.ai/blog?id=qwen3-next) combines Gated DeltaNet and
attention; [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791v1) separates erase
and write gates. Treat such variants as different recurrences and checkpoint
schemas, not aliases for the synthetic `minimal_selective` scaffold. Record
gate axes, Q/K normalization, convolution history, recurrent accumulation
dtype, and the configured layer schedule from the actual source revision.

Build a layer-indexed state manifest. Distinguish token-indexed attention
history, fixed-size recurrent state, convolution buffers, and absolute offsets.
For every optimized prefill/decode pair, compare both emitted outputs and the
terminal state under these execution schedules:

- all tokens at once, one token at a time, and unequal chunk partitions;
- chunks ending before/at/after the scan or convolution boundary;
- nonzero initial state and a long continuation after save/restore;
- mixed sequence lengths with source-equivalent padding and reset behavior;
- branching prefixes and speculative rejection followed by replay.

The last-token logit alone is insufficient: a wrong terminal state may only
surface later. Keep recurrence state and sensitive decay/gate math in the
source's required precision while testing lower-precision projections. If an
optimization changes update order, use predeclared tolerances and long-context
task checks; do not loosen tolerances after seeing the candidate's error.

State width is independent of SIMD width. The open December 12
[MLX-LM SSM proposal](https://github.com/ml-explore/mlx-lm/commit/1f54ad02cc7be059a238fc8831052723428cc480)
illustrates a fixed 32-lane loop dropping remainder entries (or every entry
for widths below 32). Compare the single-step kernel and sequential/scan
oracle with nonzero state for widths 16, 31, 32, 33, 48, 64 and irregular
supported widths. Check every terminal-state entry and repeat for determinism,
then test multi-step continuation and masked batches. Benchmark aligned and
unaligned widths separately on the same device/runtime, including dispatch
and state traffic. Keep the verified reference path for unsupported widths
or any correctness/quality/objective failure.

## Optimization ladder

1. Keep recurrent state in MLX arrays and avoid host extraction.
2. Preallocate/update state without concatenation.
3. Compile the one-step recurrent cell with explicit state.
4. Use chunked/parallel path for prefill and recurrent path for decode.
5. Evaluate native scan/vectorization primitives.
6. Write a custom Metal scan only after a correct loop and end-to-end profile.
7. Quantize large projections first; keep recurrence parameters/state high precision initially.
8. Combine with attention cache optimizations only for hybrid attention layers.

## Parallel-scan promotion gate

The July 2026 [K-Search MLX study](https://bair.berkeley.edu/blog/2026/07/29/cuda-to-mlx-k-search/)
reports Mamba prefill improvements over a sequential baseline. Use that result
to investigate a measured prefill bottleneck, not to predict single-token
decode gains or speedups over a newer optimized baseline.

Derive the associative composition from the precise recurrence before choosing
a scan. The elementwise affine pair composition used for a scalar/diagonal
recurrence is not a drop-in implementation of a matrix-valued delta rule.
Preserve update order, initialization, masking, and source stabilization; real
arithmetic associativity does not imply bitwise floating-point equivalence.
Test non-power-of-two lengths, partial tiles, empty/short chunks when supported,
and the state schedules above. Compare against the best installed native path
and the loop oracle. Retain the loop/native fallback when correctness, memory,
or end-to-end prefill fails; keep prefill and decode dispatch independent.

## Checkpointed training memory gate

A chunked recurrence may have exact forward output yet retain a growing
backward graph of recomputed states. The [MLX #4907 proposal](https://github.com/ml-explore/mlx/pull/4907)
(opened November 17, 2026; [reviewed commit](https://github.com/ml-explore/mlx/commit/bbc8c5d0c17b375bc4534e53ed8c740e573400ac))
proposes **both** an incoming-cotangent gate and a VJP-completion barrier.
It was unmerged, with CPU tests but no verified Metal execution at review.

Compare parameter, initial-state and per-step-input gradients with an
independent unchunked oracle. Sweep growing lengths, unequal chunk divisions,
all-input versus subset-only gradients, and repeated backward passes. Measure
synchronized process peak plus MLX active/cache memory after controlled
warmup; compare growth slopes, not just a single absolute allocation.
Gradient equality alone does not establish bounded memory. Keep the prior
correct training implementation as fallback on numerical error, growing
peak memory, or end-to-end training regression on the target Apple device.

## Completion gates

- full-sequence and recurrent execution agree;
- arbitrary chunk partitions produce the same output/state;
- reset and batch state behavior pass;
- long sequences remain numerically stable;
- performance report distinguishes prefill scan from recurrent decode;
- custom scan has fallback and odd-length tests.

## Grouped gated RMS normalization (December 31, 2026)

The open December 25 [MLX-LM #2217](https://github.com/ml-explore/mlx-lm/pull/2217)
([reviewed revision](https://github.com/ml-explore/mlx-lm/commit/fa31ea562b4e67c48d0bdd0ec284fad1a2ac59af))
changes Mamba2's gated RMS normalization to reshape the last dimension into
groups of `intermediate_size // n_groups`, normalize each group without
the affine weight, flatten, then multiply by the original per-channel weight.
The [pinned Transformers source](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/mamba2/modeling_mamba2.py#L57-L63)
is the reference named by the proposal. Verify grouping, gate order,
epsilon, dtype and affine layout against the actual source model; do not
generalize this ordering to every SSM. Include unequal group magnitudes,
nonuniform weights and nonzero gates, one and multiple groups, invalid
non-divisible configurations, full/chunked/one-token execution and terminal
state parity. Match the same checkpoint, runtime and workload for
prefill/decode latency, peak memory and long-context quality. Use the
source-equivalent unfused groupwise implementation or stop the port if
parity fails; do not silently change the architecture to one group.

## Speculative acceptance state ownership (December 31, 2026)

[vLLM Metal #1758](https://github.com/vllm-project/vllm-metal/pull/1758)
merged December 29 ([merge revision](https://github.com/vllm-project/vllm-metal/commit/ae3489b09eaf7774b53bfd8ff87507bb16e37a30)).
Its GDN acceptance re-scan uses the prefill kernel even when each request
keeps only one row; ordinary decode updates the pool in place, while
speculative verification/re-scan returns pending state from the depth-zero
pool. This removes the previous deferred decode route. Treat this as
a revision-specific state ownership contract, not permission to mutate the
authoritative recurrent pool before acceptance. Keep original packed span
offsets when selecting accepted rows, validate unique allocated slots and
publish recurrent/convolution state only for the committed prefix.
Test all-first-reject, mixed acceptance lengths, all-accepted, cancellation,
slot reuse and consecutive rounds; compare every state component and later
logits against sequential replay. Explicitly compare one-token deferred
prefill with normal one-token decode across supported compute/state dtypes.
Pin the runtime/kernel revision and record matched acceptance distribution,
batch shapes, context, state traffic, latency and peak memory. If the
prefill equivalence or isolation gate fails, disable speculation and return
to verified ordinary decode rather than attempting to trim recurrent state.
