# Runtime compatibility and current MLX capabilities

Reviewed **2026-11-05** against MLX **0.32.4**, released 2026-10-14 at
[`36969c094354086e15d2a327a9c50feb20b9cf11`](https://github.com/ml-explore/mlx/tree/36969c094354086e15d2a327a9c50feb20b9cf11).
This is source/API verification, not execution on the target Mac. Treat 0.32.4
as a conservative source-reviewed floor for the new candidates below, not a
claim about the first version that implemented each feature.

**Release follow-up (2026-11-26):** [MLX 0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5) was released November 25 at [the pinned source revision](https://github.com/ml-explore/mlx/tree/cfc675e9e59cb6ee29a647cf8fe87ef844eff879). For affected paths, apply the additional correctness gates below. The original registry minima remain source-reviewed API floors, not a guarantee that older implementations are free of correctness bugs.

## Contents

- [Resolve the actual runtime](#resolve-the-actual-runtime)
- [Native operation gates](#native-operation-gates)
- [0.32.5 release-specific correctness gates](#0325-release-specific-correctness-gates)
- [0.33.0 release-specific correctness gates](#0330-release-specific-correctness-gates)
- [Quantization format contract](#quantization-format-contract)
- [Metal and M5 boundaries](#metal-and-m5-boundaries)
- [Framework interoperability](#framework-interoperability)
- [Distributed execution](#distributed-execution)
- [Sources and review scope](#sources-and-review-scope)

## Resolve the actual runtime

Record installed package versions, source/build revision when available, macOS,
chip, device/backend, and relevant environment settings in the port plan and
benchmark. Check `mx.is_available(mx.gpu)` and `mx.metal.is_available()` before
calling a path Metal-specific. Use `mx.device_info(mx.gpu)` for device metadata;
its keys vary by backend. A Linux CPU/CUDA test is not Metal validation.

Do not turn a new upstream symbol into a model-support claim. Require the
installed symbol, a small legal-shape execution probe, source-oracle parity,
and a fallback. Keep old runtime support when its existing path still works.
See [core porting](porting-core.md) and [benchmarking](benchmarking.md).

Provide declared target facts to `recommend_optimizations.py --target-profile`
using this shape (replace the example with the actual target):

```json
{
  "schema_version": 1,
  "hardware": {"chip": "Apple M5 Pro"},
  "software": {"mlx": "0.32.4", "macos": "26.2"},
  "capabilities": [],
  "workloads": ["long-context"]
}
```

Version fields use numeric release strings with one to three components.
Unknown, prerelease, development, or locally suffixed versions require review;
do not strip their suffixes to clear a hold. Chip matching accepts whole Apple
M-family labels with optional Pro/Max/Ultra suffixes, but a method must list
each eligible family explicitly. The M5 recipe does not silently authorize M6.
Profile facts are declarations, not device measurements. Runtime holds are
separate from numeric claim holds and survive `--allow-blocked`.

## Native operation gates

| Candidate | Source-reviewed gate | Contract and validation |
| --- | --- | --- |
| `mx.fast.gated_delta_update` | MLX >=0.32.4 and callable present | Match the recurrence, normalization, scaling, state layout and mask semantics; compare both output and final state. |
| `mx.fft.stft` / `mx.fft.istft` | MLX >=0.32.4 and both callables present | Match window values, centering, padding, hop, normalization, complex layout and reconstruction length. |
| Native NAX matmul dispatch | MLX >=0.32.4, M5 target, macOS >=26.2, Metal/build availability | Profile the actual shape/dtype; chip/version eligibility does not establish that a particular call uses NAX. |

The gated-delta implementation accepts `q,k` shaped `[B,T,Hk,Dk]` and `v`
shaped `[B,T,Hv,Dv]`. Its state is **`[B,Hv,Dv,Dk]` in float32**. Follow the
implementation and upstream oracle tests: the binding's state-shape docstring
does not match them. Pass decay in linear space; a log-decay source needs an
explicit conversion. Preserve the model's query scaling outside the primitive.
Test full sequence versus consecutive chunks, nonzero initial state, masks,
grouped heads, and training gradients separately. An API fallback can be
correct without being the fused path. Do not substitute this recurrence for a
Mamba/selective-SSM block or declare every hybrid checkpoint supported.

Native STFT returns complex `(..., n_freq, n_frames)` arrays. Its default window
is rectangular, not a model-specific Hann window. Pass `n_fft` explicitly for
odd-size inverse transforms and `length` when reconstructing a fixed waveform.
Keep the existing frontend oracle until waveform and downstream feature parity
pass; the new primitive does not establish a complete ASR/TTS frontend.

For attention, recheck non-square cached decoding: `mask="causal"` uses
lower-right alignment in this snapshot. Keep grouped K/V heads unexpanded.
`force_fused=True` is a diagnostic option that raises if no fused path exists;
it may trade speed for memory and is not a universal optimization. Compare the
explicit mask reference on unequal query/key lengths before enabling it.

## 0.32.5 release-specific correctness gates

These are source-reviewed migration checks, not automatic package upgrades or
local Metal measurements. Pin both MLX and the model/runtime revision before
changing one variable; preserve a known-good environment and readable oracle.

- **Sliding-window SDPA:** the [0.32.5 Python binding](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/python/src/fast.cpp) adds keyword-only `window_size` (default `-1`, no window; zero invalid). For query position `i + T_kv - T_q`, the window admits keys with absolute position difference strictly smaller than the window. It is not causal by itself; use `mask="causal"` for causal local attention, or an explicit model-specific combined mask. Compare with the [upstream explicit-mask tests](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/python/tests/test_fast_sdpa.py): unequal query/key lengths, grouped heads, boundary keys, additive/boolean masks, sinks and cached continuation. A window mask does not itself evict KV storage. Fall back to explicit masking or the prior cache implementation on disagreement.
- **Gated-delta precision:** [float32 decay and beta](https://github.com/ml-explore/mlx/commit/946077b5f490555d901cec54058d3b08cc797fab) and [per-channel gate indexing](https://github.com/ml-explore/mlx/commit/9e2e8e233187ca3ca9f3d150652f7f462741c85f) fixes are in 0.32.5. Prefer this reviewed release for those affected native paths; do not cast decay/beta to activation dtype merely to save memory. Test scalar and per-channel decay, unequal key/value dimensions, grouped heads, nonzero initial state, masks and repeated chunks against the unfused recurrence; compare final state as well as output. Retain the reference on older or failing builds.
- **Affine quantization:** [the signed-group fix and tests](https://github.com/ml-explore/mlx/commit/32a183e1211b4dfe434b0919dcd8c7709c1fa298) cover all-negative GPU groups. Exercise negative-only, positive-only, mixed, constant and zero groups for each selected bit/group recipe; compare dequantized values, reload and downstream logits/task quality. An old packed artifact does not become correct by upgrading the loader; reconvert from pinned source weights when parity fails.
- **NAX runtime probe:** 0.32.5 exposes [`mx.metal.is_nax_available()`](https://github.com/ml-explore/mlx/commit/5c89894465a9a010bc81109b646207bbfed84c4d). Check the callable exists, Metal is available, and the probe returns true before treating NAX as available. False or missing means retain ordinary dispatch. Even true does not prove a particular shape/dtype uses a NAX kernel; record the actual device, build, OS, shape, precision and dispatch evidence.
- **NumPy interop:** [the same-width dtype fix](https://github.com/ml-explore/mlx/commit/59cf1adcd830772b72966ccd865ca8f4551897c0) requires matching source/destination dtype for zero-copy adoption. Test int32-to-float32 value conversion (not reinterpretation), same-dtype sharing, and rejection with `copy=False` when conversion is required. Use an explicit copying conversion or reject the path on mismatch.

After correctness, compare cold/warm latency, prefill/decode or training
phase, peak memory and quality on the same workload and hardware. Revert the
runtime or disable the affected optimization if the agreed gates fail. A
release fix is not a promoted performance claim.

## 0.33.0 release-specific correctness gates

Reviewed December 24, 2026: [MLX 0.33.0](https://github.com/ml-explore/mlx/releases/tag/v0.33.0)
was released December 18 at [the pinned revision](https://github.com/ml-explore/mlx/tree/e3bfb83227c593f289824ee011d1e13e1f44ceb7).
The [installation guide](https://github.com/ml-explore/mlx/blob/e3bfb83227c593f289824ee011d1e13e1f44ceb7/docs/src/install.rst) requires native
Python 3.11+ and macOS 15+ for Apple Silicon PyPI wheels. The release drops
prebuilt macOS 14, Ubuntu 22.04 and Python 3.10 binaries; source builds are
a separate path, not evidence of a compatible wheel. Linux wheels require
glibc 2.39+. Keep offline skill Python support separate from MLX execution
support. Do not upgrade an engine's pinned MLX dependency independently;
verify native-extension and wheel compatibility.

- Mixed scalar/array indexed assignments now follow the getter's
  NumPy-style advanced-axis order; see [cache writes](attention-and-kv.md#0330-indexed-cache-write-migration).
- Affine INT8 NAX is an opt-in dispatch with geometry, dtype and device
  restrictions; see [quantization](quantization.md#0330-affine-int8-nax-experiment).
- Compiler recomputation is experimental and default-off; see
  [training](training-and-finetuning.md#0330-compiled-backward-recomputation).
  Released code does not establish local parity, quality or speed.

## Quantization format contract

Use the exact recipe supported by the pinned runtime, not the label “4-bit”.

| `mode` | Legal `group_size` | Legal `bits` | Per-group scale | Quantization bias |
| --- | --- | --- | --- | --- |
| `affine` | 32, **64 default**, 128 | 1, 2, 3, **4 default**, 5, 6, 8 | Same dtype as input | Yes |
| `mxfp4` | 32 | 4 | E8M0 | No |
| `mxfp8` | 32 | 8 | E8M0 | No |
| `nvfp4` | 16 | 4 | E4M3 | No |

`mx.quantize` requires rank >=2 and a last dimension divisible by the group
size. It returns three arrays for affine and two for floating formats. Preserve
mode, grouping, packed weights, scales and any NVFP4 global scale through
conversion/reload. Do not unpack every mode into `(weight, scale, bias)`.

`nn.quantize(..., quantize_input=True)` applies only to supported Linear paths
with `nvfp4` or `mxfp8`; select Linear modules explicitly. `mx.qqmm` quantizes
its input on the fly and is distinct from weight-only `mx.quantized_matmul`.
Measure that overhead and quality separately. One-bit affine availability does
not demonstrate a useful one-bit checkpoint or a trained ternary-model port.
Use [quantization](quantization.md) for exclusions and quality gates.

## Metal and M5 boundaries

M5 GPU Neural Accelerators are GPU matrix hardware, separate from the Neural
Engine. MLX's NAX path also depends on OS and build availability; builds may
disable it with `MLX_METAL_NO_NAX`. Prefer native operations before writing a
TensorOps kernel. Keep an M1-M4-compatible path and measure prefill and decode
independently; Apple’s M5 measurements do not transfer to another chip/workload.

WWDC26 describes quantized TensorOps, scale planes, and cooperative-tensor
matmul inputs. Some of those interfaces require macOS/iOS 27. Treat them as
Metal SDK capabilities, not evidence that every MLX Python custom kernel can
use them. Check SDK/OS availability, layout compatibility and alignment before
a custom implementation; retain its earlier-OS fallback.

Keep the default safe custom-kernel math mode for masks and special values.
Only try `compile_options={"math_mode": "relaxed"}` or `"fast"` after testing
NaN/Inf and masked rows. See [compile and kernels](compile-and-kernels.md).
For a strict float32 oracle, inspect reduced-precision matrix dispatch and
Winograd behavior as described in [core porting](porting-core.md).

## Framework interoperability

In this snapshot, `mx.asarray` / `mx.from_dlpack` can reuse a non-private Metal
buffer; `copy=False` requires sharing and fails when a copy is needed.
`mx.array` copies. The documented PyTorch >=2.12 ordinary MPS path uses shared
storage; verify the actual buffer/runtime rather than promising universal
zero-copy conversion. A NumPy bridge is a separate, potentially copying path.

DLPack does not synchronize pending Metal work. Complete work in the producer
before consuming the imported array:

```python
# torch_tensor is an already-created, trusted MPS tensor.
torch.mps.synchronize()
mlx_array = mx.asarray(torch_tensor)

mx.eval(mlx_array)
torch_view = torch.as_tensor(mlx_array)
```

Keep ownership/lifetimes valid and forbid external mutation during MLX use.
Do not place host conversions in an autodiff path: external work is not tracked
by MLX. Cast BF16 captures to float32 before NumPy export. Verify shape, dtype,
strides and values for each boundary; interop sharing is not parity evidence.

## Distributed execution

Use distributed execution only for a measured capacity/throughput need. Keep
rank count, topology, per-rank versions, shard map and collective time in the
benchmark. Distinguish depth/pipeline splits from width/tensor splits.

JACCL requires Thunderbolt 5 RDMA, macOS >=26.2 and a fully connected mesh in
the reviewed guide. Recovery-mode RDMA enablement and network reconfiguration
are operator setup, not automatic porting steps. TCP ring, MPI and CUDA NCCL
have different contracts; do not infer JACCL from a generic distributed import.

Initialize the requested backend strictly and verify the expected group size:
`mx.distributed.init(strict=True, backend="jaccl")`. With the default `any`
and non-strict behavior, failed setup can become a singleton group; that must
not be reported as successful distributed execution.

Leave `MLX_METAL_FAST_SYNCH` unset for the baseline. Apple's October 2026 blog
uses it, but the pinned MLX guide warns of deadlocks/GPU hangs and recommends
leaving it off. A blog invocation does not override the runtime warning.
Roll back on parity failure, unexpected singleton execution, hangs, or a gain
erased by communication. Never infer speedup from fitting more parameters.

**Token-row splitting experiment (December 17, 2026):** the open
[Muse Spark proposal](https://github.com/ml-explore/mlx-lm/commit/79e2bb2726530479d26508d57ad27c1a8dcb6773)
uses sum-scatter and all-gather to avoid replicated per-token computation
during tensor-parallel prefill. Its source probes collective support on
every rank at the same point; it keeps the remainder rows replicated and
does not enable token splitting for pipeline parallelism, training or
small decode workloads. Do not copy its row/head thresholds as general
hardware limits. Check rank agreement, non-divisible row counts, exact
shard ownership, per-expert normalization before combine, changed
floating-point reduction order and cached continuation. Its separate
blocked-window path excludes quantized and left-padded caches; test mask
and absolute positions at chunk/window boundaries. Compare single-node
and existing collective paths with matched hardware, rank count, transport,
tokens, weights and quality, counting all collective time and peak memory.
Disable the candidate on unsupported collectives, mismatch, hang or a
regression in the complete workload.

## Sources and review scope

All MLX links below pin the same 0.32.4 commit; registry records beginning
`mlx-0324-` record the affected guide/method and source-only claim boundary.

- [Device and NAX gates](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/device.cpp), [fast API](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/python/src/fast.cpp), [gated-delta implementation](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/fast.cpp) and [oracle tests](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/python/tests/test_fast_gated_delta.py).
- [Spectral API](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/python/src/fft.cpp), [quantization API](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/python/src/ops.cpp) and [quantized layers](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/python/mlx/nn/layers/quantized.py).
- [Interop guide](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/docs/src/usage/numpy.rst), [distributed guide](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/docs/src/usage/distributed.rst) and [strict initialization](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/python/src/distributed.cpp).
- [Apple M5 article, 2025-11-19](https://machinelearning.apple.com/research/exploring-llms-mlx-m5), [WWDC26 Metal tensors](https://developer.apple.com/videos/play/wwdc2026/330/), and [Apple distributed inference, 2026-10-15](https://machinelearning.apple.com/research/mlx-distributed-inference): hardware/approach context only; no local performance claim.
