# Quantization

## Quantization is a model change

Do not treat file-size reduction as proof of usable acceleration. MLX performance depends on supported kernels, matrix shapes, group size, bit width, packing, dequantization, and workload.

## Baseline sequence

1. Establish FP16/BF16/FP32 parity.
2. Identify memory- versus compute-bound stages.
3. Quantize only eligible linear/projection modules.
4. Keep embeddings, output heads, norms, small matrices, sensitive recurrent/state modules, and codec/vocoder layers in higher precision until tested.
5. Evaluate quality and speed per recipe.
6. Add KV/state quantization separately.

## Weight-only options

Use framework/library-supported affine or floating low-bit modes first. Test at least one conservative baseline (for example 8- or 6-bit where available) and common 4-bit settings before lower or mixed precision.

Current MLX quantization modes include `affine`, `mxfp4`, `mxfp8`, and `nvfp4`, with mode-specific group-size, bit-width, scale, and bias behavior. For `mlx.nn.quantize`, activation/input quantization through `quantize_input=True` is limited to supported Linear-layer paths such as `nvfp4` and `mxfp8`; do not generalize it to embeddings, norms, convolutions, or arbitrary modules.

Use the [versioned format table](runtime-compatibility.md#quantization-format-contract)
to validate exact grouping, bit width, scale type and return arity. Treat
weight-only `quantized_matmul` and input-quantizing `qqmm` as different recipes.
Select supported modules explicitly; preserve scale metadata and round-trip
the actual packed checkpoint. A newly supported bit width does not establish
usable quality, a compatible external packing format, or hardware acceleration
on every Mac. Keep a conservative higher-precision fallback.

MLX-Audio documents `affine`, `mxfp4`, `mxfp8`, and `nvfp4` conversion modes plus 3/4/6/8-bit recipes. Its size-reduction guidance is source-reported and should remain tied to the documented model family and recipe. TTS needs listening and speaker/prosody checks; STT needs WER/CER and timestamp checks.

For every recipe record:

- bits and format;
- group size;
- scale/bias layout;
- module predicate/exclusions;
- original dtype;
- calibration method if any;
- packing/runtime version;
- quality and performance metrics.

## Re-profile after lowering the matmul

Low-bit matrix multiplication can move the bottleneck instead of removing it.
After quantizing a large projection, re-profile adjacent normalization,
activation, cast, reshape, and materialization costs. Try MLX native fast
operations and `mx.compile` on a stable region before a custom kernel. Treat
GEMM epilogue fusion as a Metal-specific experiment only after the profile
shows intermediate reads/writes or launches dominate; NVIDIA CUTLASS visitor,
tile, register, and Tensor Core designs are not MLX implementations.

The benchmark must cover the whole repeated block and the end-to-end workload,
not only the quantized matmul. Roll back when the surrounding operations erase
the gain, layout/packing work dominates, or a fused path changes accumulation
or output quality beyond tolerance.

## Quantization-aware distillation

When post-training quantization fails a representative task-quality gate,
quantization-aware distillation is an experimental model-training option, not
a supported conversion shortcut. Require explicit opt-in before execution.

A credible experiment needs:

- a frozen full-precision teacher and pinned source/student revisions;
- fake quantization whose format, group scaling, activation policy, and module
  exclusions correspond to the intended real MLX inference recipe;
- a differentiable straight-through or equivalent gradient path through the
  simulated quantizer;
- task-appropriate teacher/student and source-objective losses;
- evaluation through the exported real MLX quantized kernels;
- latent/intermediate checks plus representative perceptual, language, audio,
  or task-quality metrics and an end-to-end latency/memory receipt.

Training loss alone is not a quality gate. The NVFP4 QAD paper and fal's
diffusion adaptation (`paper-2601-20088` and
`fal-ideogram-v4-serving-2026-07-09`) are research evidence; neither proves
that the recipe transfers to an MLX model or Apple Silicon workload.

## Mixed-bit policies

Allocate precision by measured sensitivity, not parameter name folklore. Candidate signals include layerwise output error, Hessian/activation statistics, outlier magnitude, task-quality ablation, and module size. A mixed recipe must be deterministic and versioned.

## Rotation and activation quantization

Hadamard/learned rotations and activation quantization can reduce outliers but require additional transforms and compatible kernels. MLX exposing a Hadamard primitive does not by itself prove end-to-end benefit. Treat QuaRot/SpinQuant-style methods as experiments until implemented and benchmarked on the target.

## Audio-specific exclusions

Often-sensitive components include:

- codec codebooks and distance/search paths;
- final waveform projections;
- normalization and gain controls;
- transposed-convolution or Fourier decoder stages;
- speaker/style encoders;
- duration/pitch predictors;
- small conditioning projections;
- streaming state with accumulated error.

Quantize one subsystem at a time. Listen and measure boundary artifacts, clipping, intelligibility, speaker similarity, and RTF.

## KV/state quantization

Measure quality versus context/stream duration and include quantize/dequantize overhead. Keys and values may need different precision. Preserve recent/sink/global state where the method requires it.

Treat adaptive bit allocation, RoPE-aware key allocation, hardware-aware grouping, and FP4/FP8-style KV cache formats as research candidates until the target MLX runtime has compatible packing, attention, and dequantization paths. A paper result on CUDA, AMD, or another serving stack is not an MLX performance claim.

For MoE, quantize experts separately from routers, shared expert gates, norms, and small projections. `gather_qmm` is the native indexed quantized path to investigate after loop parity, but small routed groups can lose the theoretical memory-bandwidth benefit.

## NVFP4 tensor scale gate

The merged December 9 [MLX source](https://github.com/ml-explore/mlx/commit/2e16d349189b335e3934f7d36db54229a093940f)
adds the optional float32 weight `global_scale` argument to
`mx.quantized_matmul(..., mode="nvfp4", global_scale=...)`. This is not
established by MLX 0.32.5 release metadata. Confirm the exact installed
binding and perform a real target-device probe with known packed weights;
do not silently drop, fold twice or cast away the scale. Keep tensor scale,
group scale, activation scale and affine bias distinct.

Check vector and matrix workloads, transposed and non-transposed weights,
unaligned/partial tiles, broadcast batches and FP16/BF16/FP32 against
independently decoded reference weights. Reject malformed scale shape/dtype
or non-finite outputs rather than inferring a packing convention. Measure
matched end-to-end quality, latency and peak memory including conversion and
fallback costs. Retain a verified existing quantized/dequantized path when
the binding is absent or any parity or workload gate fails.

## Quantized publication gate

Publish only with the unquantized source revision, exact recipe, exclusions, converter/library version, representative quality results, benchmark metadata, and a clear statement that performance varies by Mac and workload.

For a local, non-promotable comparison of an already-supported `mlx_lm`
conversion against its bf16 reference, use
[`scripts/quant_quality_gate.py`](../scripts/quant_quality_gate.py) and follow
the measured boundary in
[`quantization-quality-gate.md`](quantization-quality-gate.md). Its output is a
user diagnostic only and must not be ingested into the sealed claims or receipt
pipeline.

## 0.33.0 affine INT8 NAX experiment

The [released Metal backend](https://github.com/ml-explore/mlx/blob/e3bfb83227c593f289824ee011d1e13e1f44ceb7/mlx/backend/metal/quantized.cpp)
uses `MLX_ENABLE_INT8_QMM=1` rather than assuming the preliminary PR's
proposed Python keyword exists. The inspected dispatch is non-batched affine
weights, BF16 activations, 4/6/8-bit codes, group size at least 64, N and K
multiples of 64, activation offset multiple of 16, M at least 32, a tile/core
occupancy gate and runtime NAX availability. These are revision-specific
conditions, not generic Metal limits. Internally quantizing activation groups
to signed INT8 changes numerical behavior even with identical packed weights.

Use separate fresh processes with the switch off/on. Confirm actual dispatch,
not just the chip or environment. Compare with the same weight-only path
and a higher-precision oracle, including extreme activation magnitudes,
scales/biases, all eligible bit widths, sliced inputs and rows around the
dispatch boundary. Check task quality and cached logits, measure prefill,
decode, end-to-end latency and transient peak memory with matched model,
chip, OS, runtime, dtype and workload. Disable the flag on any prerequisite,
quality or objective failure. [#4802](https://github.com/ml-explore/mlx/pull/4802)
contains author-reported experiments on a developing implementation, not
portable speedup claims or locally measured results.

## NVFP4 expert adapter-fusion gate (December 31, 2026)

The open December 27 [MLX-LM #2220](https://github.com/ml-explore/mlx-lm/pull/2220)
([reviewed revision](https://github.com/ml-explore/mlx-lm/commit/5b7a60c2d789235d5aabedaaf00c28b5070932fc))
identifies a scale-loss path in `LoRASwitchLinear.fuse` when the quantized
expert layer has `global_scale`. Its proposed fix dequantizes each expert
with its own scalar tensor scale, then enables global scaling in
`to_quantized` when exporting packed weights. Confirm the exact installed
API and scale representation; never broadcast one expert's scale across all
experts or apply it twice. Do not assume that re-quantization preserves packed
bytes exactly; it must preserve numerical behavior within a predeclared
recipe tolerance. Use a zero-adapter identity test with unequal non-unit
expert scales, a nonzero adapter versus an independently dequantized
reference, routed and unrouted experts, and both dequantized and re-quantized
exports with reload. Check metadata and full model quality before publication.
The proposal's reported validation is layer-level, not full-checkpoint
or locally reproduced evidence. Compare matched checkpoint/adapter, precision,
routing, device/runtime, conversion time, peak memory and inference workload.
Keep the original checkpoint and unfused adapter path if any gate fails.
