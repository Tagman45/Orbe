# Orbe — Snapdragon Gen 5 / HTP V81

Experimental standalone NPU qualification. Target: Android arm64, SM8850, HTP0. No CUDA, no OpenCL backend for this probe, no scheduler fallback. Original JARVIX and Orbe ALIF-Q10 remain unchanged. The new graph is a discrete integer-valued LIF pilot, not a numerically equivalent port of ALIF-Q10.

## Public source pin and runtime choice

- https://github.com/gat45/ggml-hexagon-op15/tree/bccb4d8cf1a45c032fe3829086c3c0a40d95fc3e
- [AP operation admission](https://github.com/gat45/ggml-hexagon-op15/blob/bccb4d8cf1a45c032fe3829086c3c0a40d95fc3e/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L2977-L3215) and [mapping](https://github.com/gat45/ggml-hexagon-op15/blob/bccb4d8cf1a45c032fe3829086c3c0a40d95fc3e/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L3627-L3691): F32 MUL_MAT, ADD, SUB, MUL, SCALE, CLAMP are admitted under the documented shape/buffer constraints.
- [DSP dispatch](https://github.com/gat45/ggml-hexagon-op15/blob/bccb4d8cf1a45c032fe3829086c3c0a40d95fc3e/ggml/src/ggml-hexagon/htp/main.c#L697-L735) and [unary operations](https://github.com/gat45/ggml-hexagon-op15/blob/bccb4d8cf1a45c032fe3829086c3c0a40d95fc3e/ggml/src/ggml-hexagon/htp/unary-ops.c#L856-L990).
- [Build switches](https://github.com/gat45/ggml-hexagon-op15/blob/bccb4d8cf1a45c032fe3829086c3c0a40d95fc3e/ggml/src/ggml-hexagon/CMakeLists.txt): select `GGML_HEXAGON=ON`, `GGML_HEXAGON_USE_MEMPOOL=OFF` (DSPQueue path). Do not assume the alternate FastRPC mempool implementation has identical CLAMP support. Use matching AP libraries and DSP skel from the same build. No firmware or permission modifications are needed by this source.

The F32 path is a candidate for HVX, not proof of HMX execution. The device name, admission check and success code do not by themselves prove DSP execution.

## Pilot graph

100 active neurons padded to 128, 300 directed nonzero synapses, no self-edges, 20 inhibitory source neurons. Three states per neuron: potential, spike, refractory countdown. 32 consecutive transitions are constructed in one graph; intermediate recurrence stays in backend buffers. The probe uploads initial states, weights and drives, directly submits the graph to HTP0, then reads all states for exact comparison. It does not claim that one graph corresponds to one RPC or that buffers remain resident in VTCM.

The threshold trick is valid only on the integer lattice used here: `clamp(u-(T-1),0,1)` gives a binary event when `u` and `T` are integers. Fractional weights or states require a different threshold implementation. Refractory and padding masks must remain exact. No STDP, learned world model or biological criticality claim in this pilot.

## Host reference (verified)

```sh
cmake -S . -B build-ref -DORBE_REFERENCE_ONLY=ON
cmake --build build-ref
ctest --test-dir build-ref --output-on-failure
```

The host reference deliberately has no backend dependencies and refuses `--htp` with exit 2. CTest validates the exact refusal. The first stimulus failed to distinguish recurrence; the explicit causal control now forces neuron 2 to spike at step 1 only when the recurrence is active.

## Android HTP qualification (not run yet)

Use the SDK/NDK and installed GGML package from the pinned DSPQueue build. Compile and deploy the probe with the normal, authorized Android runtime deployment procedure. In particular, do not mix AP and DSP files from other releases.

```sh
cmake -S . -B build-android \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 \
  -Dggml_DIR=/path/to/android/ggml/cmake
cmake --build build-android
```

Run on the device with the matching libraries available:

```sh
GGML_HEXAGON_NDEV=1 GGML_HEXAGON_PROFILE=1 ./snn_htp_probe --htp
```

The probe requires HTP0 and rejects unsupported graph nodes. It does not instantiate a GGML scheduler. Outputs are poisoned before compute; all 12,288 scalar state values must match the independent reference after execution. `GRAPH_NUMERICAL_PASS device=HTP0` is necessary, not sufficient, for accepting actual HTP dispatch.

Retain raw logs of executed DSP operations, backend identity, SDK/NDK version, firmware/build, binary SHA-256, AP library and skel SHA-256, thermal readings, and returned states. If profiling or backend initialization is unavailable, the device result is OPEN. `compute_sync_ms` covers graph compute plus synchronization, excluding setup, upload and readback. An end-to-end benchmark must report those separately. Do not equate small SNN graph performance with LLM tokens/s.

## Next implementation gates

1. Compile the exact graph with the pinned Android runtime and run CPU graph parity as a diagnostic only; run the strict HTP0 probe and retain real dispatch evidence.
2. Compare 1, 8, 32 and 128 step chunks on device. Measure AP/DSP calls, memory traffic, latency and energy. Retain states between chunks using validated backend buffers; do not transfer the full cortex each step.
3. Implement a fused native Hexagon HVX kernel for the existing ALIF-Q10 integer transition, then test exact parity against Orbe. Keep an explicit separate HMX experiment for larger matrix workloads. Do not advertise HMX if only HVX executes.
4. Add signed sparse synapses and refractory-aware STDP on persistent weights. Verify Dale, sparsity, mask, saturation and silence before benchmarking. Compare against dense recurrence.
5. Attach the real SNN state to Orbe through a versioned telemetry contract. Do not overwrite the current eleven faces or fabricate SNN activity from LLM output. Keep AgentCore on the host as orchestration, not as the SNN engine.
6. Evaluate QNN/QAIRT for supported static blocks only after comparing real execution and numerical parity. See https://docs.pytorch.org/executorch/stable/backends-qualcomm.html .

Status: host arithmetic and failure-path tests passed. Android graph compilation, HTP execution, V81 dispatch trace, device performance, existing ALIF equivalence and full integration remain OPEN.
