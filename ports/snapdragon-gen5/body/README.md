# Orbe Body — Snapdragon / Android (prototype)

Native body model and control contract, separate from the archived NVIDIA JARVIX and the stable browser renderer. Target: Android 29+, compileSdk 35, Kotlin, HTP0 for the SNN. No root requirement, no privileged OEM bypass, no arbitrary Binder transaction, no shell command interface.

## Files and integration

- `BodyPolicy.kt`: pure policy, 31 capability IDs, hardware snapshot, qualified SNN mode selection, runtime readback, native consent gate.
- `BodyPolicyTest.kt`: independent JVM checks, including invalid data, missing DSP evidence, fallback, memory, thermal, power, stale snapshots, reconfiguration, and approval replay.
- `AndroidBody.kt`: Android memory, thermal status, battery, power saver, storage, SoC/model/build, app-visible CPU count, sensors and package inventory; worker performance hints through ADPF; explicit OEM UI launch adapter.
- `AiCoreHost.kt`: per-feature runtime checks and actual public ML Kit task calls for English summary, French proofreading and rewriting. OCR/translation/O+Connect UI handoff is not an inference receipt. Foreground-only, exact native confirmation, no automatic model download.
- `manifest-queries.xml`: merge the queries into host manifest. Camera/microphone observation does not request or grant permissions.

Host integration: add these Kotlin sources to a native Android application (Nexus is one candidate). Use the pinned ML Kit dependencies from the public Nexus build: `com.google.mlkit:genai-summarization:1.0.0-beta1`, `genai-proofreading:1.0.0-beta1`, `genai-rewriting:1.0.0-beta1`, `org.jetbrains.kotlinx:kotlinx-coroutines-guava:1.8.1`. Connect `AiCoreHost.onResume/onPause` to the real foreground lifecycle, run `inspect/invoke` in the Activity's foreground coroutine on Main, cancel outstanding calls on pause, and expose approval only through a native confirmation UI. Do not expose a JavaScript interface for approvals. The current native source is not an APK or a complete WebView integration.

## Hardware control

Call `AndroidBody.snapshot()` on the host. Unknown measurements stay null. SoC/model names and package presence do not prove accelerator execution. CPU count means app-visible processors, not a measured per-core clock. Android's RAM figures are kernel-accessible and available memory; storage free is the app filesystem, not UFS bandwidth. Thermal status is global, not DSP temperature. Use an authorized native runtime/profile adapter for GPU/NPU identity, memory traffic, HTP session, VTCM and dispatch trace.

`reconcile` consumes the existing SNN vote (100/200/300), a fresh hardware snapshot, explicit limits and measurements for the exact artifact/dynamics/device build. Only HTP0 modes with parity, real DSP trace, measured peak allocation and p95 step time can be selected. A health gate pauses; economy mode may reduce a running mode; no vote cannot start a stopped cortex. A successful apply requires matching runtime readback. The HTP qualification probe next door is a LIF pilot, not proof for the production ALIF-Q10 cortex. Do not add a qualification until its native SNN engine is measured. A trusted `SnnRuntime` implementation remains required; no mock is used in production. Serialize control ticks and runtime operations. The 4 ms/pas example in tests is the existing Orbe demo policy, not a measured HTP limit. Set reserves and limits from calibrated measurements and user settings. ADPF hints request a duration for the app's own current worker, not a fixed frequency or override of thermal controls.

## Capability semantics

`UNKNOWN`/`PRESENT`/`DOWNLOADABLE`/`DOWNLOADING`/`READY`/`UNAVAILABLE`/`REFUSED`/`ERROR` are distinct. A visible package is not ready. Only a fresh actual API/execution check can support READY. A successful UI launch does not prove a translation or OCR result. The model may suggest a request but may not grant permissions or its own confirmation. Sensitive payloads are passed only after trusted native approval of the exact request, not stored in logs. The caller must handle the returned data locally and respect the lifecycle.

AICore Prompt, image description, embeddings, decisions, ASR, speech translation and TTS are catalogued but have no adapter in this version. OEM AIUnit text/vision/translation/ASR/TTS/summary, AIMemory, AIWriter, Omni, dictaphone summary, OSense, Oiface, ORMS and GameOpt are also catalogued without invented API access. AIUnit has a package observation only. A future adapter must use an authorized versioned API and validate its function on the device; a failed authorization stays refused. The catalog is a starting taxonomy, not an exhaustive OEM function inventory. No unrestricted hardware/system control is provided.

## Public references

- https://developers.google.com/ml-kit/genai/ — device support and APIs; runtime checks remain decisive.
- https://developers.google.com/ml-kit/genai/proofreading/android — unlocked bootloader limitation.
- https://developer.android.com/reference/android/app/ActivityManager.MemoryInfo
- https://developer.android.com/reference/android/os/PowerManager
- https://developer.android.com/reference/android/os/PerformanceHintManager
- https://developer.android.com/training/package-visibility
- https://github.com/gat45/nexus-hexora/tree/7b645630fa617c1728f2d51e3e01114ebd7b680a — public source of task API signatures and manifest visibility.
- https://github.com/Tagman45/Orbe/blob/f6406d66d5567b1f59ac7712fe994529a3729643/docs/AGENT_SNN.md — existing SNN vote and reference conditions.

## Test and open gates

`kotlinc BodyPolicy.kt BodyPolicyTest.kt -include-runtime -d body-test.jar && java -jar body-test.jar`

Host policy tests pass. Android sources have not been built with the SDK/AARs, and no phone is attached. Actual package/feature statuses, HTP qualification, native Orbe renderer integration, complete OEM adapter coverage and device measurements remain OPEN. The tests use fake runtime state only to validate the controller. No claim of Android or NPU execution.
