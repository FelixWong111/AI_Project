# Live Processing Latency Benchmark

Purpose: compare the configured P07 baselines on newly read Camo camera frames.
Run status: **COMPLETED_WITH_ERRORS**. Camera 0. Configured warm-up / measured frames per model: 10 / 100.
CPU: Intel(R) Core(TM) i7-14650HX. GPU: [{'index': 0, 'name': 'NVIDIA GeForce RTX 4060 Laptop GPU'}].
Software: {'numpy': '1.26.4', 'torch': '2.7.1+cu126', 'torchvision': '0.22.1+cu126', 'opencv-python': '4.10.0.84', 'ultralytics': '8.3.236', 'scikit-learn': '1.9.1'}.

Models run sequentially. Warm-up samples are excluded. Actual devices, resolutions, model identities, active configuration and calibration are in run_config.json.
Timing: perf_counter starts after selecting a fresh read and draining prior GPU work; ends after infer, postprocessing, final business decision, result validation and GPU completion synchronization. Loading, warm-up, camera waiting, hashing, progress printing and file export are excluded.
This is NOT exposure-to-display or end-to-end latency. Phone exposure, Camo transmission and GUI rendering are excluded.
NumPy median; P95 percentile method=linear; population standard deviation ddof=0. Processing FPS=1000/mean processing milliseconds, not capture/display throughput.
PASS, FAIL and REVIEW are completed processing samples. ERROR and unsupported work orders are failures. Coverage=completed samples/(acquired samples + camera-read failures + wait timeouts); processing coverage uses acquired samples only. Failed-processing durations remain in frame_latency.csv but do not enter successful-processing statistics.

| Model | New reads | Completed | Failed attempts | Coverage | Median ms | P95 ms | Mean ms | Processing FPS | >=20 evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline1 | 0 | 0 | 0 | 0.0% | N/A | N/A | N/A | N/A | INSUFFICIENT |
| baseline2 | 100 | 100 | 0 | 100.0% | 24.402 | 27.611 | 24.591 | 15.092 | MET_NEW_READ_PROTOCOL |
| baseline3 | 0 | 0 | 0 | 0.0% | N/A | N/A | N/A | N/A | INSUFFICIENT |

Actual capture resolutions and devices: {'baseline1': {'device': 'cpu', 'actual_resolutions': [], 'error': 'RuntimeError: Black camera input; connect/unlock Camo and show the physical rig before benchmarking'}, 'baseline2': {'device': 'cpu', 'actual_resolutions': [[1280, 720]]}, 'baseline3': {'device': 'cuda:0', 'actual_resolutions': [], 'error': 'RuntimeError: Black camera input; connect/unlock Camo and show the physical rig before benchmarking'}}
Per-model decision status support: {'baseline1': {}, 'baseline2': {'FAIL': 100}, 'baseline3': {}}

## Failures and limitations
See per-frame errors, decision reasons and complete capture-attempt log. Skipped successful camera reads are logged but are not benchmark samples.
Unique FrameProvider read IDs and a post-previous-processing arrival barrier prevent application-cache reuse. They do not prove unique phone exposures: OpenCV/Camo can replay frozen pixels. Repeated pixel hashes are reported without discarding samples; an entirely identical stream cannot establish fresh-image evidence.
Baseline3 must be size_verified. Geometry may be skipped by its real calibration/measurement guards; geometry_measured_frames and calibration diagnostics disclose this. Such timing is the current configured pipeline, NOT proven full physical-metrology workload or functional compliance.
At least 20 successfully processed new reads are necessary. NOT_VERIFIED_IDENTICAL_PIXELS, interrupted/incomplete runs or unsuitable physical conditions require further evidence. No accuracy or official held-out Test evaluation is performed.
Run errors: ['baseline1: RuntimeError: Black camera input; connect/unlock Camo and show the physical rig before benchmarking', 'baseline3: RuntimeError: Black camera input; connect/unlock Camo and show the physical rig before benchmarking']

Display-enabled timing starts at FrameProvider packet.available_at and ends after the actual P07 render, imshow and waitKey calls, including GPU completion synchronization. It excludes exposure/transport before frame availability and physical monitor refresh.
Live Median/P95 and observed_sample_fps are in summary.csv. The latter uses the actual selected-sample time span, not reciprocal model latency. Capture FPS is recorded by FrameProvider in capture_events.csv.
