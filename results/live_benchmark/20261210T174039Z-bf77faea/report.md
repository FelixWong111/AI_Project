# Live camera performance comparison

Run status: COMPLETED_WITH_ERRORS; camera 0; mode formal.
Primary report data: realtime_comparison.csv. Processing-only values in summary.csv are secondary.
Camera lifecycle: {'open_attempts': 1, 'successful_opens': 1, 'releases': 1, 'reconnects': 0, 'events': [{'action': 'open_attempt', 'perf': 134585.0079647, 'backend': 700}, {'action': 'opened', 'perf': 134585.7081939, 'backend': 'DSHOW', 'width': 1280, 'height': 720}, {'action': 'release', 'perf': 134590.7050812}]}. Startup readiness: {'timeout_seconds': 30.0, 'required_consecutive_frames': 3, 'skipped_black_frames': 1, 'valid_probe_frames': 3, 'status': 'READY', 'elapsed_seconds': 0.7957741999998689}.
Live latency starts at FrameProvider available_at and ends after GPU completion, P07 rendering, imshow and waitKey return.
This includes scheduling age, preprocessing, inference and postprocessing. Exposure/phone transport before frame availability and physical monitor scan-out are excluded.
A shared camera remains open. Readiness probes and warmup do not enter measured statistics. No file/image input is accepted.
Only successful fresh-frame attempts enter latency statistics. FAIL and REVIEW are successful business outcomes. Errors remain in the frame log; retry attempts are bounded.
P95 uses numpy.percentile(method=linear). Repeated pixel hashes are reported, not silently replaced.
Requested resolution is not measured resolution. See actual_resolutions and capture_events.csv for delivered dimensions and capture FPS.
A measured table does not establish physical calibration acceptance. Computational/no-display runs are not formal live measurements.

| Model | Valid frames | Startup black skips | Processing Median ms | Processing P95 ms | Live Median ms | Live P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline1 | 0 | 0 | N/A | N/A | N/A | N/A |
| baseline2 | 0 | 0 | N/A | N/A | N/A | N/A |
| baseline3 | 0 | 0 | N/A | N/A | N/A | N/A |
| final | 0 | 0 | N/A | N/A | N/A | N/A |

Errors: ["baseline1: AttributeError: 'NoneType' object has no attribute 'get'", "baseline2: AttributeError: 'NoneType' object has no attribute 'get'", 'baseline3: ValueError: Baseline3 full-size latency NOT_VERIFIED: capture geometry does not match calibration; do not benchmark a skipped size branch', 'final: ValueError: Baseline3 full-size latency NOT_VERIFIED: capture geometry does not match calibration; do not benchmark a skipped size branch']
