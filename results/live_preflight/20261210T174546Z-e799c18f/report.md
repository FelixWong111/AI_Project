# PREFLIGHT_ONLY - NOT_VALID_FOR_OFFICIAL_LATENCY - CALIBRATION_NOT_VERIFIED

Run status: COMPLETED; camera 0; mode preflight.
Primary report data: realtime_comparison.csv. Processing-only values in summary.csv are secondary.
Camera lifecycle: {'open_attempts': 1, 'successful_opens': 1, 'releases': 1, 'reconnects': 0, 'events': [{'action': 'open_attempt', 'perf': 134891.1908782, 'backend': 700}, {'action': 'opened', 'perf': 134891.8694383, 'backend': 'DSHOW', 'width': 1280, 'height': 720}, {'action': 'release', 'perf': 134898.7042288}]}. Startup readiness: {'timeout_seconds': 10.0, 'required_consecutive_frames': 3, 'skipped_black_frames': 1, 'valid_probe_frames': 3, 'status': 'READY', 'elapsed_seconds': 0.782939400000032}.
Live latency starts at FrameProvider available_at and ends after GPU completion, P07 rendering, imshow and waitKey return.
This includes scheduling age, preprocessing, inference and postprocessing. Exposure/phone transport before frame availability and physical monitor scan-out are excluded.
A shared camera remains open. Readiness probes and warmup do not enter measured statistics. No file/image input is accepted.
Only successful fresh-frame attempts enter latency statistics. FAIL and REVIEW are successful business outcomes. Errors remain in the frame log; retry attempts are bounded.
P95 uses numpy.percentile(method=linear). Repeated pixel hashes are reported, not silently replaced.
Requested resolution is not measured resolution. See actual_resolutions and capture_events.csv for delivered dimensions and capture FPS.
A measured table does not establish physical calibration acceptance. Computational/no-display runs are not formal live measurements.

| Model | Valid frames | Startup black skips | Processing Median ms | Processing P95 ms | Live Median ms | Live P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline1 | 5 | 0 | 4.323 | 5.357 | 16.000 | 16.413 |
| baseline2 | 5 | 0 | 27.413 | 36.632 | 38.937 | 48.732 |
| baseline3 | 5 | 0 | 12.596 | 12.888 | 23.416 | 25.198 |
| final | 5 | 0 | 15.729 | 19.152 | 26.943 | 30.871 |

Errors: []
