# Live camera performance test

After physical setup and matching calibration acceptance, close app.py and check the actual phone view in Camo.

```powershell
.\.venv311\Scripts\python.exe -B scripts/benchmark_live.py --camera 0 --capture-backend dshow --models baseline3 final --frames 100 --warmup 20 --display
```

Use --models baseline1 baseline2 baseline3 final for all four systems. Selection order is respected. --width and --height request the calibrated resolution; actual delivered dimensions are logged separately. The current photo calibration is not automatically valid for 1280x720 Camo.

## One camera session

Open once, perform one bounded readiness check, then load/warm up/measure each model. The independent capture thread stays alive during model loading; unused reads are discarded. Model switches do not restart the source or renegotiate resolution. Camera readiness and per-model inference warmup are separate.

--init-timeout 30 --ready-frames 3 bounds startup. --frame-timeout 15 bounds fresh-frame waits. Actual connection/read failures permit at most --max-reconnects 3 retries. Recovery and all failures are recorded. If the retry budget is exhausted, fix Camo and rerun in a new run directory; previous results are preserved, not silently merged.

Ctrl+C or Q saves partial results and closes the source. A driver blocked inside native open/read produces a bounded shutdown-join error: stop the Camo stream and restart the process. Python cannot safely force a blocked native driver call to return.

## Timing and freshness

Primary live latency: FrameProvider available_at through preprocessing, inference, postprocessing, GPU completion, P07 rendering and imshow/waitKey return. Scheduling delay after availability is included. Earlier phone exposure/transport and physical monitor scan-out are excluded. Processing-only time is secondary.

Model loading/switch timing is separate. Startup, model warmup, hashing and export do not enter formal sample latency. Read IDs increase and availability must follow the prior iteration/load barrier. Identical pixels in a static scene are informational, not proof of reused read IDs.

FAIL/REVIEW count as completed business outcomes. Errors remain logged; subsequent new reads fill the successful-frame target up to --max-attempt-factor 3 times that target. No saved-image or cached-frame fallback exists. Formal calibration mismatch fails explicitly. No geometry attempts means full geometry workload performance is not verified.

## Outputs

A fresh results/live_benchmark/<run_id>/ contains:

- realtime_comparison.csv: English live Median/P95 comparison for P08 Section 9.
- frame_latency.csv and <model>_frame_latency.csv: individual samples, statuses and failures.
- summary.csv: complete statistics; NumPy linear P95, population standard deviation.
- capture_events.csv: all read events, actual resolution/backend and capture-thread FPS.
- model_transitions.csv: loading/switch records, outside sample latency.
- run_config.json: command, hardware, devices, model sizes/versions, calibration/configuration, camera open/release/reconnect counts and events.
- report.md: short English comparison and run record.

Observed throughput uses actual elapsed spans. 1000/mean processing latency is theoretical serial capacity, not sustained capture/display FPS. Physical acceptance remains separate.

Legacy --mode computational --models baseline1 baseline2 baseline3 is diagnostic only and cannot substitute for Final acceptance. --no-display is also diagnostic.

## Software checks

python -m unittest discover -s tests -p test_benchmark_live.py uses simulated drivers/models and temporary output folders. These verify lifecycle, freshness, errors and exports, not real performance. GUI model switching retains its source, clears old predictions, and rejects camera frames older than model-load completion.

## Connectivity preflight and live calibration

Preflight (no official latency table):

```powershell
.\.venv311\Scripts\python.exe -B scripts/benchmark_live.py --preflight --camera 0 --capture-backend dshow --models baseline1 baseline2 baseline3 final --frames 5 --warmup 3 --display
```

Results go to results/live_preflight/<run_id>/, tagged PREFLIGHT_ONLY, NOT_VALID_FOR_OFFICIAL_LATENCY, CALIBRATION_NOT_VERIFIED. Safe production mismatch decisions remain intact. YOLO/safe decisions and model loading can be checked without running trusted geometry, U-Net recovery or P1; these unexercised branches are not certified by preflight. Baseline1/2 calibration metadata is null by design.

The frozen photo scale is 35.7584464442507 px/mm at 3024x4032; G01 is also 3024x4032. Live Camo is currently 1280x720. YOLO uses an aspect-preserving 640 input; geometry uses original-frame ROIs, U-Net uses 192/256 ROIs, and foreground diagnostics use 756x1008. Those network/diagnostic sizes are not pixel-to-mm calibration coordinates. The existing runtime guard compares original frame size to the loaded calibration; matching size alone does not establish matching physical setup.

Existing p06_measure_candidate.py only supports recorded historical photo ROIs. scripts/calibrate_live.py supplies a small interactive live-ruler capture/point-picking workflow, not a new visual algorithm or full lens calibration.

1. Fix camera/lens/zoom/crop, height, focus, exposure and lighting. Put the ruler on the measurement plane. Changing these later invalidates the profile. Disable camera auto-framing. Keep objects/ruler positions away from the on-screen help text.
2. Capture into a new folder:

```powershell
.\.venv311\Scripts\python.exe -B scripts/calibrate_live.py capture --output config/live/lab_camo_720 --camera 0 --width 1280 --height 720 --capture-backend dshow
```

Press X for an axis-horizontal ruler, Y for an axis-vertical ruler. Reposition the ruler independently and press 1 (centre), 2 (upper left), 3 (upper right), 4 (lower left), 5 (lower right) for validation. Remove all objects/ruler, retain identical camera/light settings, press B for the empty background. Q finishes. Images are original decoded pixels; an existing image is never overwritten.

3. Fit using the actual known tick spans selected in each image. Enter the real spans in mm and the locally agreed ruler-check error budget. The budget is not a manufacturing tolerance. In each image click two tick centres, Enter to accept, R to reset, Esc to cancel:

```powershell
$Xmm = [double](Read-Host 'Horizontal selected ruler span (mm)')
$Ymm = [double](Read-Host 'Vertical selected ruler span (mm)')
$CheckMm = [double](Read-Host 'Independent selected span used in ALL five check photos (mm)')
$CheckErrorMm = [double](Read-Host 'Agreed ruler-check maximum error (mm)')
.\.venv311\Scripts\python.exe -B scripts/calibrate_live.py fit --output config/live/lab_camo_720 --x-mm $Xmm --y-mm $Ymm --check-mm $CheckMm --max-check-error-mm $CheckErrorMm --conditions 'REPLACE with actual lens, zoom, distance, plane and lighting settings' --confirm-fixed-setup
```

Fit writes profile.json and p07_live.json only after all five independent ruler checks pass. Review estimated_mm/error_mm, point coordinates and evidence hashes. No instructor-approved, caliper-validation or physical-part acceptance flag is set. If checks fail, realign the rig/check distortion or recapture; do not enlarge the error budget merely to pass.

4. Both interfaces load the same explicit live profile:

```powershell
.\.venv311\Scripts\python.exe -B app.py --model final --camera 0 --config config/live/lab_camo_720/p07_live.json
# Close the GUI before benchmarking.
.\.venv311\Scripts\python.exe -B scripts/benchmark_live.py --config config/live/lab_camo_720/p07_live.json --camera 0 --capture-backend dshow --models baseline1 baseline2 baseline3 final --frames 100 --warmup 20 --display
```

The shared adapter applies only the independently measured scale and new background. Frozen photo files, weights and size bands stay unchanged. Source hashes and frame dimensions are still checked; edited/deleted live evidence blocks loading. Before formal testing, verify known correct kits, missing/extra parts, ID0 and real sizes on this rig. Ruler consistency is not caliper truth or proof of the empirical size rules' live accuracy.
