# P07 operation

Select baseline1, baseline2, baseline3 or final using the top buttons or keys 1-4. L reloads the selected model and verifies its artifacts. Loading errors clear previous decisions; no production Mock fallback is available.

Camera/C, Image/I and Video/V use the same registered inference adapter. Camera0 is Camo on this workstation. Start/Pause or Space controls processing; Snapshot/S exports the course CSVs and diagnostics; Record/R records annotated video; Q releases the source and worker.

Expected Counts can be edited in the right panel or imported from JSON. Baseline1/2 only support [1,1,1,1,1] and return UNSUPPORTED_COUNTS for other valid orders, with no invented boxes or counts. Baseline3 and Final rejudge cached observations without changing boxes, classes, scores or counts. Confirmed ID0 always forces FAIL.

Final uses the existing H3 + P1 functions, checkpoint and gates. Evidence recovery uses the common reference order to keep observations independent of the requested order, then applies the current order. Arbitrary legal orders are accepted; uncertain geometry remains REVIEW. D opens size diagnostics; [ and ] page through objects. Dimensions remain provisional under the frozen photo calibration. Camo calibration compatibility and physical acceptance remain unverified; an incompatible frame is not silently treated as physically calibrated.

Image decisions derived from rules have a null score; object scores are detector confidences, not calibrated PASS probabilities. Offline software checks do not replace a calibrated live camera test.

Start: python app.py --model final
Batch: python predict.py --input_dir TEST_FOLDER --model final --output_dir NEW_RESULTS --counts_file expected_counts.json

Integration records: outputs/final_production_integration_20261211/
Compare saved CLI outputs without inference: python scripts/verify_final_production.py
