# Stage 3 Formal Comparison - Final38

## Protocol

Stage3 Final38 is the formal independent test set. Training, parameter fitting and model selection use the recorded development and validation partitions. The test roster was fixed before the paired run. Frozen Baseline3 v2 is the Reference System and H3 + P1 is the Improved Pipeline.

| Condition | Images / scene IDs | PASS | FAIL |
| --- | ---: | ---: | ---: |
| Normal | 30 | 15 | 15 |
| Crowded | 4 | 2 | 2 |
| Edge | 4 | 2 | 2 |
| Total | 38 | 19 | 19 |

The set contains 188 annotated objects, including 11 non-catalogue objects in 10 scenes. IDs 1-ID5 each have expected count one; ID0 is forbidden. Both systems use identical images, GT, expected counts, calibration and scoring. [Dataset and fixed roster](../../../../datasets/mechanical_components_v2/stage3_final/README.md) / [Configuration](run_config.json)

## Results

| Metric | Frozen Baseline3 v2 | H3 + P1 |
| --- | ---: | ---: |
| Overall Accuracy | 34/38, 89.47% | 35/38, 92.11% |
| Normal Accuracy | 29/30, 96.67% | 30/30, 100.00% |
| Crowded Accuracy | 2/4, 50.00% | 2/4, 50.00% |
| Edge Accuracy | 3/4, 75.00% | 3/4, 75.00% |
| Correct PASS / Correct FAIL | 15 / 19 | 16 / 19 |
| False PASS / False FAIL / REVIEW | 0 / 1 / 3 | 0 / 1 / 2 |
| Decision coverage | 92.11% | 94.74% |
| Decided-sample accuracy | 97.14% | 97.22% |
| FAIL Precision / Recall / F1 | 95.00% / 100.00% / 97.44% | 95.00% / 100.00% / 97.44% |
| Five-class count-vector accuracy | 36/38, 94.74% | 36/38, 94.74% |
| Offline Median / P95 | 857.15 / 1118.33 ms | 857.27 / 1199.08 ms |

All-input accuracy includes REVIEW. The paired gain is one additional correct PASS, or 2.63 percentage points calculated from unrounded values. The original predictions and metrics remain the reporting source. [Image metrics](metrics_summary.csv) / [Object metrics](object_metrics.csv) / [Counting metrics](counting_metrics.csv)

Object results are identical for both systems, using same-class one-to-one matching at IoU >=0.50.

| Class | TP / FP / FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| ID0 | 11 / 3 / 0 | 78.57% | 100.00% | 88.00% |
| ID1 | 34 / 0 / 0 | 100.00% | 100.00% | 100.00% |
| ID2 | 34 / 0 / 2 | 100.00% | 94.44% | 97.14% |
| ID3 | 37 / 0 / 0 | 100.00% | 100.00% | 100.00% |
| ID4 | 34 / 1 / 1 | 97.14% | 97.14% | 97.14% |
| ID5 | 35 / 0 / 0 | 100.00% | 100.00% | 100.00% |

All 10 scenes containing ID0 were rejected. Edge has no true ID0 instance in this set. Exact target-count vectors are correct on 30/30 Normal, 2/4 Crowded and 4/4 Edge scenes. ID0-ID5 Count MAE is 0.07895, 0, 0.05263, 0, 0 and 0.

## Engineering interpretation

H3 restored A179 from REVIEW to a correct PASS by supplying washer geometry and clearing the remaining 1,340 foreground pixels. H3 was attempted on two images and took over on one. P1 had no invocation. Normal improved, while Crowded and Edge remained unchanged. H003 is still a False FAIL caused by a diameter rejection; H025 retains incomplete boundary evidence and foreground residual; H053 retains a borderline diameter decision. [Paired cases](paired_cases.csv) / [Detailed evidence](per_image_results.csv)

H3 + P1 is the selected final research configuration. Production integration and live acceptance remain pending. P1's separate Val80 gain is documented in the [ablation study](../../../../docs/stage3/research_evidence.md). Its targeted stress test is optional engineering validation.

The offline measurements include synchronised YOLO inference, geometry, foreground, auxiliary processing and final decisions. They exclude loading, decoding, exports, camera capture and GUI rendering. Median overhead is 0.13 ms and P95 overhead is 80.75 ms. The run used an RTX 4060 Laptop GPU, PyTorch 2.7.1+cu126 and Python 3.11.14. Paired-process peak RSS was 1562.11 MiB and allocated CUDA memory 80.61 MiB. [Execution receipt](execution_receipt.json)

## Outputs and reproduction

Use this directory for Stage 3 Report Sections 7, 8 and 10 and presentation figures. The original `reference/` and `improved/` directories each contain images.csv, objects.csv and counts.csv. The full inference evidence remains in [inference_trace.jsonl](inference_trace.jsonl).

Run the following from the project root to reproduce the paired evaluation in a new directory.

```powershell
.\.venv311\Scripts\python.exe -B scripts/stage3/evaluate_stage3_final.py
```

Restore Final38 images, the G01 background, the U-Net checkpoint and the five dataset_v002 provenance files listed by the frozen model manifests. Use `--check-data-only` to verify availability before inference. [Reference freeze](../../../../docs/stage3/reference_improved/frozen_reference_manifest.json) / [Improved freeze](../../../../docs/stage3/reference_improved/frozen_improved_manifest.json)

Presentation figures are generated from these saved CSVs. [Condition accuracy](figures/condition_accuracy.png) / [Decisions](figures/decisions.png) / [Offline latency](figures/offline_latency.png) / [Output manifest](output_manifest.json)

## Complete research handoff

Final38 is the formal Stage 3 test reference. The handoff also preserves the complete research sequence.

| Research stage | Reports and decisions | Actual outputs and visuals |
| --- | --- | --- |
| Frozen baselines and comparison | [Baseline comparison](../../../../results/dataset_v2_baseline_comparison/) | [Three-model raw results](../../../../results/p08_stage2_final/) |
| Traditional geometry and calipers | [Baseline3 study](../../../../results/baseline3_v2_experiment/) | [Size repair and A/B/C evidence](../../../../results/baseline3_v2_experiment/size_caliper_v3/) |
| Manual contour Oracle | [Oracle report](../../../../docs/stage3/geometry_oracle/oracle_report.md) | [Original predictions, masks and comparisons](../../geometry_oracle/) |
| U-Net pilot, architecture comparison and training | [Training study](../../../../docs/stage3/unet/experiment_v002_report.md) | [Runs, curves, checkpoints and mask comparisons](../../../../outputs/stage3/unet/runs/) |
| Complete E0-E4 system ablation | [Ablation report](../../../../docs/stage3/unet/system_ablation_report.md) | [Per-image evidence](../../unet_system_ablation/) |
| Screw refinement | [S2 study](../../../../docs/stage3/unet/s2_screw_refinement/report.md) | [Refinement outputs](../../../../outputs/stage3/unet/s2_screw_refinement/) |
| Measurement calibration and intervals | [Feasibility](../../../../docs/stage3/unet/interval_feasibility_report.md) | [Measurement studies](../../../../docs/stage3/unet/measurement_calibration/) |
| Geometry-aware methods and washer intervals | [Geometry study](../../../../docs/stage3/unet/geometry_aware_optimization/report.md) | [Washer interval outputs](../../../../docs/stage3/unet/washer_interval_optimization/) |
| Geometry recovery, H3 and P1 | [Research evidence and literature](../../../../docs/stage3/research_evidence.md) | [H3](../../../../docs/stage3/unet/inner_hole_optimization/) and [P1 ablations](../../../../docs/stage3/unet/semantic_background_subtraction/) |
| Instance ownership | [O0-O4 report](../../../../docs/stage3/reference_improved/instance_ownership/method_comparison.md) | [Per-instance tables and overlays](../../../../docs/stage3/reference_improved/instance_ownership/) |
| Final38 formal comparison | [Current report](report.md) | [Predictions](paired_cases.csv), [figures](figures/) and [source hashes](output_manifest.json) |
| Decisions and implementation | [Decision records](../../../../review/) | [Source](../../../../src/), [experiment scripts](../../../../scripts/stage3/) and [frozen configurations](../../../../config/) |

The portable handoff folder is `outputs/stage3_research_handoff_20261210/`. It mirrors repository paths and contains the actual local-only assets, dataset files and model artifacts alongside Git-tracked material. Its `handoff_manifest.csv` records every copied file, SHA256, size and Git tracking status. Open this report inside the handoff folder to follow the relative links. Literature links point to the original online sources. Historical command logs retain their original execution paths; the handoff manifest provides the portable file locations.
