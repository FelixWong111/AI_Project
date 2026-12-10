# Mechanical Component Inspection

The production application provides three frozen baselines and the selected Final H3 + P1 adapter. The selected Stage 3 research configuration is H3 + P1, compared with Frozen Baseline3 v2 on the formal independent test set, Stage3 Final38.

## Models and work orders

| ID | Method | Output |
| --- | --- | --- |
| baseline1 | HOG, StandardScaler and MLP | Fixed-order image classification |
| baseline2 | Frozen ResNet18 features and logistic regression | Fixed-order image classification |
| baseline3 | YOLO11n, size_repair_v2 geometry, foreground and counting | Boxes, classes, counts and inspection decisions |
| final | Frozen H3 + P1, real YOLO and U-Net C seed123 | Production GUI/CLI adapter; physical camera acceptance pending |

The production [registry](config/model_registry.json) fixes model versions and SHA256. Baseline1/2 support only ID1-ID5 counts [1,1,1,1,1]. Other valid vectors return UNSUPPORTED_COUNTS with null predictions. Baseline3 supports all legal five-class vectors. ID0 is always forbidden. The shared default work order is in [inspection.json](config/inspection.json). Ground truth is kept separate from inference inputs.

## Formal Stage 3 evaluation

Final38 contains 30 Normal, 4 Crowded and 4 Edge scenes, with 19 PASS and 19 FAIL. The Independent Test Protocol and formal offline evaluation are COMPLETED. The existing records identify separate training, fitting and model-selection inputs.

| Metric | Frozen Baseline3 v2 | H3 + P1 |
| --- | ---: | ---: |
| Accuracy | 89.47% | 92.11% |
| False PASS | 0 | 0 |
| REVIEW | 3 | 2 |
| Five-class count-vector accuracy | 94.74% | 94.74% |

Use the [formal report, figures and raw outputs](results/stage3/stage3_final/20261210-seed42/report.md) for the report and presentation. The archived paired research evaluator below belongs to its recorded source revision and preserves its original source-hash checks. Current production integration is verified with predict.py and scripts/verify_final_production.py; no frozen research receipts are rewritten.

```powershell
.\.venv311\Scripts\python.exe -B scripts/stage3/evaluate_stage3_final.py
```

Add `--check-data-only` to verify files without inference. [Data layout](datasets/mechanical_components_v2/README.md) and [Final38 inputs](datasets/mechanical_components_v2/stage3_final/README.md) specify the paths to restore after downloading images. Git retains metadata and model artifacts. Dataset images are shared separately.

## Environment and application

The verified baseline environment uses Python 3.11.14, PyTorch 2.7.1+cu126, Torchvision 0.22.1+cu126 and Ultralytics 8.3.236. Restore the model artifacts and data before running. Existing virtual environments can be reused.

```powershell
.\.venv311\Scripts\Activate.ps1
python -m pip check
python app.py --model final
python app.py --model baseline3 --camera 0 --capture-backend dshow
```

Camera0 is the Camo input on this workstation. The application supports Camera, Image and Video, model buttons, Start/Pause, Snapshot and Record. [UI operations](docs/ui_operations.md)

## Batch and earlier results

```powershell
python predict.py --input_dir datasets/mechanical_components_v2/public/stage2_test/images --model baseline3 --output_dir outputs/baseline3_unique --counts_file datasets/mechanical_components_v2/configs/expected_counts_stage2_test.json
```

[Stage 2 results](results/p08_stage2_final/README.md) preserve the three-model comparison. [Research evidence](docs/stage3/research_evidence.md) links the selected changes to their implementation and ablations. [Final decision](review/decision_final.md) gives the engineering rationale.

Current Final batch command (use a new output directory):

```powershell
python predict.py --input_dir TEST_FOLDER --model final --output_dir RESULTS --counts_file expected_counts.json
```

Integration checks and original CLI outputs: `outputs/final_production_integration_20261211/`. All-input acceptance includes REVIEW; the existing evaluator also reports a separate decided-only subset.

## Remaining delivery work

Final GUI/CLI integration and course-format exports passed software acceptance. Next verify the calibrated camera setup, measure both systems on at least 20 fresh frames each, and assemble the report, rig photographs, backup video and reproducibility package. Targeted P1 stress testing is optional engineering validation. [Delivery status](docs/stage3/delivery_readiness.md)

Offline latency is reported separately from live frame-to-display latency. The photo calibration applies to its recorded geometry. [Camera and timing requirements](docs/live_benchmark.md)

Before submission, inspect the Git diff and model artifacts. Dataset images and environments remain ignored. The [historical baseline handoff](docs/p07/final_handoff.md) retains the earlier setup and reproducibility evidence.
