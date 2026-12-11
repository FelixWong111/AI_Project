# Stage3 Final38

Final38 is the formal independent Stage 3 test set. Training, parameter fitting and model selection use the recorded development and validation partitions. The fixed test roster and the selected Reference and Improved configurations are used for the paired evaluation.

| Condition | Images / scene IDs | PASS | FAIL |
| --- | ---: | ---: | ---: |
| Normal | 30 | 15 | 15 |
| Crowded | 4 | 2 | 2 |
| Edge | 4 | 2 | 2 |
| Total | 38 | 19 | 19 |

Version `stage3_final_v1_seed42` fixes 188 object annotations and the all-one work order for IDs 1-ID5. ID0 is always forbidden. The set includes 11 ID0 instances in 10 scenes. The seed42 construction and source hashes remain in [freeze.json](freeze.json).

Run `git lfs pull` to download `images/` with the original filenames. LabelMe files are in `annotations/`. Use [image ground truth](ground_truth_images.csv), [object ground truth](ground_truth_objects.csv), [manifest](stage3_manifest.csv) and [expected counts](expected_counts.json) for evaluation.

From the project root, run `python -B scripts/check_delivery.py` for current release and frozen data checks without inference. Use the production CLI reproduction commands in the [root README](../../../README.md). The archived research evaluator retains its original source-revision checks. [Formal results](../../../results/stage3/stage3_final/20261210-seed42/report.md)
