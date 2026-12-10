# Stage 3 Delivery Readiness

The formal comparison uses Stage3 Final38, Frozen Baseline3 v2 and H3 + P1. Course requirements follow [Project-Man.pdf](../../Project-Man.pdf). The existing training, development and selection records support the protocol status below.

| Item | Status | Evidence and next action |
| --- | --- | --- |
| Independent Test Protocol | COMPLETED | YOLO Train360/Val80 and U-Net split_v002 have no Final38 member overlap. Recorded size fitting and H3/P1 development tables exclude Final38. The frozen model-selection inputs are Val80 and Stage2 Test30. Final38 sampling uses ground truth and seed42, followed by fixed-configuration evaluation. [Data](../../datasets/mechanical_components_v2/stage3_final/README.md) / [Research and selection records](research_evidence.md) |
| Formal offline evaluation | COMPLETED | 38 images, 188 GT objects, paired predictions, condition metrics, detection, counting and processing latency. [Outputs](../../results/stage3/stage3_final/20261210-seed42/report.md) |
| Research source and adaptation | COMPLETED | Local contour segmentation, geometric verification, quality gates, ablations and rejected alternatives are traceable. [Research evidence](research_evidence.md) |
| Decision records | PARTIAL | Both records fit one A4 page at 11 pt. The surviving Stage 2 draft and original missing-record note are preserved. The original acceptance limits remain unspecified. [Stage 2](../../review/decision_stage2.md) / [Final](../../review/decision_final.md) |
| Final GUI and batch integration | PARTIAL | H3 + P1 is selected. Production `final` remains NOT_READY. Connect it to the shared adapter, expose four model IDs and verify legal work-order changes. [Registry](../../config/model_registry.json) |
| Required output contract | PARTIAL | The research outputs preserve the measurements. Submission exports still need the full model ID, score interpretation, non-catalogue count and per-image work-order fields. Use the course score-ordered matcher; its counts agree with the saved Final38 metrics. [Evaluator](../../src/evaluator.py) |
| Camera setup and paired live performance | NOT_RUN | Complete geometry/scale and operating-condition acceptance, then measure at least 20 fresh frames per system from frame availability to display-update call. [Live procedure](../live_benchmark.md) |
| Final reproducibility package | PARTIAL | Include all model artifacts, G01, Final38 images/annotations, source, requirements, raw predictions and commands. Verify all submitted model IDs in a clean environment. [Output handoff](../../results/stage3/stage3_final/20261210-seed42/report.md) |
| Group report and presentation | PARTIAL | Assemble the supplied template, 12 sections and at most 15 pages. Include rig photographs and a backup demonstration video. Use `AI Project Stage 3 Material Group XX`. |
| Individual submissions | MISSING | Each member submits their own report of at most two pages and separate confidential contribution feedback. |
| Final session | NOT_RUN | On 16 December bring the printed report, rig, camera, computer, power, models and backup video. Prepare 5-minute presentation, 4-minute questions and 8-minute live demonstration. |

## Report and presentation handoff

| Section | Status | Material |
| --- | --- | --- |
| 1. Engineering Purpose and Final System | PARTIAL | Add final rig photograph and confirmed operating conditions. |
| 2. Frozen Baselines and Chosen Reference | COMPLETED | [Frozen models](../../config/model_registry.json) and [baseline results](../../results/p08_stage2_final/README.md). |
| 3. Data, Annotations and Independent Test Protocol | COMPLETED | [Final38](../../datasets/mechanical_components_v2/stage3_final/README.md), fixed roster, GT, work orders and protocol checks. |
| 4. Research Source and Adaptation | COMPLETED | [Research source-to-code mapping](research_evidence.md). |
| 5. Hypothesis and Decision Record Revisions | PARTIAL | [Initial record](../../review/decision_stage2.md) and [final record](../../review/decision_final.md), with original criteria provenance retained. |
| 6. Actual Implementation and Advice Audit | COMPLETED | [Implementation and advice evidence](research_evidence.md). Add production integration version when ready. |
| 7. Controlled Results and Difficult Conditions | COMPLETED | [Formal outputs and figures](../../results/stage3/stage3_final/20261210-seed42/report.md). |
| 8. Failures and Alternative Explanations | COMPLETED | A179 recovery and remaining H003/H025/H053 cases, plus controlled negative trials. |
| 9. Live Performance and Resource Trade-offs | NOT_RUN | Offline costs are available; add the paired camera results after setup acceptance. |
| 10. Final Decision, Limitations and Next Action | COMPLETED | [Final decision](../../review/decision_final.md). |
| 11. Reproducibility and Contributions | PARTIAL | Verify transferable files and member-confirmed contributions. |
| 12. LLM Use | PARTIAL | Use the existing advice example and member-confirmed tool-use statements. |

## Implementation and next handoff

Complete the Final registry and adapter in `config/model_registry.json`, `src/model_registry.py` and `src/p07_bridge.py`. Expose it in `app.py` and `src/p07_dashboard.py`, and reuse it from `src/inference/batch.py`. Verify same-frame work-order invariance, ID0 precedence, error handling, GUI/batch agreement and the prescribed CSV schema. Then record paired live performance using the calibrated rig.

The next handoff uses the completed offline outputs and figures. Additional independent-test collection and repeated dataset independence audits are not scheduled. Targeted P1 hole-residual stress testing is optional engineering validation. Optional mAP, damage detection, conveyors, extra algorithms and team-specific test labels are outside the mandatory delivery list.
