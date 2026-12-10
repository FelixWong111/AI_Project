"""Finish existing handoff copies and build verified writing/reproduction ZIPs.

No model loading, evaluation or source-data changes are performed.
"""
from pathlib import Path
from urllib.parse import unquote
import csv
import hashlib
import json
import re
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / 'outputs/stage3_research_handoff_20261210'
LIGHT = ROOT / 'outputs/stage3_research_materials_20261210'
STATE = ROOT / 'outputs/stage3_handoff_archives_state.json'
EXCLUDED = {'clean_env', 'clean_wheelhouse', 'clean_mirror_wheels', '__pycache__',
            '.pytest_cache', '.matplotlib', 'development_cache', 'node_modules'}
TEXT = {'.md', '.txt', '.csv', '.json', '.jsonl', '.yaml', '.yml', '.py', '.toml', '.ini'}
VISUAL = {'.png', '.jpg', '.jpeg', '.svg', '.pdf'}
LINK = re.compile(r'(!?)\[([^\]\n]*)\]\(([^()\n]+)\)')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_state(state):
    STATE.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def clean_path(path):
    return not any(p in EXCLUDED or p.startswith('.venv') for p in path.parts)


def sync_full():
    rows = read_csv(FULL / 'handoff_manifest.csv')
    inventory = {r['path']: r for r in rows if clean_path(Path(r['path']))}
    tracked = set(subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT)
                  .decode('utf-8').split('\0'))
    candidates = [ROOT / r for r in inventory if Path(r).suffix in TEXT]
    candidates += [ROOT / n for n in ('PROGRESS.md', 'scripts/stage3/finalize_research_handoff.py')]
    for folder in ('results/live_benchmark', 'results/live_benchmark_computational',
                   'results/audits', 'tools'):
        candidates += [p for p in (ROOT / folder).rglob('*') if p.is_file()
                       and clean_path(p.relative_to(ROOT))]
    for source in set(candidates):
        if not source.is_file():
            continue
        rel = source.relative_to(ROOT).as_posix()
        digest = sha(source)
        target = FULL / rel
        if rel not in inventory or digest != inventory[rel]['sha256']:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            assert sha(target) == digest, rel
            inventory[rel] = dict(path=rel, bytes=source.stat().st_size,
                                  sha256=digest, git_tracked=rel in tracked)
    write_csv(FULL / 'handoff_manifest.csv', [inventory[k] for k in sorted(inventory)])
    return inventory


def eligible(rel, path):
    if not clean_path(rel) or path.stat().st_size > 30 * 2**20:
        return False
    if rel.suffix.lower() not in TEXT | VISUAL:
        return False
    if rel.parts[0] == 'outputs':
        if rel.parts[:3] != ('outputs', 'stage3', 'unet'):
            return False
        if 'final_intake_20261206' in rel.parts:
            return rel.suffix in TEXT
        if 'evaluations' in rel.parts:
            pos = rel.parts.index('evaluations')
            if rel.parts[pos+1] not in {'A_123', 'B_123', 'C_123', 'pilot_1205'}:
                return rel.suffix in TEXT
    elif rel.parts[0] in {'data', 'datasets', 'models', 'archive'}:
        return rel.suffix in TEXT
    return True


def create_light(inventory):
    LIGHT.mkdir(exist_ok=True)
    paths = set()
    for rel in inventory:
        source = FULL / rel
        if eligible(Path(rel), source):
            paths.add(rel)
    # Resolve file links, including isolated original images used by a report,
    # without copying complete raw-image directories or model binaries.
    pending = list(paths)
    while pending:
        rel = pending.pop()
        source = FULL / rel
        if source.suffix != '.md':
            continue
        for match in LINK.finditer(source.read_text(encoding='utf-8-sig', errors='replace')):
            url = match[3].split('#')[0].strip('<>')
            if not url or '://' in url or url.startswith(('mailto:', 'data:')):
                continue
            target = (source.parent / unquote(url)).resolve()
            if not target.is_relative_to(FULL) or not target.is_file():
                continue
            dest_rel = target.relative_to(FULL)
            if target.stat().st_size <= 30*2**20 and target.suffix.lower() in TEXT | VISUAL:
                name = dest_rel.as_posix()
                if name not in paths and clean_path(dest_rel):
                    paths.add(name)
                    pending.append(name)
    for rel in sorted(paths):
        source, target = FULL / rel, LIGHT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        else:
            # Resume a partial copy without re-reading large unchanged assets.
            if source.suffix != '.md' and sha(target) != inventory.get(rel, {}).get('sha256', sha(source)):
                shutil.copyfile(source, target)
    return paths


REPORT = '''# Stage 3 report writing materials

Use the twelve sections below, keeping the group report within the course page limit. These are evidence-backed drafting materials, not a completed group report. Final38 is the formal test reference; earlier development experiments explain the decisions.

## 1. Engineering Purpose and Final System
Inspect a fixed five-part mechanical kit. Accept only when counts, specifications and foreground evidence support the order and no ID0 is found. Use the existing GUI screenshot and add the final calibrated rig photograph. Selected research configuration: H3 + P1; production Final GUI integration is pending.

## 2. Frozen Baselines and Chosen Reference
Baseline1 uses HOG + StandardScaler + MLP; Baseline2 uses frozen ResNet18 features + logistic regression. Both classify the fixed [1,1,1,1,1] order. Baseline3 v2 combines YOLO, geometry, foreground and counts, supporting arbitrary valid orders. Stage2 Test30 correct decisions: 29, 26 and 28 respectively. Baseline3 is the object-capable reference for this research. [Stage2 outputs](../results/p08_stage2_final/README.md)

## 3. Data, Annotations and Independent Test Protocol
Final38: 30 Normal, 4 Crowded, 4 Edge; 19 PASS, 19 FAIL; 188 annotated objects. Training, fitting and selection use the recorded development and validation partitions. Both frozen systems use the same test roster and work orders. U-Net dataset_v002 contains 127 training instances in 55 scenes and 20 internal validation instances in four scenes. Preserve the distinction between scenes, instances and confirmed physical objects. [Protocol](../datasets/mechanical_components_v2/stage3_final/README.md)

## 4. Research Source and Adaptation
Adapt U-Net and ImageNet-pretrained ResNet18 to four ROI contour channels. Use original-image geometric checks and conditional evidence recovery, rather than replacing the detector or accepting every predicted mask. The literature/source-to-code table distinguishes cited ideas from actual implementations. [Sources](../docs/stage3/research_evidence.md)

## 5. Hypothesis and Decision Record Revisions
The surviving early proposal considered low-light CLAHE conditionally. Later evidence located the main issue after detection. Joint manual contour evidence recovered nine original REVIEWs but introduced one False FAIL. Direct automatic replacement lost correct releases; this motivated gated recovery. Include both decision records and retain their stated provenance. [Initial](../review/decision_stage2.md) / [Final](../review/decision_final.md)

## 6. Actual Implementation and Advice Audit
Frozen YOLO -> source-resolution ROIs -> 192px outer contour and 256px washer-hole evidence -> ownership/quality gates -> original geometry, size, local foreground and global residual checks. P1 acts only inside qualified apertures. Preserve ID0 and count FAIL priority. Include source-to-code mapping and one recorded AI suggestion, its verification and resulting change. [Implementation](../docs/stage3/research_evidence.md)

## 7. Controlled Results and Difficult Conditions
Final38 accuracy: 89.47% -> 92.11%, one additional correct PASS (A179). Normal 96.67% -> 100%; Crowded remains 50%; Edge remains 75%. False PASS 0 -> 0, False FAIL 1 -> 1, REVIEW 3 -> 2. Five-class count-vector accuracy remains 94.74%; ID0 recall remains 11/11. REVIEW stays in the all-input accuracy denominator. Use the raw paired CSVs and condition-support counts. [Formal outputs](../results/stage3/stage3_final/20261210-seed42/report.md)

## 8. Failures and Alternative Explanations
H003 remains a False FAIL from diameter rejection; H025 retains incomplete geometry/foreground evidence; H053 retains a borderline diameter decision. Crowded/Edge show no gain. E1/E2 reached 67.50%, E4 75.00% versus E0 78.75% on Val80. O1-O4 produced no additional usable geometry or correct release. Distinguish an attractive mask from valid measurement evidence. [Ablation](../docs/stage3/unet/system_ablation_report.md) / [Ownership](../docs/stage3/reference_improved/instance_ownership/method_comparison.md)

## 9. Live Performance and Resource Trade-offs
Final38 OFFLINE median: 857.15 -> 857.27ms; P95: 1118.33 -> 1199.08ms. These exclude capture, decode and GUI. The paired live Final comparison remains NOT_RUN. Add at least 20 fresh camera frames per system after calibrated setup acceptance. Existing Stage2 camera files are historical evidence, not the missing Final live result. [Timing procedure](../docs/live_benchmark.md) / [Pending items](pending_live/README.md)

## 10. Final Decision, Limitations and Next Action
Select H3 + P1 using Val80 and exploratory Stage2 Test30 evidence. Final38 supports one extra correct release with unchanged detection/count outputs, not a general solution to crowding. P1 never activated on Final38; its separate Val80 contribution is A067. P1 stress testing is optional engineering validation. Finish production adapter/GUI and live acceptance. [Decision](../review/decision_final.md)

## 11. Reproducibility and Contributions
Use the immutable prediction CSVs, frozen model/config hashes and saved commands. The Full ZIP contains actual weights and reproduction assets; this Materials ZIP is independently sufficient for writing. Add member-confirmed contributions and final software revision. [Evidence index](evidence_index.csv) / [Readiness](../docs/stage3/delivery_readiness.md)

## 12. LLM Use
Document the actual tools and responsibilities. P07 records Codex assistance for interface development, checks and handoff. Explain how suggestions were checked against code and real outputs; do not attribute unconfirmed use to other members. [Advice record](../docs/p07/advice_record.md)
'''

PPT = '''# Five-minute presentation outline

| Slide | Time | Message | Evidence / recommended visual |
| --- | ---: | --- | --- |
| 1. Purpose and rig | 30s | Verify the kit, not merely detect objects | Final rig photo (pending), GUI; expected [1,1,1,1,1] |
| 2. Why improve v2? | 40s | Correct detections can still lack trustworthy geometry | Oracle overlay and E0-E4 table |
| 3. Research adaptation | 50s | Segmentation provides gated size and foreground evidence | U-Net Mask comparison; H3/P1 pipeline from source mapping |
| 4. Controlled development | 45s | Pretraining helped segmentation; blanket replacement failed | A/B/C training curves, E0-E4 outcomes, O0-O4 negative result |
| 5. Formal Final38 result | 55s | One extra correct release; difficult conditions unchanged | condition_accuracy.png, decisions.png and N=30/4/4 |
| 6. Case and safety | 40s | A179 recovered; ID0 protection retained | A179 trace, H003/H025/H053 examples; P1 did not trigger |
| 7. Cost and decision | 40s | Modest gain with higher offline P95 | offline_latency.png; integration/live work still pending |

Keep detailed object/ID0 tables, training seeds, interval studies and O0-O4 masks as backup slides. Do not label offline processing as camera end-to-end latency. Use the figure/table captions file and original CSVs for precise values.
'''

CAPTIONS = '''# English figure and table captions

Use the exact source path recorded in evidence_index.csv. Intermediate studies are development evidence; only the Final38 figures are the formal Stage 3 comparison.

| ID | Caption | Source |
| --- | --- | --- |
| Figure 1 | Manual-contour Oracle: local size and foreground evidence are evaluated separately and jointly. The joint intervention recovered nine original REVIEW cases and introduced one False FAIL on the development cohort. | Oracle masks and visualizations |
| Figure 2 | U-Net training curves for lightweight A, random-initialised ResNet18 B and ImageNet-pretrained ResNet18 C across the fixed seeds. Checkpoint selection uses internal validation Dice. | A/B/C_training_curves.png |
| Figure 3 | Predicted component contours compared with manual polygons in the common ROI evaluation. Colours follow the original panel legend. These are image-projection references, not physical caliper truth. | A_123/B_123/C_123 ROI views |
| Figure 4 | H3 combines the original outer contour prediction with 256-pixel washer-hole inference and quality-gated geometric recovery. Only reliable evidence re-enters the unchanged inspection checks. | H3 diagnostics |
| Figure 5 | P1 tests whether qualified washer-hole pixels explain foreground residual. Controlled missed-component cases are retained to show the risk of masking an unobserved object. | P1 diagnostics and controlled_protection.csv |
| Figure 6 | Instance-ownership variants reduce measurable neighbour contamination in the development subset but do not add a successful geometric measurement or Val80 release. | O0-O4 overlays and metrics |
| Figure 7 | All-input accuracy on Stage3 Final38. Both systems use the same 38 scenes; REVIEW remains in the denominator. The paired improvement is one image (+2.63 percentage points). | condition_accuracy.png |
| Figure 8 | Final38 decision counts: H3 + P1 reduces REVIEW from three to two with unchanged False PASS (zero) and False FAIL (one). | decisions.png |
| Figure 9 | Offline processing latency on the same hardware and test roster. Median increases by 0.13ms and P95 by 80.75ms from unrounded measurements; camera capture and GUI are excluded. | offline_latency.png |
| Figure 10 | A179 changes from REVIEW to correct PASS after qualified washer geometry clears 1,340 residual pixels. P1 does not activate in this case or elsewhere in Final38. | Final38 paired evidence |
| Table 1 | Frozen dataset_v002 scene and instance counts. Internal validation supports development selection and does not establish unseen-physical-object generalisation. | split_summary.json and experiment_v002_report.md |
| Table 2 | Architecture and initialisation comparison on the fixed U-Net internal validation set. Mean best ROI Dice is 0.9674, 0.9712 and 0.9794 for A, B and C. | training_metrics.csv |
| Table 3 | System ablation on Val80. Direct size replacement lowers all-input accuracy from 78.75% to 67.50%; joint size/foreground replacement reaches 75.00%. | E0-E4 summary.json |
| Table 4 | Frozen candidate selection uses Val80 and exploratory Stage2 Test30 results; H3 + P1 reaches 85.00% and 93.33%, respectively. | candidate_comparison.csv |
| Table 5 | Final38 image, detection and counting results under common work orders and same-class one-to-one IoU >=0.50 matching. | Final38 metrics CSVs |
| Table 6 | Remaining engineering acceptance: production Final integration, required export schema, calibrated live measurements, rig photograph and backup video. | delivery_readiness.md |
'''

PENDING = '''# Remaining live and presentation material

The paired Reference/Improved camera comparison is NOT_RUN. Do not substitute offline or historical Stage2 timing.

After setup acceptance, place the new immutable run under results/live_benchmark/<run_id>/ with per-frame CSV, summary, hardware/software/timing config and the existing script's result record. Link it from this handoff index when available. Record at least 20 fresh frames per system, the actual calibration and capture conditions, and the frame-to-display timing boundary required by the course.

Add the final rig photograph, confirmed camera settings, demo video and actual Final GUI screenshot here after capture. No placeholder is experimental evidence. Final GUI/CLI integration and course-schema export acceptance are still pending; P1 stress testing is optional engineering validation.
'''


def add_writing(root):
    writing = root / 'writing'
    writing.mkdir(exist_ok=True)
    for name, content in {'report_materials.md': REPORT, 'ppt_outline.md': PPT,
                          'figure_table_captions.md': CAPTIONS,
                          'pending_live/README.md': PENDING}.items():
        target = writing / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8')
    intro = '''# Stage 3 research handoff

Start with [twelve-section report materials](writing/report_materials.md), [PPT outline](writing/ppt_outline.md), [English captions](writing/figure_table_captions.md) and [evidence index](writing/evidence_index.csv).

The Materials ZIP is the package to send to report/PPT authors. It contains the actual writing assets and raw CSVs without large weights or a complete raw-image training dataset. The Full ZIP is for technical reproduction. Both preserve repository-relative paths. Omitted reproduction-only links in the Materials copy are rendered as plain paths, not broken hyperlinks. Historical raw logs retain their original command text.

Use [Final38](results/stage3/stage3_final/20261210-seed42/report.md) only as the formal test-result reference. Oracle, training, ablations, rejected alternatives and failure evidence remain part of the handoff. Original study reports retain their historical scope and terminology; use the current writing index for final report status.

Literature references and source-to-code attribution are in [research evidence](docs/stage3/research_evidence.md). Paper titles, authors, publication data and original online links are supplied; internet access is needed only to fetch those external originals.

[Required live additions](writing/pending_live/README.md) remain NOT_RUN/NOT_VERIFIED. No live results or photographs have been fabricated. Manifests record package file hashes; ZIP verification is recorded beside the two archives. No virtual environment or downloaded installation wheel is required in either archive.
'''
    (root / 'START_HERE.md').write_text(intro, encoding='utf-8')


def evidence_index(root):
    groups = [
        ('formal_final38', 'results/stage3/stage3_final/20261210-seed42', 'Formal Final38 paired results'),
        ('decisions', 'review', 'Decision records and retained provenance'),
        ('sources', 'docs/stage3/research_evidence.md', 'Literature and source-to-code mapping'),
        ('oracle', 'results/stage3/geometry_oracle', 'Manual Oracle outputs, masks, visualizations'),
        ('training', 'outputs/stage3/unet/runs', 'Epoch records, architecture curves and mask panels'),
        ('ablation', 'results/stage3/unet_system_ablation', 'E0-E4 raw predictions and measurements'),
        ('s2', 'outputs/stage3/unet/s2_screw_refinement', 'Screw refinement negative experiments'),
        ('h3', 'docs/stage3/unet/inner_hole_optimization', 'Hole masks, quality gates, H3 evidence'),
        ('p1', 'docs/stage3/unet/semantic_background_subtraction', 'P1/P2/P3, controls and raw outcomes'),
        ('ownership', 'docs/stage3/reference_improved/instance_ownership', 'O0-O4 tables and overlays'),
        ('failures', 'docs/stage3/reference_improved/failure_audit', 'Failure cases and root-cause overlays'),
        ('geometry', 'results/baseline3_v2_experiment', 'Traditional geometry and caliper studies'),
        ('stage2', 'results/p08_stage2_final', 'Historical three-baseline comparison'),
        ('remaining', 'writing/pending_live/README.md', 'Required live and presentation additions'),
    ]
    rows = []
    for category, name, purpose in groups:
        path = root / name
        found = [path] if path.is_file() else [p for p in path.rglob('*') if p.is_file()]
        for p in sorted(found):
            rows.append(dict(category=category, path=p.relative_to(root).as_posix(),
                             purpose=purpose, bytes=p.stat().st_size))
    write_csv(root / 'writing/evidence_index.csv', rows)


def portable_links(root):
    omitted, missing = [], []
    for path in root.rglob('*.md'):
        original = path.read_text(encoding='utf-8-sig', errors='replace')
        def replace(match):
            url = match[3]
            filepart = unquote(url.split('#')[0].strip('<>'))
            if not filepart or '://' in url or url.startswith(('mailto:', 'data:')):
                return match[0]
            target = (path.parent / filepart).resolve()
            if target.is_relative_to(root) and target.exists():
                return match[0]
            omitted.append(dict(document=path.relative_to(root).as_posix(), original_target=url))
            return f'{match[2]} (`{url}`; reproduction/history path)'
        updated = LINK.sub(replace, original)
        if updated != original:
            # Only the delivery copy is annotated; original research documents
            # and immutable experiment outputs are never rewritten.
            path.write_text(updated, encoding='utf-8')
        for m in LINK.finditer(updated):
            url = m[3]
            if '://' not in url and not url.startswith(('mailto:', 'data:')):
                part = unquote(url.split('#')[0].strip('<>'))
                if part and not (path.parent / part).exists():
                    missing.append((path.relative_to(root).as_posix(), url))
    if omitted:
        write_csv(root / 'writing/reproduction_path_notes.csv', omitted)
    if missing:
        raise ValueError(f'Unresolved links: {missing[:10]}')
    return dict(markdown_files=sum(1 for _ in root.rglob('*.md')),
                unresolved_relative_links=len(missing), plain_reproduction_paths=len(omitted))


def package_manifest(root, filename, known):
    rows = []
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.name != filename:
            rel = p.relative_to(root).as_posix()
            prior = known.get(rel)
            digest = (prior['sha256'] if prior and p.suffix != '.md'
                      and int(prior['bytes']) == p.stat().st_size else sha(p))
            rows.append(dict(path=rel, bytes=p.stat().st_size, sha256=digest))
    write_csv(root / filename, rows)
    return rows


def archive(root, title, inventory, state):
    output = ROOT / 'outputs' / f'{title}.zip'
    archive_state = state.setdefault(title, {})
    manifest_name = 'package_manifest.csv'
    expected = {r['path']: r['sha256'] for r in inventory}
    expected[manifest_name] = sha(root / manifest_name)
    if not archive_state.get('compressed'):
        if output.exists():
            raise FileExistsError(f'Partial archive retained: {output}; inspect before resuming')
        print(f'Compressing {title}: {len(expected)} files', flush=True)
        with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=True) as z:
            for i, name in enumerate(sorted(expected), 1):
                z.write(root / name, title + '/' + name)
                if i % 500 == 0:
                    print(f'{title}: compressed {i}/{len(expected)}', flush=True)
        archive_state.update(compressed=True, files=len(expected), zip_bytes=output.stat().st_size)
        save_state(state)
    if not archive_state.get('verified'):
        print(f'Verifying all ZIP members and SHA256: {title}', flush=True)
        with zipfile.ZipFile(output) as z:
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError('Duplicate ZIP members')
            actual = {n.removeprefix(title + '/') for n in z.namelist()}
            if actual != set(expected):
                raise ValueError('ZIP member list mismatch')
            for i, name in enumerate(sorted(expected), 1):
                with z.open(title + '/' + name) as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != expected[name]:
                        raise ValueError(f'ZIP SHA mismatch: {name}')
                if i % 1000 == 0:
                    print(f'{title}: verified {i}/{len(expected)}', flush=True)
        archive_state.update(verified=True, sha256=sha(output))
        save_state(state)
    return archive_state


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if not state.get('prepared'):
        full = sync_full()
        selected = create_light(full)
        add_writing(FULL)
        add_writing(LIGHT)
        # Package copies only: resolve unavailable legacy links without changing
        # the source research records or claiming that optional binaries exist.
        links_light = portable_links(LIGHT)
        links_full = portable_links(FULL)
        # Preserve the source digest as well as the delivered-copy digest when
        # a Markdown hyperlink is annotated for portability.
        for rel, row in full.items():
            row['source_sha256'] = row['sha256']
            if Path(rel).suffix == '.md':
                row['sha256'] = sha(FULL / rel)
                row['bytes'] = (FULL / rel).stat().st_size
        write_csv(FULL / 'handoff_manifest.csv', [full[k] for k in sorted(full)])
        evidence_index(FULL)
        evidence_index(LIGHT)
        state.update(prepared=True, lightweight_selected_files=len(selected),
                     links_materials=links_light, links_full=links_full)
        for key, root in (('materials', LIGHT), ('full', FULL)):
            inv = package_manifest(root, 'package_manifest.csv', full)
            state[key] = dict(files=len(inv)+1, uncompressed_bytes=sum(int(r['bytes']) for r in inv),
                              manifest_sha256=sha(root/'package_manifest.csv'))
        save_state(state)
        print(json.dumps(state, indent=2), flush=True)
    for root, title in ((LIGHT, 'Stage3_Research_Materials'), (FULL, 'Stage3_Research_Full')):
        archive(root, title, read_csv(root/'package_manifest.csv'), state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    main()
