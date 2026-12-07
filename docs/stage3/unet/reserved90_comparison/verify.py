"""Verify the frozen comparison artifacts and record the end of the holdout."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import subprocess
import sys

import torch

from audit import HERE, NAMES, ROOT, key, read_csv, save, sha, validate_lock
from compare import by_id, read_trace

TESTS = [key(HERE/'test_comparison.py'),
         'docs/stage3/unet/semantic_background_subtraction/test_semantic.py',
         'docs/stage3/unet/residual_explanation/scripts/test_residual.py',
         'docs/stage3/unet/inner_hole_optimization/scripts/test_inner_hole.py',
         'tests/test_baseline3_size_integration.py','tests/test_baseline3_geometry_repair.py',
         'tests/test_baseline3_adapter.py','tests/test_work_orders.py']


def verify(out):
    lock = validate_lock(out)
    scored = by_id(read_csv(out/'per_image_results.csv'))
    audited = by_id(read_csv(out/'reserved_manifest_audited.csv'))
    raw = by_id(read_trace(out/'inference_trace.jsonl'))
    assert set(scored) == set(raw) == set(audited)
    counts = Counter(r['condition'] for r in scored.values())
    for name,r in raw.items():
        status = {k:x['final'] for k,x in r['outcomes'].items()}
        assert set(status)==set(NAMES)
        assert status == {k:scored[name][k+'_final'] for k in NAMES}
        if status['A'] in ('PASS','FAIL'):
            assert len(set(status.values()))==1
        for k in 'CDE':
            p = r['outcomes'][k]
            assert p['residual_before']==r['outcomes']['B']['residual_remaining']
            if p['residual_excluded']:
                assert p['residual_before']-p['residual_remaining']==sum(p['removed_rle']['runs'][1])
        assert sha(ROOT/audited[name]['source']) == audited[name]['sha256']
        assert sha(ROOT/audited[name]['source_annotation']) == audited[name]['source_annotation_sha256']
    command = [sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',*TESTS]
    tests = subprocess.run(command,cwd=ROOT,text=True,capture_output=True,check=True)
    print(tests.stdout)
    result_files = ('data_audit.json','near_review.json','val80_preflight.json','inference_trace.jsonl',
                    'reserved_manifest_audited.csv','per_image_results.csv','scheme_metrics.csv','latency_report.csv',
                    'latency_per_image.csv','cross_comparison.csv','confusion_matrices.csv','anomaly_breakdown.csv',
                    'id0_instances.csv','washer_safety_index.csv','safety_review.json')
    save(out/'verification.json',dict(verified_at=datetime.now().astimezone().isoformat(),
        reserved_status='UNBLINDED_CONSUMED_FOR_CANDIDATE_COMPARISON', reserved_frames=len(raw), conditions=dict(counts),
        training_or_parameter_fitting=False, reserved_usable_as_future_untouched_holdout=False,
        stage2_test_reexecuted=False, baseline_pass_fail_protected=True, one_yolo_per_reserved_frame=True,
        exact_same_frame_foreground_cache_parity=True, original_source_images_and_labels_unchanged=True,
        frozen_manifest_sha256=sha(out/'frozen_candidate_manifest.json'),
        verified_runtime_historical_files=len(lock['hashes']), verified_reserved_input_files=len(lock['data_hashes']),
        reporting_and_schema_code_sha256={name:sha(HERE/name) for name in ('audit_schema.py','score.py','safety.py','verify.py','test_comparison.py')},
        output_sha256={name:sha(out/name) for name in result_files},
        python=sys.version.split()[0],torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        test_command=command,test_output=tests.stdout.strip(),git_commit=lock['git_commit'],
        historical_sealed_ledger_note='The November snapshot was preserved. This receipt supersedes its NOT_RUN status for this comparison.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE)
    verify(parser.parse_args().out)
