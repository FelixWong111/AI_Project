"""Run an isolated paired development or Val80 comparison on approved splits."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.inference import batch
from src.evaluator import evaluate
from src.improvements.washer_verification import install, isolated_binding


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf8')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train','validation'), required=True)
    parser.add_argument('--modes', nargs='+', choices=('reference','candidate','least-squares'),
                        default=['reference','candidate','least-squares'])
    parser.add_argument('--limit', type=int, help='Training subset only, sampled evenly from the frozen list')
    args = parser.parse_args()
    if args.limit is not None and (args.split != 'train' or not 1 <= args.limit <= 360):
        parser.error('--limit is only accepted for Train and must be in 1..360')
    profile = Path('config/p07.json')
    settings = Path('config/improvements/washer_verification.json')
    data = Path('datasets/mechanical_components_v2/public')/args.split
    counts = Path('datasets/mechanical_components_v2/configs')/f'expected_counts_{args.split}.json'
    out = Path('results/stage3/washer_verification')/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    all_orders = read(counts)
    if args.limit:
        all_orders = [all_orders[i*len(all_orders)//args.limit] for i in range(args.limit)]
        counts = out/'orders.json'
        save(counts, all_orders)
    registry = read(Path('config/model_registry.json'))
    frozen = registry['shared_files'] | registry['models']['baseline3']['files']
    protected = set(frozen) | {str(profile), 'config/model_registry.json', 'src/p06_geometry.py',
        'src/models/baseline3/inference.py', 'src/adapters/baseline3.py', 'src/p07_bridge.py',
        'src/evaluator.py', 'p08_object_observations.py'}
    before = {p:sha(p) for p in sorted(protected)}
    assert all(before[p]==digest for p,digest in frozen.items())
    manifest = dict(command=sys.argv, split=args.split, modes=args.modes, inputs=len(all_orders),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        protected_sha256=before, candidate_sha256=sha('src/improvements/washer_verification.py'),
        settings_sha256=sha(settings), evaluator='src.evaluator + p08_object_observations.py',
        timing='within batch adapter with pre/post CUDA synchronization; no decoding, export, GUI or camera',
        environment=dict(python=sys.version,opencv=batch.np.__version__) if hasattr(batch,'np') else dict(python=sys.version))
    save(out/'experiment.json',manifest)
    print('Experiment:',out,flush=True)
    for mode in args.modes:
        config = dict(read(settings),enabled=mode!='reference')

        def load_backend(availability, model, native_config):
            return install(batch.load_backend(availability,model,native_config),config,mode!='least-squares')

        # Bind only this invocation. Production CLI and module globals are untouched.
        run_batch = isolated_binding(batch.main,load_backend=load_backend)
        pred = out/mode/'predictions'
        print('Running',mode,flush=True)
        if run_batch(['--input_dir',str(data/'images'),'--model','baseline3','--output_dir',str(pred),
                      '--counts_file',str(counts),'--config',str(profile),'--record-timing']):
            raise RuntimeError(f'{mode} reported inference errors')
        if not args.limit:
            score = pred.parent/'evaluation'
            evaluate(data/'ground_truth_images.csv',data/'ground_truth_objects.csv',counts,pred,score)
            with (pred.parent/'object_scoring.log').open('w',encoding='utf8') as log:
                subprocess.run([sys.executable,'-B','p08_object_observations.py','--dataset',str(data),
                    '--predictions-dir',str(pred),'--output',str(score/'object_observations.json'),
                    '--details-output',str(score/'object_details.json')],stdout=log,check=True)
    assert before == {p:sha(p) for p in before}, 'Frozen files changed'
    manifest['protected_sha256_after_match'] = True
    if args.split=='validation' and 'reference' in args.modes:
        old = Path('results/baseline3_v2_experiment/size_repair_v2/val_regression/baseline3-20261126-103248-747431/predictions')
        manifest['disabled_matches_historical'] = {name:rows(out/'reference/predictions'/name)==rows(old/name)
            for name in ('images.csv','objects.csv','counts.csv')}
        assert all(manifest['disabled_matches_historical'].values())
    save(out/'experiment.json',manifest)


if __name__=='__main__':
    main()
