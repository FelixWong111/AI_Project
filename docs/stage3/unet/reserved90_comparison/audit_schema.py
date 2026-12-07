"""Apply the CSV condition names used by the historical split audit."""
import argparse
from pathlib import Path

from audit import GT, HERE, SEALED, read_csv, validate_lock
from compare import audit, bind, by_id


def audited(out):
    validate_lock(out)
    raw = by_id(read_csv(GT/'ground_truth_images.csv'))
    # GT and the split filenames use two forms of the same condition ID.
    for condition in ('normal','crowded','edge'):
        expected = set(by_id(read_csv(SEALED/f'splits/stage3_{condition}.csv')))
        assert expected == {k for k,r in raw.items() if r['condition']==condition}
    assert {r['condition'] for r in raw.values()} == {'normal','crowded','edge'}

    def normalized(path):
        rows = read_csv(path)
        if path in (GT/'ground_truth_images.csv', SEALED/'ground_truth_images.csv'):
            return [r | {'condition':'stage3_'+r['condition']} if r['evaluation_stage']=='stage3' else r for r in rows]
        return rows

    bind(audit,read_csv=normalized)(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE)
    audited(parser.parse_args().out)
