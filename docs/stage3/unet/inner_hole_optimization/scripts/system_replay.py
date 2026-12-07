"""Run the frozen original, current fallback and selected hole fallback on Val80."""
import argparse
from pathlib import Path
from time import perf_counter

from inner_hole import HERE, ROOT, binary, check_features, predict, shape_features
from development import PREVIOUS, load, sha
from scripts.stage3.evaluate_geometry_oracle import bind
import replay as calibrated
import compare_abc as previous


class HoleStudy:
    def __init__(self,study,parameters):
        self.study=study
        self.parameters=parameters

    def __getattr__(self,key):
        return getattr(self.study,key)

    def predict_masks(self,frame,objects,timing):
        rows=[]
        mode,threshold,cleanup=self.parameters
        for obj in objects:
            if obj['class_id']!=5:
                rows.extend(self.study.predict_masks(frame,[obj],timing))
                continue
            start=perf_counter()
            roi,p,ms,_=predict(self.study,frame,obj)
            if mode=='base':
                t=perf_counter()
                o,h=binary(roi,p,threshold,cleanup)
                post=perf_counter()-t
            else:
                another,q,more,_=predict(self.study,frame,obj,256 if mode=='hi' else 192,mode=='clahe')
                ms+=more
                t=perf_counter()
                o,_=binary(roi,p)
                _,h=binary(another,q,threshold,cleanup)
                assert h.shape==o.shape and another.left==roi.left and another.top==roi.top
                h&=o
                post=perf_counter()-t
            timing.seconds['unet_forward']+=ms/1000
            timing.seconds['mask_postprocess']+=post
            timing.seconds['roi_crop']+=max(0.,perf_counter()-start-ms/1000-post)
            rows.append((roi,o,h))
        return rows


def main(run_id):
    run=HERE/'results'/run_id
    freeze=load(run/'freeze.json')
    assert all(sha(ROOT/p)==h for p,h in freeze['inputs'].items())
    if not freeze['validation_ready']:
        print('NOT_RUN: independent development criterion was not met',flush=True)
        return
    cfg=load(PREVIOUS/'freeze.json')

    def loader(path):
        if Path(path)==run/'freeze.json':
            return freeze|{'input_sha256':freeze['inputs']}
        return load(path)

    def variant(study,frame,raw,counts,original,baseline,capture,mode,unused):
        if mode=='B':
            return calibrated.calibrated_variant(study,frame,raw,counts,original,baseline,capture,'B',cfg)

        def revised_gate(roi,o,h,obj,peers,limits,values):
            if obj['class_id']!=5:
                return calibrated.quality_gate(roi,o,h,obj,peers,limits,values)
            reason,f=shape_features(frame,roi,o,h,obj,peers,limits)
            values.update(f)
            return reason or check_features(f,limits['child_fraction'],freeze['inner_gate'])

        fn=bind(calibrated.calibrated_variant,quality_gate=revised_gate)
        return fn(HoleStudy(study,freeze['parameters'][freeze['selected']]),
                  frame,raw,counts,original,baseline,capture,'B',cfg)

    bind(previous.val,HERE=HERE,load=loader,run_variant=variant,
         write_csv=calibrated.table,scoring=bind(previous.scoring,write_csv=calibrated.table))(run_id)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    main(args.run_id)
