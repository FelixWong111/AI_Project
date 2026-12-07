import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts.stage3.unet.create_splits import allocate, joined_groups
from scripts.stage3.unet.ingest_batch import ingest
from scripts.stage3.unet.train import load_checkpoint, save_checkpoint
from scripts.stage3.unet.v002_evaluate import geometry, prepare_targets, summary
from src.stage3.unet import annotations as db
from src.stage3.unet.dataset import Roi, target_masks
from src.stage3.unet.metrics import measure_mask
from src.stage3.unet.model import UNet, masked_loss, masks_from_logits


def shape(label,points,kind='polygon'):
    return dict(label=label,points=points,group_id=1,shape_type=kind)


def square(low,high):
    return [[low,low],[low,high],[high,high],[high,low]]


class UnetTests(unittest.TestCase):
    def test_polygon_parse_rejects_non_adjacent_crossing(self):
        self.assertEqual(db.polygon(shape('washer_outer',square(3,19)),(30,30)).shape,(4,2))
        with self.assertRaises(ValueError):
            db.polygon(shape('washer_outer',[[3,3],[17,17],[4,16],[19,2]]),(30,30))

    def test_mask_pair_keeps_hole_and_shaft(self):
        roi=Roi.from_box([0,0,32,32],(32,32),32,0)
        washer,a=target_masks({'polygons':{'washer_outer':square(3,29),'washer_inner':square(12,20)}},roi)
        self.assertEqual(a.tolist(),[True,True,False,False])
        self.assertTrue(washer[0,16,16] and washer[1,16,16])
        self.assertFalse((washer[0]&~washer[1])[16,16])
        screw,a=target_masks({'polygons':{'screw_outer':square(3,29),'screw_shaft':square(12,20)}},roi)
        self.assertTrue(screw[3,16,16])
        self.assertFalse((screw[3] & (1-screw[2])).any())
        self.assertEqual(a.tolist(),[False,False,True,True])

    def test_invalid_nested_annotation_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'CHILD_OUTSIDE'):
            db.validate_nested(np.asarray(square(5,20)),np.asarray(square(17,25)),False)

    def test_screw_boundary_approval_applies_to_exact_reviewed_pair(self):
        box = shape('long_screw', [[0,0],[29,29]], 'rectangle')
        outer = shape('screw_outer', square(5,20))
        shaft = shape('screw_shaft', square(10,23))
        row = {'image_id':'sample.jpg','source_sha256':'reviewed-image'}
        targets = [dict(polygon_group_id='1',rectangle_number='1',family='legal_long_screw',original_class_id='1')]
        original = {'shapes':[box]}
        returned = {'shapes':[box,outer,shaft]}
        approval = {'sample.jpg#1':dict(status=db.BOUNDARY_STATUS,source_sha256=row['source_sha256'],
            polygon_sha256=db.screw_boundary_fingerprint({s['label']:s for s in (outer,shaft)}))}
        accepted,issues = db.validate_targets(row,targets,returned,original,(30,30),approval)
        self.assertEqual(issues,[])
        self.assertEqual(accepted[0]['boundary_audit_status'],db.BOUNDARY_STATUS)
        self.assertEqual(accepted[0]['polygons']['screw_shaft'],shaft['points'])
        changed = {'shapes':[box,outer,shape('screw_shaft',square(10,24))]}
        for identity,annotation in ((row,changed),({**row,'source_sha256':'another-image'},returned)):
            accepted,issues = db.validate_targets(identity,targets,annotation,original,(30,30),approval)
            self.assertFalse(accepted)
            self.assertIn('CHILD_OUTSIDE_OUTER',issues[0][1])

    def test_coordinate_roundtrip_and_empty_prediction(self):
        roi=Roi.from_box([22,11,115,39],(130,65),96,.2)
        points=np.array([[24,12],[114,38]])
        np.testing.assert_allclose(roi.inverse(roi.project(points)),points)
        p=np.zeros((8,8),bool)
        t=p.copy()
        t[1:5,1:4]=True
        self.assertEqual(measure_mask(p,t)['dice'],0)
        self.assertIsNone(measure_mask(p,t)['hd95_px'])
        self.assertEqual(measure_mask(t,t)['boundary_f1'],1)

    def test_v002_geometry_uses_original_pixel_grid_and_reports_missing_mask(self):
        def ring(radius):
            t=np.linspace(0,2*np.pi,120,endpoint=False)
            return np.round(np.column_stack((100+radius*np.cos(t),100+radius*np.sin(t)))).tolist()
        row=dict(instance_id='synthetic#1',image_id='synthetic',width=200,height=200,
                 bbox=[50,50,150,150],polygons={'washer_outer':ring(40),'washer_inner':ring(18)})
        frames={'synthetic':Image.new('RGB',(200,200))}
        roi,_,_,_,_,masks,_,origin,_=prepare_targets([row],frames,dict(side=64,padding=.18),{})['synthetic#1']
        got=geometry(*masks,True,origin)
        self.assertEqual(got['status'],'MEASURED_CANDIDATE')
        self.assertAlmostEqual(got['dimensions']['outer_diameter'],80,delta=2)
        self.assertAlmostEqual(got['dimensions']['inner_diameter'],36,delta=2)
        self.assertNotEqual(roi.side,roi.width)
        self.assertEqual(geometry(masks[0],np.zeros_like(masks[1]),True,origin)['status'],'UNMEASURABLE')

    def test_v002_unmatched_zero_counts_in_all_input_macro(self):
        truth=np.zeros((12,12),bool)
        truth[3:9,3:9]=True
        count=int(truth.sum())
        success=dict(measure_mask(truth,truth),tp=count,fp=0,fn=0)
        missed=dict(measure_mask(np.zeros_like(truth),truth),tp=0,fp=0,fn=count)
        result=summary([success,missed])
        self.assertEqual(result['n'],2)
        self.assertEqual(result['empty'],1)
        self.assertEqual(result['iou'],.5)
        self.assertAlmostEqual(result['micro_dice'],2/3)

    def test_frozen_holdout_and_group_leakage(self):
        def row(i,g,k,physical='UNKNOWN'):
            return dict(image_id=str(i),scene_group=g,physical_object_id=physical,
                        pixel_sha256=str(i),source_dataset='train',phash=f'{i:016x}',family=k)
        values=[row(0,'s1','legal_washer','washer1'),row(0, 's1','legal_thin_screw','washer1'),
                row(2**56-1,'s2','legal_washer','washer1')]
        self.assertEqual(len(joined_groups(values)[0]),1)
        values=values[:2]+[row(2**56-1,'s2','legal_washer'),row(2**56-1,'s2','legal_thin_screw'),
                           row(0xAAAA5555AAAA5555,'s3','legal_washer')]
        p,_=allocate(values,1205,{'0':'train',str(2**56-1):'val',str(0xAAAA5555AAAA5555):'test'})
        self.assertEqual(len(p['test']),1)
        self.assertEqual(len(p['val']),2)
        values[-1]['scene_group']='s1'
        with self.assertRaisesRegex(ValueError,'connects'):
            allocate(values,1205,{'0':'train',str(2**56-1):'val',str(0xAAAA5555AAAA5555):'test'})

    def test_ingest_new_batch_and_reject_duplicate_version(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            package=root/'package'
            source=root/'source'
            versions=root/'versions'
            for p in (package,source,versions):
                p.mkdir()
            records={}
            targets=[]
            for i in (1,2):
                im=f'{i}.jpg'
                initial=f'{i}.json'
                received=root/f'batch_{i}'
                received.mkdir()
                Image.new('RGB',(32,32),(i*40,0,0)).save(source/im)
                (package/im).write_bytes((source/im).read_bytes())
                box=shape('flat_washer',[[0,0],[31,31]],'rectangle')
                j=dict(imagePath=im,imageWidth=32,imageHeight=32,shapes=[box])
                db.write_json(package/initial,j)
                db.write_json(received/initial,{**j,'shapes':[box,shape('washer_outer',square(4,28)),
                                                              shape('washer_inner',square(12,20))]})
                records[initial]=dict(image_id=im,source_dataset='train',original_image_path=f'source/{im}',
                    package_image_path=im,package_annotation_path=initial,scene_group=f'scene{i}',
                    scene_id=f'scene{i}',physical_object_id='UNKNOWN',pixel_sha256=str(i),
                    source_sha256=db.sha(source/im),package_sha256=db.sha(package/im))
                targets.append(dict(image_id=im,polygon_group_id=1,rectangle_number=1,family='legal_washer',original_class_id=5))
            db.write_csv(package/'target_manifest.csv',targets)
            with patch.object(db,'ROOT',root),patch.object(db,'source_records',return_value=records):
                a=ingest(root/'batch_1',package,versions,'dataset_v001')
                self.assertEqual(a['accepted_instances'],1)
                with self.assertRaisesRegex(ValueError,'Duplicate batch'):
                    ingest(root/'batch_1',package,versions,'dataset_v002','dataset_v001')
                b=ingest(root/'batch_2',package,versions,'dataset_v002','dataset_v001')
                self.assertEqual(b['accepted_instances'],1)
                self.assertEqual(len(db.read_json(versions/'dataset_v002/accepted/instances.json')),2)

    def test_checkpoint_and_unet_dimensions(self):
        torch.set_num_threads(2)
        torch.manual_seed(2)
        x=torch.rand(2,3,64,64)
        net=UNet(base=4).eval()
        with torch.no_grad():
            predicted=net(x)
        self.assertEqual(predicted.shape,(2,4,64,64))
        with TemporaryDirectory() as d:
            file=Path(d)/'best.pt'
            save_checkpoint(file,{'config':{'encoder':'tiny','base':4},'model':net.state_dict()})
            second,_=load_checkpoint(file,'cpu')
            second.eval()
            with torch.no_grad():
                torch.testing.assert_close(second(x),predicted)
        logits=torch.zeros(1,4,8,8,requires_grad=True)
        truth=torch.ones_like(logits)
        active=torch.tensor([[True,True,False,False]])
        masked_loss(logits,truth,active).backward()
        self.assertEqual(int(torch.count_nonzero(logits.grad[:,2:])),0)
        logits=torch.ones(1,4,8,8)
        logits[:,0]=-1
        self.assertEqual(int(masks_from_logits(logits,.5)[:,1].sum()),0)


if __name__=='__main__':
    unittest.main()
