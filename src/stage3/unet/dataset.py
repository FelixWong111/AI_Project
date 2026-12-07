"""Reversible ROI preprocessing and four independent mask channels."""
from dataclasses import dataclass
import random

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .annotations import LABELS, ROOT


@dataclass(frozen=True)
class Roi:
    left: int
    top: int
    width: int
    height: int
    dw: int
    dh: int
    x_pad: int
    y_pad: int
    side: int

    @classmethod
    def from_box(cls, box, size, side, padding):
        x1,y1,x2,y2=box
        margin=max(x2-x1,y2-y1)*padding
        l,t=np.floor([max(0,x1-margin),max(0,y1-margin)]).astype(int)
        r,b=np.ceil([min(size[0],x2+margin),min(size[1],y2+margin)]).astype(int)
        w,h=r-l,b-t
        if min(w,h)<=0:
            raise ValueError('Degenerate ROI')
        scale=side/max(w,h)
        dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
        return cls(int(l),int(t),int(w),int(h),dw,dh,(side-dw)//2,(side-dh)//2,side)

    def project(self, points):
        return (np.asarray(points)-[self.left,self.top]+.5)*[self.dw/self.width,self.dh/self.height]+[self.x_pad,self.y_pad]-.5

    def inverse(self, points):
        return (np.asarray(points)-[self.x_pad,self.y_pad]+.5)*[self.width/self.dw,self.height/self.dh]+[self.left,self.top]-.5

    @property
    def content(self):
        return np.s_[self.y_pad:self.y_pad+self.dh,self.x_pad:self.x_pad+self.dw]

    def image(self, source):
        crop=np.asarray(source.crop((self.left,self.top,self.left+self.width,self.top+self.height)).convert('RGB'))
        canvas=np.full((self.side,self.side,3),114,np.uint8)
        canvas[self.content]=cv2.resize(crop,(self.dw,self.dh),interpolation=cv2.INTER_AREA)
        return canvas

    def unletterbox(self, mask):
        return cv2.resize(mask[self.content].astype(np.uint8),(self.width,self.height),interpolation=cv2.INTER_NEAREST)


def target_masks(row, roi):
    target=np.zeros((4,roi.side,roi.side),np.uint8)
    active=np.zeros(4,bool)
    # Rasterize from raw polygon coordinates with OpenCV subpixel precision.
    for label,points in row['polygons'].items():
        channel=LABELS.index(label)
        fixed=np.rint(roi.project(points)*16).astype(np.int32)
        cv2.fillPoly(target[channel],[fixed],1,shift=4)
        active[channel]=True
    for inner,outer in ((1,0),(3,2)):
        target[inner] &= target[outer]
    valid=np.zeros((roi.side,roi.side),np.uint8)
    valid[roi.content]=1
    target &= valid
    return target,active


def prepare(row, config, box=None):
    roi=Roi.from_box(row['bbox'] if box is None else box,(row['width'],row['height']),
                     config['side'],config['padding'])
    with Image.open(ROOT/row['original_image_path']) as picture:
        frame=roi.image(picture)
    target,active=target_masks(row,roi)
    return frame,target,active,roi


def normalized(frame):
    return torch.from_numpy(np.ascontiguousarray(frame.transpose(2,0,1))).float().div_(255)


class RoiDataset(Dataset):
    def __init__(self, rows, config, train=False):
        self.rows=rows
        self.train=train
        self.config=config
        self.samples=[prepare(row,config)[:3] for row in rows]
        if any(not masks[valid].any(axis=(1,2)).all() for _,masks,valid in self.samples):
            raise ValueError('Accepted oracle ROI has an empty supervised mask')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self,index):
        im,mask,active=self.samples[index]
        if self.train:
            k=random.randrange(4)
            im=np.rot90(im,k)
            mask=np.rot90(mask,k,axes=(1,2))
            if random.random()<.5:
                im,mask=im[:,::-1],mask[:,:,::-1]
            lo,hi=random.uniform(.88,1.12),random.uniform(-10,10)
            im=np.clip(im.astype(np.float32)*lo+hi,0,255).astype(np.uint8)
        return normalized(im),torch.from_numpy(np.ascontiguousarray(mask)).float(),torch.from_numpy(active)
