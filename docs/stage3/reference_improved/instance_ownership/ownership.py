"""Offline instance ownership on a common original-pixel crop."""
from dataclasses import dataclass

import cv2
import numpy as np

METHODS = ('O0', 'O1', 'O2', 'O3', 'O4')
BOX = ('xmin', 'ymin', 'xmax', 'ymax')


@dataclass
class Window:
    x: int
    y: int
    w: int
    h: int

    def roi(self, r):
        return np.s_[r.top-self.y:r.top-self.y+r.height, r.left-self.x:r.left-self.x+r.width]

    def box(self, target):
        left, top, right, bottom = (target[k] for k in BOX)
        x = self.x + np.arange(self.w) + .5
        y = self.y + np.arange(self.h) + .5
        return ((x >= left) & (x < right))[None, :] & ((y >= top) & (y < bottom))[:, None]

    def image(self, frame):
        return frame[self.y:self.y+self.h, self.x:self.x+self.w]


def surrounding(parts, frame, annotations=()):
    """Cover whole predictions and true objects. Used only when scoring polygons."""
    coords = [(r.left,r.top,r.left+r.width,r.top+r.height) for r,_,_ in parts.values()]
    coords.extend(tuple(p['bbox']) for p in annotations)
    if not coords:
        return None
    a = np.asarray(coords)
    h,w=frame.shape[:2]
    left,top = np.maximum(0,np.floor(a[:,:2].min(axis=0)).astype(int)-5)
    right,bottom = np.minimum((w,h),np.ceil(a[:,2:].max(axis=0)).astype(int)+5)
    return Window(int(left),int(top),int(right-left),int(bottom-top))


def core(mask):
    k,l,s,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if k<=1:
        return mask.copy()
    i = int(np.argmax(s[1:,cv2.CC_STAT_AREA]))+1
    return l==i if s[i,cv2.CC_STAT_AREA]>=12 else np.zeros_like(mask)


def distance(mask):
    return cv2.distanceTransform(np.ascontiguousarray(mask, dtype=np.uint8),cv2.DIST_L2,5)


def assign(frame, win, objects, parts, probabilities):
    """Only resolve contested pixels. Do not create material or new holes."""
    ids=list(parts)
    if not ids:
        return {k:{} for k in METHODS},{k:None for k in METHODS}
    h,w=win.h,win.w
    outer=np.zeros((len(ids),h,w),bool)
    scores=np.zeros((len(ids),h,w),np.float32)
    clipped=np.zeros_like(outer)
    inner=np.zeros_like(outer)
    for i,k in enumerate(ids):
        r,m,c=parts[k]
        crop=win.roi(r)
        outer[i][crop]=m
        inner[i][crop]=c
        scores[i][crop]=probabilities[k]
        clipped[i]=outer[i]&win.box(objects[k])
    multiplicity=outer.sum(axis=0)
    disputed=multiplicity>1
    ambiguous={'O0':disputed,'O1':clipped.sum(axis=0)>1}
    seg={'O0':outer,'O1':clipped}
    if disputed.any():
        # A seed is drawn only from the confident, exclusive visible metal
        # footprint. Apertures never become a source of owner evidence.
        eligible=clipped&disputed
        metal=outer.copy()
        for i,k in enumerate(ids):
            if objects[k]['class_id']==5:
                metal[i]&=~inner[i]
        seeds=[core((distance(metal[i])>=3)&(multiplicity==1)&clipped[i]&(scores[i]>=.8)) for i in range(len(ids))]
        certified=np.array([s.any() for s in seeds],bool)
        unresolved=disputed & np.any(outer & ~certified[:,None,None],axis=0)
        markers=np.ones((h,w),np.int32)
        markers[multiplicity>0]=0
        for i,seed in enumerate(seeds):
            markers[seed]=i+2
        watershed=cv2.watershed(win.image(frame).copy(),markers)
        o2=np.array([(watershed==i+2)&eligible[i]&~unresolved for i in range(len(ids))])
        ys,xs=np.where(disputed)
        votes=np.full((len(ids),len(ys)),-10.,np.float32)
        for i,k in enumerate(ids):
            if not certified[i]:
                continue
            a,b,c,d=(objects[k][v] for v in BOX)
            diag=max(1.,np.hypot(c-a,d-b))
            dc=np.hypot(xs+win.x-(a+c)/2,ys+win.y-(b+d)/2)/diag
            ds=distance(~seeds[i])[ys,xs]/diag
            votes[i]=np.where(eligible[i,ys,xs],scores[i,ys,xs]-.45*ds-.10*dc,-10.)
        order=np.argsort(votes,axis=0)
        column=np.arange(len(ys))
        winner,second=order[-1],order[-2]
        accepted=((votes[winner,column]-votes[second,column])>=.15)&(votes[winner,column]>-10.)&~unresolved[ys,xs]
        o3=np.zeros_like(outer)
        o3[winner[accepted],ys[accepted],xs[accepted]]=True
        for name,split in [('O2',o2),('O3',o3),('O4',o2&o3)]:
            seg[name]=(outer&~disputed)|split
            ambiguous[name]=disputed & ~split.any(axis=0)
    else:
        for mode in METHODS[2:]:
            seg[mode]=outer
            ambiguous[mode]=disputed
    result={}
    for mode,masks in seg.items():
        result[mode]={}
        for i,k in enumerate(ids):
            r,_,c=parts[k]
            own=np.ascontiguousarray(masks[i][win.roi(r)],dtype=np.uint8)
            result[mode][k]=(r,own,own&c)
    return result,ambiguous


def changed_boundary_evidence(frame, before, after, ambiguity):
    """Abstain if a cut invents a measurement edge or alters the child."""
    r,o,c=before
    _,new,child=after
    if np.array_equal(o,new):
        return ''
    assert not np.any(new & ~o)
    if not np.array_equal(child,c):
        return 'CHILD_EVIDENCE_LOST'
    if np.count_nonzero(new) < .9*np.count_nonzero(o):
        return 'TOO_MUCH_OUTER_EVIDENCE_LOST'
    kernel=np.ones((3,3),np.uint8)
    removed=(o&~new.astype(bool)).astype(np.uint8)
    cut=(cv2.dilate(removed,kernel)&new)!=0
    if not cut.any():
        return 'NO_MEASURABLE_CUT'
    if np.any(cut & (cv2.dilate(ambiguity.astype(np.uint8),kernel)!=0)):
        return 'CUT_ADJACENT_TO_AMBIGUITY'
    crop=frame[r.top:r.top+r.height,r.left:r.left+r.width]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    g=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
    old_edge=(o!=0)&(cv2.erode(o,kernel)==0)
    if not old_edge.any():
        return 'NO_EXISTING_EDGE'
    threshold=max(20.,float(np.median(g[old_edge])))
    return '' if np.mean(g[cut]>=threshold)>=.6 else 'CUT_WITHOUT_OBSERVED_EDGE'
