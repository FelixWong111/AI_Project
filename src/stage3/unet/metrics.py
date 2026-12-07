"""Binary region and boundary distances measured in the original photograph grid."""
import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def measure_mask(pred,truth,tolerance=3.0):
    p,t=pred.astype(bool),truth.astype(bool)
    tp=int((p&t).sum())
    npred,ngt=int(p.sum()),int(t.sum())
    result=dict(iou=tp/max(1,npred+ngt-tp),dice=2*tp/max(1,npred+ngt),
                precision=tp/max(1,npred),recall=tp/max(1,ngt),boundary_f1=0.0,
                boundary_error_px=None,hd95_px=None,predicted_area_px=npred,truth_area_px=ngt)
    if npred and ngt:
        pe=p^binary_erosion(p)
        te=t^binary_erosion(t)
        distances_p=distance_transform_edt(~te)[pe]
        distances_t=distance_transform_edt(~pe)[te]
        precision=np.mean(distances_p<=tolerance)
        recall=np.mean(distances_t<=tolerance)
        result.update(boundary_f1=float(2*precision*recall/max(1e-12,precision+recall)),
                      boundary_error_px=float((distances_p.mean()+distances_t.mean())/2),
                      hd95_px=float(max(np.percentile(distances_p,95),np.percentile(distances_t,95))))
    return result


def projected_dimensions(mask,label):
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {}
    contour=max(contours,key=cv2.contourArea)
    if len(contour)<5:
        return {}
    if label.startswith('washer_'):
        return {'major_axis_px':float(max(cv2.fitEllipse(contour)[1]))}
    if label=='screw_shaft':
        short,long=sorted(cv2.minAreaRect(contour)[1])
        return {'shaft_rectangle_length_px':float(long),'shaft_rectangle_width_px':float(short)}
    return {}
