import numpy as np
from skimage.morphology import skeletonize

def cl_score(v, s, epsilon=1e-7):
    
    sum_s = np.sum(s)
    return np.sum(v * s) / (sum_s + epsilon) if sum_s > 0 else 0.0

def clDice(v_p, v_l, epsilon=1e-7):
   
    v_p, v_l = np.asarray(v_p), np.asarray(v_l)
    assert v_p.shape == v_l.shape, "Shapes mismatch"
    assert np.all(np.isin(v_p, [0, 1])) and np.all(np.isin(v_l, [0, 1])), "Inputs must be binary"
    
   
    if v_p.ndim == 2:
        v_p, v_l = v_p[np.newaxis], v_l[np.newaxis]
    
   
    s_l = np.stack([skeletonize(mask) for mask in v_l])  # (B,H,W)
    s_p = np.stack([skeletonize(mask) for mask in v_p])  # (B,H,W)
    
 
    tprec = np.array([cl_score(v_p[i], s_l[i]) for i in range(len(v_p))])
    tsens = np.array([cl_score(v_l[i], s_p[i]) for i in range(len(v_p))])
    
    clDice = 2 * tprec * tsens / (tprec + tsens + epsilon)
    return np.mean(clDice)
