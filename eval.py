import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
from loguru import logger
import numpy as np
import cv2
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import roc_auc_score
from utils.cldice import clDice
from utils.helpers import DC_and_CE_loss


def recompone_overlap(preds, img_h, img_w, stride_h, stride_w):
    assert (len(preds.shape) == 4)
    assert (preds.shape[1] == 1 or preds.shape[1] == 3)
    patch_h = preds.shape[2]
    patch_w = preds.shape[3]
    N_patches_h = (img_h - patch_h) // stride_h + 1
    N_patches_w = (img_w - patch_w) // stride_w + 1
    N_patches_img = N_patches_h * N_patches_w
    assert (preds.shape[0] % N_patches_img == 0)
    N_full_imgs = preds.shape[0] // N_patches_img
    full_prob = np.zeros((N_full_imgs, preds.shape[1], img_h, img_w))
    full_sum = np.zeros((N_full_imgs, preds.shape[1], img_h, img_w))
    k = 0
    for i in range(N_full_imgs):
        for h in range((img_h - patch_h) // stride_h + 1):
            for w in range((img_w - patch_w) // stride_w + 1):
                full_prob[i, :, h * stride_h:(h * stride_h) + patch_h, w * stride_w:(w * stride_w) + patch_w] += preds[k]
                full_sum[i, :, h * stride_h:(h * stride_h) + patch_h, w * stride_w:(w * stride_w) + patch_w] += 1
                k += 1
    assert (k == preds.shape[0])
    assert (np.min(full_sum) >= 1.0)
    final_avg = full_prob / full_sum
    return final_avg


def get_color(predict, target):
    H, W = predict.shape
    img_colour = np.zeros((H, W, 3), dtype=np.uint8)
    COLOR_TP = [0, 255, 0]
    COLOR_FP = [0, 0, 255]
    COLOR_FN = [255, 0, 0]
    mask_tp = (predict == 1) & (target == 1)
    img_colour[mask_tp] = COLOR_TP
    mask_fp = (predict == 1) & (target == 0)
    img_colour[mask_fp] = COLOR_FP
    mask_fn = (predict == 0) & (target == 1)
    img_colour[mask_fn] = COLOR_FN
    return img_colour


def count_connect_component(predict, target, connectivity=8):
    pre_n, _, _, _ = cv2.connectedComponentsWithStats(np.asarray(predict, dtype=np.uint8) * 255, connectivity=connectivity)
    gt_n, _, _, _ = cv2.connectedComponentsWithStats(np.asarray(target, dtype=np.uint8) * 255, connectivity=connectivity)
    return pre_n / gt_n


def to_one_hot(seg, all_seg_labels=None):
    if all_seg_labels is None:
        all_seg_labels = np.unique(seg)
    result = np.zeros((len(all_seg_labels), *seg.shape), dtype=seg.dtype)
    for i, l in enumerate(all_seg_labels):
        result[i][seg == l] = 1
    return result


class AverageMeter(object):
    def __init__(self):
        self.val = []

    def update(self, val):
        self.val.append(val)

    @property
    def mean(self):
        return np.round(np.mean(self.val), 4)

    @property
    def std(self):
        return np.round(np.std(self.val), 4)


def get_pixel_counts(predict, target, threshold=0.5):
    predict_b = np.where(predict >= threshold, 1, 0).astype(np.float64)
    target = np.asarray(target)
    target_flat = target.flatten().astype(np.float64)
    if np.max(target_flat) > 1:
        target_flat = to_one_hot(target, all_seg_labels=[1]).flatten().astype(np.float64)
    predict_b = predict_b.flatten()
    tp = float((predict_b * target_flat).sum())
    tn = float(((1 - predict_b) * (1 - target_flat)).sum())
    fp = float(((1 - target_flat) * predict_b).sum())
    fn = float(((1 - predict_b) * target_flat).sum())
    return tp, fp, fn, tn, predict.flatten(), target_flat


class GlobalMetricsTracker:
    def __init__(self, smooth=1e-5, run_clDice=True, threshold=0.5):
        self.smooth = smooth
        self.run_clDice = run_clDice
        self.threshold = threshold
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0
        self.cldice = AverageMeter()
        self.auc = AverageMeter()

    def update(self, predict, target):
        tp, fp, fn, tn, predict_flat, target_flat = get_pixel_counts(
            predict, target, threshold=self.threshold)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn
        if self.run_clDice:
            predict_b = np.where(predict >= self.threshold, 1, 0)
            self.cldice.update(clDice(predict_b, target))
        if np.all(target_flat == 0) or np.all(predict_flat == 0):
            a = 0.5
        else:
            a = roc_auc_score(target_flat, predict_flat)
        self.auc.update(a)

    def get_metrics_mean(self):
        s = self.smooth
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        DSC = (2 * tp + s) / (2 * tp + fp + fn + s)
        iou = (tp + s) / (tp + fp + fn + s)
        sen = (tp + s) / (tp + fn + s)
        pre = (tp + s) / (tp + fp + s)
        spe = (tn + s) / (tn + fp + s)
        acc = (tp + tn + s) / (tp + fp + fn + tn + s)
        return {
            'DSC': round(float(DSC), 4),
            'Acc': round(float(acc), 4),
            'Sen': round(float(sen), 4),
            'Spe': round(float(spe), 4),
            'IOU': round(float(iou), 4),
            'AUC': self.auc.mean,
            'cldice': self.cldice.mean,
            'Pre': round(float(pre), 4),
        }


class MetricsTracker:
    def __init__(self):
        self.reset_metrics()

    def reset_metrics(self):
        self.batch_time = AverageMeter()
        self.data_time = AverageMeter()
        self.loss = AverageMeter()
        self.auc = AverageMeter()
        self.DSC = AverageMeter()
        self.acc = AverageMeter()
        self.sen = AverageMeter()
        self.spe = AverageMeter()
        self.iou = AverageMeter()
        self.VC = AverageMeter()
        self.cldice = AverageMeter()
        self.pre = AverageMeter()

    def update_metrics(self, DSC, iou, cldice, acc, sen, spe, auc, pre):
        self.DSC.update(DSC)
        self.acc.update(acc)
        self.sen.update(sen)
        self.spe.update(spe)
        self.iou.update(iou)
        self.auc.update(auc)
        self.cldice.update(cldice)
        self.pre.update(pre)

    def get_metrics_mean(self):
        return {
            'DSC': self.DSC.mean,
            'Acc': self.acc.mean,
            'Sen': self.sen.mean,
            'Spe': self.spe.mean,
            'IOU': self.iou.mean,
            'AUC': self.auc.mean,
            'cldice': self.cldice.mean,
            'Pre': self.pre.mean,
        }


def eval_net(net, loader, device, batch_size):
    net.eval()
    metrics_tracker = GlobalMetricsTracker()
    mean_metrics = {}
    n_val = len(loader)
    DC_loss = DC_and_CE_loss({}, {})
    total_loss = 0.0
    batch_num = 0
    with tqdm(total=n_val, desc='[Val]', unit='batch') as pbar:
        for _, batch in enumerate(loader):
            imgs, gts = batch
            imgs = imgs.to(device=device, dtype=torch.float32)
            gts = gts.to(device=device, dtype=torch.long)
            with torch.no_grad():
                preds = net(imgs)
                loss = DC_loss(preds, gts)
            total_loss += loss.item()
            batch_num += 1
            probs = torch.softmax(preds, dim=1).cpu().detach().numpy()[:, 1, :, :]
            gt_np = gts.squeeze(1).cpu().detach().numpy()
            b = probs.shape[0]
            for idx in range(b):
                metrics_tracker.update(probs[idx], gt_np[idx])
            pbar.set_description('Loss: {:.4f}'.format(loss.item()))
            pbar.update()
    epoch_val_loss = total_loss / n_val
    mean_metrics = metrics_tracker.get_metrics_mean()
    logger.info('## val global results ##')
    for k, v in mean_metrics.items():
        logger.info('{:15s}: {}'.format(str(k), v))
    return mean_metrics['DSC'], epoch_val_loss
