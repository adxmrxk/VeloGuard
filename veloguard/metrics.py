"""
Evaluation Metrics for VeloGuard
=================================

Comprehensive metrics for evaluating perception system performance:
- Object detection metrics (mAP, precision, recall)
- Tracking metrics (MOTA, MOTP, ID switches)
- Segmentation metrics (IoU, Dice, boundary F1)
- Depth estimation metrics (RMSE, AbsRel, δ thresholds)

Standard benchmarking for computer vision model evaluation.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from collections import defaultdict


@dataclass
class DetectionMetrics:
    """Object detection evaluation metrics."""
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    ap: float = 0.0  # Average Precision
    map50: float = 0.0  # mAP @ IoU 0.5
    map75: float = 0.0  # mAP @ IoU 0.75
    map50_95: float = 0.0  # mAP @ IoU 0.5:0.95

    def __repr__(self):
        return f"AP@50: {self.map50:.3f} | AP@75: {self.map75:.3f} | F1: {self.f1_score:.3f}"


@dataclass
class TrackingMetrics:
    """Multi-object tracking evaluation metrics (MOT Challenge)."""
    mota: float = 0.0  # Multi-Object Tracking Accuracy
    motp: float = 0.0  # Multi-Object Tracking Precision
    idf1: float = 0.0  # ID F1 Score
    id_switches: int = 0
    fragmentations: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    mostly_tracked: int = 0  # GT tracked > 80%
    mostly_lost: int = 0     # GT tracked < 20%

    def __repr__(self):
        return f"MOTA: {self.mota:.3f} | MOTP: {self.motp:.3f} | IDF1: {self.idf1:.3f}"


@dataclass
class SegmentationMetrics:
    """Segmentation evaluation metrics."""
    iou: float = 0.0  # Intersection over Union
    mean_iou: float = 0.0
    dice: float = 0.0  # Dice coefficient
    pixel_accuracy: float = 0.0
    mean_accuracy: float = 0.0
    boundary_f1: float = 0.0
    class_ious: Dict[int, float] = field(default_factory=dict)

    def __repr__(self):
        return f"mIoU: {self.mean_iou:.3f} | Dice: {self.dice:.3f} | Acc: {self.pixel_accuracy:.3f}"


@dataclass
class DepthMetrics:
    """Depth estimation evaluation metrics."""
    rmse: float = 0.0  # Root Mean Square Error
    rmse_log: float = 0.0  # RMSE in log space
    abs_rel: float = 0.0  # Absolute Relative Error
    sq_rel: float = 0.0  # Squared Relative Error
    delta_1: float = 0.0  # % of pixels with max(d/d*, d*/d) < 1.25
    delta_2: float = 0.0  # < 1.25^2
    delta_3: float = 0.0  # < 1.25^3

    def __repr__(self):
        return f"RMSE: {self.rmse:.3f} | AbsRel: {self.abs_rel:.3f} | δ<1.25: {self.delta_1:.3f}"


class DetectionEvaluator:
    """Evaluate object detection performance."""

    def __init__(self, iou_thresholds: List[float] = None):
        self.iou_thresholds = iou_thresholds or [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        self.predictions = []
        self.ground_truths = []

    def add_batch(
        self,
        pred_boxes: List[np.ndarray],
        pred_scores: List[np.ndarray],
        pred_classes: List[np.ndarray],
        gt_boxes: List[np.ndarray],
        gt_classes: List[np.ndarray],
    ):
        """Add a batch of predictions and ground truths."""
        for pb, ps, pc, gb, gc in zip(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes):
            self.predictions.append({"boxes": pb, "scores": ps, "classes": pc})
            self.ground_truths.append({"boxes": gb, "classes": gc})

    def compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    def compute_ap(self, precision: np.ndarray, recall: np.ndarray) -> float:
        """Compute Average Precision using 101-point interpolation."""
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0]))

        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])

        recall_points = np.linspace(0, 1, 101)
        ap = 0
        for t in recall_points:
            p = mpre[mrec >= t]
            ap += p.max() if len(p) > 0 else 0

        return ap / 101

    def evaluate(self) -> DetectionMetrics:
        """Compute all detection metrics."""
        if not self.predictions:
            return DetectionMetrics()

        all_aps = {iou: [] for iou in self.iou_thresholds}
        total_tp, total_fp, total_fn = 0, 0, 0

        for pred, gt in zip(self.predictions, self.ground_truths):
            pred_boxes = pred["boxes"] if len(pred["boxes"]) > 0 else np.array([])
            gt_boxes = gt["boxes"] if len(gt["boxes"]) > 0 else np.array([])

            if len(pred_boxes) == 0:
                total_fn += len(gt_boxes)
                continue
            if len(gt_boxes) == 0:
                total_fp += len(pred_boxes)
                continue

            # Sort by confidence
            if "scores" in pred and len(pred["scores"]) > 0:
                order = np.argsort(-pred["scores"])
                pred_boxes = pred_boxes[order]

            # Match predictions to ground truth
            matched = set()
            for iou_thresh in self.iou_thresholds:
                tp, fp = 0, 0
                matched_gt = set()

                for pb in pred_boxes:
                    best_iou, best_idx = 0, -1
                    for j, gb in enumerate(gt_boxes):
                        if j in matched_gt:
                            continue
                        iou = self.compute_iou(pb, gb)
                        if iou > best_iou:
                            best_iou, best_idx = iou, j

                    if best_iou >= iou_thresh:
                        tp += 1
                        matched_gt.add(best_idx)
                    else:
                        fp += 1

                fn = len(gt_boxes) - len(matched_gt)

                if iou_thresh == 0.5:
                    total_tp += tp
                    total_fp += fp
                    total_fn += fn

                precision = tp / (tp + fp) if tp + fp > 0 else 0
                recall = tp / (tp + fn) if tp + fn > 0 else 0
                all_aps[iou_thresh].append(precision)

        # Calculate final metrics
        precision = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0
        recall = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

        map50 = np.mean(all_aps[0.5]) if all_aps[0.5] else 0
        map75 = np.mean(all_aps[0.75]) if all_aps[0.75] else 0
        map50_95 = np.mean([np.mean(aps) for aps in all_aps.values() if aps])

        return DetectionMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1,
            map50=map50,
            map75=map75,
            map50_95=map50_95,
        )

    def reset(self):
        """Reset accumulated data."""
        self.predictions = []
        self.ground_truths = []


class TrackingEvaluator:
    """Evaluate multi-object tracking performance (MOT metrics)."""

    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        self.accumulated = defaultdict(list)

    def add_frame(
        self,
        pred_boxes: np.ndarray,
        pred_ids: np.ndarray,
        gt_boxes: np.ndarray,
        gt_ids: np.ndarray,
    ):
        """Add tracking results for one frame."""
        self.accumulated["pred_boxes"].append(pred_boxes)
        self.accumulated["pred_ids"].append(pred_ids)
        self.accumulated["gt_boxes"].append(gt_boxes)
        self.accumulated["gt_ids"].append(gt_ids)

    def evaluate(self) -> TrackingMetrics:
        """Compute MOT metrics."""
        total_gt = 0
        total_fp = 0
        total_fn = 0
        total_id_switches = 0
        total_matches = 0
        total_iou = 0.0

        prev_matches = {}

        for i in range(len(self.accumulated["pred_boxes"])):
            pred_boxes = self.accumulated["pred_boxes"][i]
            pred_ids = self.accumulated["pred_ids"][i]
            gt_boxes = self.accumulated["gt_boxes"][i]
            gt_ids = self.accumulated["gt_ids"][i]

            total_gt += len(gt_boxes)

            if len(pred_boxes) == 0:
                total_fn += len(gt_boxes)
                continue
            if len(gt_boxes) == 0:
                total_fp += len(pred_boxes)
                continue

            # Compute IoU matrix
            iou_matrix = np.zeros((len(gt_boxes), len(pred_boxes)))
            for gi, gb in enumerate(gt_boxes):
                for pi, pb in enumerate(pred_boxes):
                    iou_matrix[gi, pi] = self._compute_iou(gb, pb)

            # Hungarian matching
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)

            matched_gt = set()
            matched_pred = set()

            for gi, pi in zip(row_ind, col_ind):
                if iou_matrix[gi, pi] >= self.iou_threshold:
                    matched_gt.add(gi)
                    matched_pred.add(pi)
                    total_matches += 1
                    total_iou += iou_matrix[gi, pi]

                    gt_id = gt_ids[gi]
                    pred_id = pred_ids[pi]

                    if gt_id in prev_matches and prev_matches[gt_id] != pred_id:
                        total_id_switches += 1
                    prev_matches[gt_id] = pred_id

            total_fn += len(gt_boxes) - len(matched_gt)
            total_fp += len(pred_boxes) - len(matched_pred)

        # Compute MOTA and MOTP
        mota = 1 - (total_fn + total_fp + total_id_switches) / total_gt if total_gt > 0 else 0
        motp = total_iou / total_matches if total_matches > 0 else 0

        precision = total_matches / (total_matches + total_fp) if total_matches + total_fp > 0 else 0
        recall = total_matches / (total_matches + total_fn) if total_matches + total_fn > 0 else 0
        idf1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

        return TrackingMetrics(
            mota=mota,
            motp=motp,
            idf1=idf1,
            id_switches=total_id_switches,
            false_positives=total_fp,
            false_negatives=total_fn,
        )

    def _compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    def reset(self):
        self.accumulated = defaultdict(list)


class SegmentationEvaluator:
    """Evaluate segmentation performance."""

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def add_batch(self, pred: np.ndarray, target: np.ndarray):
        """Add predictions and targets for one batch."""
        mask = target != self.ignore_index
        pred = pred[mask]
        target = target[mask]

        for p, t in zip(pred.flatten(), target.flatten()):
            if 0 <= p < self.num_classes and 0 <= t < self.num_classes:
                self.confusion_matrix[t, p] += 1

    def evaluate(self) -> SegmentationMetrics:
        """Compute segmentation metrics."""
        # IoU per class
        intersection = np.diag(self.confusion_matrix)
        union = (self.confusion_matrix.sum(axis=1) +
                 self.confusion_matrix.sum(axis=0) - intersection)

        iou = intersection / (union + 1e-10)
        mean_iou = np.nanmean(iou)

        # Dice
        dice = 2 * intersection / (self.confusion_matrix.sum(axis=1) +
                                    self.confusion_matrix.sum(axis=0) + 1e-10)

        # Pixel accuracy
        correct = intersection.sum()
        total = self.confusion_matrix.sum()
        pixel_accuracy = correct / (total + 1e-10)

        # Mean accuracy
        class_accuracy = intersection / (self.confusion_matrix.sum(axis=1) + 1e-10)
        mean_accuracy = np.nanmean(class_accuracy)

        class_ious = {i: float(iou[i]) for i in range(self.num_classes)}

        return SegmentationMetrics(
            iou=float(np.mean(iou)),
            mean_iou=float(mean_iou),
            dice=float(np.mean(dice)),
            pixel_accuracy=float(pixel_accuracy),
            mean_accuracy=float(mean_accuracy),
            class_ious=class_ious,
        )

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)


class DepthEvaluator:
    """Evaluate depth estimation performance."""

    def __init__(self, min_depth: float = 0.1, max_depth: float = 100.0):
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.errors = []

    def add_batch(self, pred: np.ndarray, target: np.ndarray, mask: np.ndarray = None):
        """Add depth predictions and ground truth."""
        if mask is None:
            mask = (target > self.min_depth) & (target < self.max_depth)

        pred = pred[mask]
        target = target[mask]

        if len(pred) == 0:
            return

        # Compute errors
        abs_rel = np.mean(np.abs(pred - target) / target)
        sq_rel = np.mean(((pred - target) ** 2) / target)
        rmse = np.sqrt(np.mean((pred - target) ** 2))
        rmse_log = np.sqrt(np.mean((np.log(pred) - np.log(target)) ** 2))

        # Threshold accuracies
        thresh = np.maximum(pred / target, target / pred)
        delta_1 = np.mean(thresh < 1.25)
        delta_2 = np.mean(thresh < 1.25 ** 2)
        delta_3 = np.mean(thresh < 1.25 ** 3)

        self.errors.append({
            "abs_rel": abs_rel,
            "sq_rel": sq_rel,
            "rmse": rmse,
            "rmse_log": rmse_log,
            "delta_1": delta_1,
            "delta_2": delta_2,
            "delta_3": delta_3,
        })

    def evaluate(self) -> DepthMetrics:
        """Compute average depth metrics."""
        if not self.errors:
            return DepthMetrics()

        avg = {k: np.mean([e[k] for e in self.errors]) for k in self.errors[0]}

        return DepthMetrics(
            rmse=avg["rmse"],
            rmse_log=avg["rmse_log"],
            abs_rel=avg["abs_rel"],
            sq_rel=avg["sq_rel"],
            delta_1=avg["delta_1"],
            delta_2=avg["delta_2"],
            delta_3=avg["delta_3"],
        )

    def reset(self):
        self.errors = []


def compute_confusion_matrix(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(pred.flatten(), target.flatten()):
        if 0 <= p < num_classes and 0 <= t < num_classes:
            cm[t, p] += 1
    return cm


def compute_pr_curve(
    predictions: List[Tuple[float, bool]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute precision-recall curve.

    Args:
        predictions: List of (confidence, is_correct) tuples

    Returns:
        precision, recall, thresholds arrays
    """
    sorted_preds = sorted(predictions, key=lambda x: -x[0])

    precisions = []
    recalls = []
    thresholds = []

    tp, fp = 0, 0
    total_positives = sum(1 for _, correct in predictions if correct)

    for conf, correct in sorted_preds:
        if correct:
            tp += 1
        else:
            fp += 1

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / total_positives if total_positives > 0 else 0

        precisions.append(precision)
        recalls.append(recall)
        thresholds.append(conf)

    return np.array(precisions), np.array(recalls), np.array(thresholds)
