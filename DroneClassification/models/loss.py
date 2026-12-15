import warnings
import torch
import torch.nn as nn
from torch.nn import functional as F
from typing import Optional
from .utils import *

class JaccardLoss(nn.Module):
    """
    Jaccard Loss (IoU Loss) for segmentation
    This loss directly optimizes the Intersection over Union metric
    Combined with Cross-Entropy/BCE loss for better gradient flow
    """
    def __init__(self, num_classes=1, ignore_index=255, smooth=1e-6, 
                 weight: Optional[torch.Tensor] = None, alpha=0.5, boundary_weight=0.0,
                 use_boundary_loss: bool = False):
        """
        Args:
            num_classes: Number of segmentation classes
            ignore_index: Index to ignore in loss calculation (default: 255)
            smooth: Smoothing factor to avoid division by zero
            weight: Optional class weights for handling imbalance
            alpha: Weight between CE and Jaccard loss (0.5 = equal weight. Higher alpha = more CE focus)
            boundary_weight: Weight for the Active Boundary Loss component. Only used when
                use_boundary_loss is True.
            use_boundary_loss: Add the Active Boundary Loss component (default: False). It is opt-in
                because it changes the loss value and its effect on accuracy has not been evaluated.
        """
        super(JaccardLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.alpha = alpha
        
        if num_classes == 1:
            # Binary segmentation
            if weight is not None:
                if weight.shape[0] == 2:
                    weight = weight[1].float()
                elif weight.shape[0] > 2:
                    print(f"Warning: weight shape of {weight.shape} is invalid for binary classification, ignoring weight")
                    weight = None
            self.ce = nn.BCEWithLogitsLoss(pos_weight=weight, reduction='none')
            # store processed weight for later IoU/Jaccard computations
            self.iou_weight = torch.sqrt(weight).to(weight.device) if isinstance(weight, torch.Tensor) else None
        else:
            # Multi-class segmentation
            if weight is not None:
                if weight.shape[0] != num_classes:
                    print(f"Warning: weight shape of {weight.shape} is invalid for {num_classes} classes, ignoring weight")
                    weight = None
            self.ce = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index, reduction='none')
            self.iou_weight = torch.sqrt(weight).to(weight.device) if isinstance(weight, torch.Tensor) else None

        self.boundary_weight = boundary_weight
        self.use_boundary_loss = bool(use_boundary_loss) and boundary_weight > 0.0
        if self.use_boundary_loss:
            self.boundary_loss = ActiveBoundaryLoss(num_classes=num_classes, ignore_index=ignore_index)
        elif boundary_weight > 0.0:
            warnings.warn(
                f"JaccardLoss: boundary_weight={boundary_weight} has no effect unless use_boundary_loss=True"
            )
    
    def forward(self, logits, labels):
        """
        Args:
            logits: [B, C, H, W] - model logits
            labels: [B, H, W] or [B, 1, H, W] - ground truth class indices
        
        Returns:
            Combined loss: alpha * CE + (1 - alpha) * Jaccard
        """
        logits = logits.float()
        labels = labels.long()

        num_classes = logits.shape[1]
        # Ensure labels are [B, H, W]
        if labels.dim() == 4 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        
        # Create mask for valid pixels (not ignore_index)
        valid_mask = (labels != self.ignore_index)
        
        # --- Cross-Entropy / BCE Loss ---
        if num_classes > 1:
            ce_loss = self.ce(logits, labels)
            ce_loss = (ce_loss * valid_mask).sum() / (valid_mask.sum() + self.smooth)
        else:
            ce_loss = self.ce(logits.squeeze(1), labels.float())
            ce_loss = (ce_loss * valid_mask).sum() / (valid_mask.sum() + self.smooth)
        
        # --- Jaccard (IoU) Loss ---
        if num_classes == 1:
            # Binary segmentation
            probs = torch.sigmoid(logits.squeeze(1))
            
            # Apply mask
            probs_masked = probs * valid_mask
            targets_masked = labels.float() * valid_mask
            
            # Flatten
            probs_flat = probs_masked.view(-1)
            targets_flat = targets_masked.view(-1)
            
            # IoU calculation
            intersection = (probs_flat * targets_flat).sum()
            union = probs_flat.sum() + targets_flat.sum() - intersection
            iou = (intersection + self.smooth) / (union + self.smooth)
            
        else:
            # Multi-class segmentation
            probs = F.softmax(logits, dim=1)  # [B, C, H, W]
            
            # One-hot encode labels
            labels_one_hot = F.one_hot(labels.clamp(0, self.num_classes - 1), 
                                       num_classes=self.num_classes)  # [B, H, W, C]
            labels_one_hot = labels_one_hot.permute(0, 3, 1, 2).float()  # [B, C, H, W]
            
            # Apply mask to both predictions and targets
            valid_mask_expanded = valid_mask.unsqueeze(1)  # [B, 1, H, W]
            probs_masked = probs * valid_mask_expanded
            labels_masked = labels_one_hot * valid_mask_expanded
            
            # Compute per-class IoU
            intersection = (probs_masked * labels_masked).sum(dim=(0, 2, 3))
            union = (probs_masked + labels_masked).sum(dim=(0, 2, 3)) - intersection
            iou_per_class = (intersection + self.smooth) / (union + self.smooth)
            
            # Average IoU across classes
            iou = (iou_per_class * self.iou_weight).sum() / (self.iou_weight.sum() + self.smooth) if self.iou_weight is not None else iou_per_class.mean()

        jaccard_loss = 1 - iou
        
        if self.use_boundary_loss:
            boundary_loss_value = self.boundary_loss(logits, labels)
            if boundary_loss_value is not None and boundary_loss_value > 0:
                jaccard_loss = (1-self.boundary_weight) * jaccard_loss + self.boundary_weight * boundary_loss_value
        
        # Combined loss
        return self.alpha * ce_loss + (1 - self.alpha) * jaccard_loss

class DiceLoss(nn.Module):
    def __init__(self, num_classes=1, weights=None, smooth=1e-5, ignore_index=255):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.num_classes = num_classes
        self.ignore_index = ignore_index

        if num_classes == 1:
            if weights is not None and weights.shape[0] == 2:
                weights = weights[1].float()
            self.ce = nn.BCEWithLogitsLoss(pos_weight=weights) if weights is not None else nn.BCEWithLogitsLoss()
        else:
            self.ce = nn.CrossEntropyLoss(weight=weights, ignore_index=ignore_index)

    def forward(self, logits, labels):
        logits = logits.float()
        labels = labels.long()

        if labels.dim() == 4 and labels.shape[1] == 1:
            labels = labels.squeeze(1)

        num_classes = logits.shape[1]
        
        # CE Loss - let PyTorch handle ignore_index
        if num_classes > 1:
            ce_loss = self.ce(logits, labels)
        else:
            valid_mask = (labels != self.ignore_index)
            ce_loss = self.ce(logits.squeeze(1), labels.float())
            ce_loss = (ce_loss * valid_mask).sum() / (valid_mask.sum() + self.smooth)
        
        # Dice Loss - mask out ignore_index
        valid_mask = (labels != self.ignore_index)
        
        if num_classes > 1:
            dice_loss = 0
            for i in range(num_classes):
                probs = torch.sigmoid(logits[:, i, :, :])
                target = ((labels == i) & valid_mask).float()
                probs_flat = probs.reshape(-1)
                target_flat = target.reshape(-1)
                intersection = (probs_flat * target_flat).sum()
                dice = (2. * intersection + self.smooth) / (probs_flat.sum() + target_flat.sum() + self.smooth)
                dice_loss += (1 - dice)
        else:
            probs = torch.sigmoid(logits.squeeze(1))
            target = (labels * valid_mask).float()
            intersection = (probs * target).sum()
            dice = (2. * intersection + self.smooth) / (probs.sum() + target.sum() + self.smooth)
            dice_loss = 1 - dice

        return 0.5 * dice_loss + 0.5 * ce_loss
    
class DiceJaccardLoss(nn.Module):
    def __init__(self, num_classes=1, weights=None, smooth=1e-5, ignore_index=255):
        super(DiceJaccardLoss, self).__init__()
        self.jaccard_loss = JaccardLoss(num_classes=num_classes, ignore_index=ignore_index, weight=weights, smooth=smooth, alpha=0.6)

    def forward(self, logits, labels):
        logits = logits.float()
        labels = labels.long()

        if labels.dim() == 4 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        valid_mask = (labels != self.ignore_index)
        num_classes = logits.shape[1]
        
        if num_classes > 1:
            dice_loss = 0
            for i in range(num_classes):
                probs = torch.sigmoid(logits[:, i, :, :])
                target = ((labels == i) & valid_mask).float()
                probs_flat = probs.reshape(-1)
                target_flat = target.reshape(-1)
                intersection = (probs_flat * target_flat).sum()
                dice = (2. * intersection + self.smooth) / (probs_flat.sum() + target_flat.sum() + self.smooth)
                dice_loss += (1 - dice)
        else:
            probs = torch.sigmoid(logits.squeeze(1))
            target = (labels * valid_mask).float()
            intersection = (probs * target).sum()
            dice = (2. * intersection + self.smooth) / (probs.sum() + target.sum() + self.smooth)
            dice_loss = 1 - dice
        
        jaccard = self.jaccard_loss(logits, labels)
        return 0.3 * dice_loss + 0.7 * jaccard

def _abl_truncate(dist2):
    """floor(sqrt(dist2)) - 1, clamped at 0: the integer distances of the official implementation."""
    dist = dist2.sqrt().floor()
    dist = dist - (dist * dist > dist2).to(dist.dtype) + ((dist + 1) * (dist + 1) <= dist2).to(dist.dtype)
    return (dist - 1).clamp(min=0)


@torch.no_grad()
def _abl_sparse_dist_maps(boundary, query, max_elements=2**26, window=32):
    """
    Distance to the nearest True pixel of `boundary`, computed only where `query` is True.
    Exact there, 0 elsewhere.

    The loss reads the distance map only at the predicted boundary pixels and their
    neighbours, a few percent of one image, so a full distance transform is not needed.

    boundary, query: [B,H,W] bool. Returns [B,H,W] float32 on the same device.
    max_elements bounds the size of the largest temporary tensor.
    window: with many queries on a wide image, columns searched before the whole row.
    """
    n, h, w = boundary.shape
    if w > h:  # the row search below costs the width per query, so keep the width short
        return _abl_sparse_dist_maps(boundary.transpose(1, 2), query.transpose(1, 2), max_elements, window).transpose(1, 2)
    dev = boundary.device

    far = 2**14  # larger than any image side; 2 * far**2 still fits in int32
    # pass 1, whole map: distance to the nearest boundary pixel in the same column
    rows = torch.arange(h, dtype=torch.int32, device=dev).view(1, h, 1)
    above = torch.where(boundary, rows, torch.full_like(rows, -far)).cummax(dim=1)[0]
    below = torch.where(boundary, rows, torch.full_like(rows, 2 * far)).flip(1).cummin(dim=1)[0].flip(1)
    col_dist = torch.min(rows - above, below - rows).clamp(max=far)
    col_dist2 = col_dist * col_dist  # [B,H,W]

    # pass 2, queried pixels only: min_j (y - j)^2 + col_dist(x, j)^2 over the whole row
    out = torch.zeros((n, h, w), dtype=torch.float32, device=dev)
    qn, qx, qy = torch.nonzero(query).unbind(1)
    if qn.numel() == 0:
        return out
    cols = torch.arange(w, dtype=torch.int32, device=dev)

    def whole_row(i, j, k):
        chunk = max(1, max_elements // w)
        found = []
        for i, j, k in zip(i.split(chunk), j.split(chunk), k.split(chunk)):
            offset = k.to(torch.int32).view(-1, 1) - cols
            found.append((col_dist2[i, j] + offset * offset).min(dim=1)[0])
        return torch.cat(found)

    r = window
    if qn.numel() * w <= max_elements or w <= 2 * r + 1:
        dist2 = whole_row(qn, qx, qy)
    else:
        # first only the columns within r. Columns further away add more than (r + 1)^2,
        # so a result of at most (r + 1)^2 is already exact; the rest search the whole row.
        offs = torch.arange(-r, r + 1, device=dev)
        offs2 = (offs * offs).to(torch.int32)
        chunk = max(1, max_elements // (2 * r + 1))
        dist2 = []
        for i, j, k in zip(qn.split(chunk), qx.split(chunk), qy.split(chunk)):
            jj = k.view(-1, 1) + offs
            cand = col_dist2[i.view(-1, 1), j.view(-1, 1), jj.clamp(0, w - 1)] + offs2
            dist2.append(cand.masked_fill((jj < 0) | (jj >= w), far * far).min(dim=1)[0])
        dist2 = torch.cat(dist2)
        todo = torch.nonzero(dist2 > (r + 1) ** 2).squeeze(1)
        if todo.numel() > 0:
            dist2[todo] = whole_row(qn[todo], qx[todo], qy[todo])
    dist2 = dist2.to(torch.float32)
    has_boundary = boundary.flatten(1).any(dim=1)  # images without a GT boundary keep distance 0
    # nonzero lists the queries in the order masked_scatter_ fills them
    out.masked_scatter_(query, _abl_truncate(dist2) * has_boundary[qn])
    return out


class ActiveBoundaryLoss(nn.Module):
    """
    Active Boundary Loss, "Active Boundary Loss for Semantic Segmentation"
    https://arxiv.org/abs/2102.02696. It pulls predicted boundaries toward the
    ground-truth boundaries, which helps thin structures.

    Numerically equal to the official implementation (github.com/wangchi95/active-boundary-loss,
    label_smoothing=0), except that images without any GT boundary contribute 0 instead of
    meaningless distances. All of it runs on the logits' device.

    - logits: [B, C, H, W]. C == 1 is treated as binary: sigmoid(l) == softmax([0, l])[1].
    - target: [B, H, W] or [B, 1, H, W] with values in {0..num_classes-1} or ignore_index
    - returns a scalar, or None when there is nothing to compute (check for it outside)

    scale > 1 computes the loss at 1/scale of the label resolution. That is an
    approximation: boundaries and distances are measured on the coarser grid.
    """
    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        max_N_ratio: float = 1/100,
        max_clip_dist: float = 20.0,
        detach_kl: bool = True,
        scale: int = 1,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.max_N_ratio = max_N_ratio
        self.max_clip_dist = max_clip_dist
        self.detach_kl = detach_kl
        self.scale = scale

        # CE over 8 directions
        self.criterion = nn.CrossEntropyLoss(reduction="none")

        # (dy, dx) of the 8 neighbours followed by the center
        # | 4| 0| 5|
        # | 2| 8| 3|
        # | 6| 1| 7|
        self.offsets: torch.Tensor
        self.register_buffer(
            "offsets",
            torch.tensor([
                [ 1, 0],
                [-1, 0],
                [ 0,-1],
                [ 0, 1],
                [-1, 1],
                [ 1, 1],
                [-1,-1],
                [ 1,-1],
                [ 0, 0],  # center
            ], dtype=torch.long)
        )
        # every threshold the adaptive loop of the official code can reach: 1e-5, then 1.2x per step
        eps, steps = 1e-5, []
        for _ in range(640):
            steps.append(eps)
            eps *= 1.2
        self.register_buffer("eps_steps", torch.tensor(steps, dtype=torch.float64).to(torch.float32), persistent=False)
        self._on_device = {}

    def _cached(self, name, device):
        # the loss module is not always moved to the logits' device
        key = (name, device)
        if key not in self._on_device:
            self._on_device[key] = getattr(self, name).to(device)
        return self._on_device[key]

    # ------------------------------------------------------------
    # GT → boundary mask
    # ------------------------------------------------------------
    def gt2boundary(self, target):
        boundary = target == self.ignore_index  # the ignore area counts as boundary
        boundary[:, :-1, :] |= target[:, 1:, :] != target[:, :-1, :]
        boundary[:, :, :-1] |= target[:, :, 1:] != target[:, :, :-1]
        return boundary  # [B,H,W] bool

    # ------------------------------------------------------------
    # Predicted KL-based boundary
    # ------------------------------------------------------------
    @torch.no_grad()
    def logits2boundary(self, logits):
        _, _, H, W = logits.shape
        prob = F.softmax(logits, dim=1)
        logp = F.log_softmax(logits, dim=1)
        # KL between vertically / horizontally adjacent pixels, [B,H,W]
        kl_ud = (prob[:, :, :-1, :] * (logp[:, :, :-1, :] - logp[:, :, 1:, :])).sum(1)
        kl_lr = (prob[:, :, :, :-1] * (logp[:, :, :, :-1] - logp[:, :, :, 1:])).sum(1)
        kl_map = F.pad(kl_lr, [0, 1, 0, 0]) + F.pad(kl_ud, [0, 0, 0, 1])

        # adaptive threshold: it grows by 1.2x until at most max_N pixels are above it.
        # More than max_N pixels are above a threshold exactly when the
        # (floor(max_N) + 1)-th largest value is, so one top-k replaces the loop.
        eps = 1e-5
        k = int(H * W * self.max_N_ratio) + 1
        if kl_map.numel() >= k:
            kth = torch.topk(kl_map.flatten(), k, sorted=False)[0].min().to(torch.float32)
            eps_steps = self._cached("eps_steps", logits.device)
            eps = eps_steps[(kth > eps_steps).sum()].to(kl_map.dtype)
        mask = (kl_map > eps).float()

        # dilate to stabilize edges
        return F.max_pool2d(mask.unsqueeze(1), 3, 1, 1).squeeze(1) > 0  # [B,H,W] bool

    # ------------------------------------------------------------
    # Distance to the GT boundary
    # ------------------------------------------------------------
    def get_dist_maps(self, boundary_mask, query=None):
        """
        boundary_mask: [B,1,H,W] or [B,H,W] bool
        query: [B,H,W] bool, the pixels where the distance is needed (default: all, slow on large images)
        Returns [B,H,W] distances: floor(distance) - 1, clamped at 0.
        """
        if boundary_mask.dim() == 4:
            boundary_mask = boundary_mask[:, 0]
        if query is None:
            query = torch.ones_like(boundary_mask)
        return _abl_sparse_dist_maps(boundary_mask, query)

    # ------------------------------------------------------------
    # FULL LOSS FORWARD
    # ------------------------------------------------------------
    def forward(self, logits, target):
        if target.dim() == 4:
            target = target[:, 0]
        logits = logits.float()
        if logits.shape[1] == 1:
            # binary logits: sigmoid(l) == softmax([0, l])[1]
            logits = torch.cat([torch.zeros_like(logits), logits], dim=1)

        if self.scale > 1:
            # one label per scale x scale cell, taken near its center
            target = target[:, self.scale // 2::self.scale, self.scale // 2::self.scale]
        H, W = target.shape[1:]

        # resize if needed
        ph, pw = logits.shape[2:]
        if (ph, pw) != (H, W):
            if self.scale > 1 and ph == H * (ph // H) and pw == W * (pw // W) and ph // H == pw // W:
                logits = F.avg_pool2d(logits, ph // H)  # average the logits of each cell
            else:
                logits = F.interpolate(logits, (H, W), mode="bilinear", align_corners=True)

        pred_bnd = self.logits2boundary(logits)

        # gather boundary coords
        b_idx, y_idx, x_idx = torch.nonzero(pred_bnd).unbind(1)  # K
        if b_idx.numel() == 0:
            return None  # nothing predicted

        # distances are only read at the predicted boundary pixels and their neighbours
        gt_bnd = self.gt2boundary(target)
        query = F.max_pool2d(pred_bnd.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0
        dist = _abl_sparse_dist_maps(gt_bnd, query)  # [B,H,W]

        # offsets to neighbors
        off = self._cached("offsets", logits.device)  # [9,2]
        b_nb = b_idx[:, None]            # [K,1]
        oy = y_idx[:, None] + off[:, 0]  # [K,9]
        ox = x_idx[:, None] + off[:, 1]

        # GT direction: the neighbour closest to the GT boundary.
        # Neighbours outside of the image can never be the target direction.
        dist_pad = F.pad(dist, (1, 1, 1, 1), mode="constant", value=1e5)
        dir_gt = torch.argmin(dist_pad[b_nb, oy + 1, ox + 1], dim=1)

        # drop the pixels that are already the closest (center)
        valid = dir_gt != 8
        dir_gt = dir_gt[valid]
        if dir_gt.numel() == 0:
            return None
        b_valid, y_valid, x_valid = b_idx[valid], y_idx[valid], x_idx[valid]
        oy8 = oy[valid, :8].clamp(0, H - 1)  # replicate the logits at the image border
        ox8 = ox[valid, :8].clamp(0, W - 1)

        # KL(neighbour || center) for the 8 neighbours
        logits_hw = logits.permute(0, 2, 3, 1)  # [B,H,W,C]
        center = logits_hw[b_valid, y_valid, x_valid]        # [K,C]
        neigh = logits_hw[b_valid[:, None], oy8, ox8]        # [K,8,C]
        if self.detach_kl:
            neigh = neigh.detach()
        neigh = neigh.transpose(1, 2)                        # [K,C,8]
        kl_vals = (F.softmax(neigh, dim=1) * (F.log_softmax(neigh, dim=1) - F.log_softmax(center, dim=1).unsqueeze(2))).sum(1)  # [K,8]

        # distance weights
        w = torch.clamp(dist[b_valid, y_valid, x_valid], max=self.max_clip_dist) / self.max_clip_dist

        # CE over 8 directions
        loss = self.criterion(kl_vals, dir_gt)
        return (loss * w).mean()

class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky Loss - excellent for punishing false negatives
    alpha controls FP vs FN trade-off
    gamma controls focus on hard examples
    """
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75, smooth=1e-6):
        super().__init__()
        self.alpha = alpha  # Weight for FN (higher = punish FN more)
        self.beta = beta    # Weight for FP (should be 1-alpha)
        self.gamma = gamma  # Focal parameter
        self.smooth = smooth
        
    def forward(self, predictions, targets):
        if targets.dim() == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        
        # Get probabilities
        if predictions.shape[1] == 2:
            preds = F.softmax(predictions, dim=1)[:, 1]
        else:
            preds = torch.sigmoid(predictions.squeeze(1))
        
        targets = targets.float()
        
        # Flatten
        preds = preds.view(-1)
        targets = targets.view(-1)
        
        # Calculate Tversky components
        tp = (preds * targets).sum()
        fp = (preds * (1 - targets)).sum()
        fn = ((1 - preds) * targets).sum()
        
        # Tversky Index
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        
        # Focal Tversky Loss
        focal_tversky = (1 - tversky) ** self.gamma
        
        return focal_tversky

class FocalLoss(nn.Module):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.

    Args:
        inputs (Tensor): A float tensor of arbitrary shape.
                The predictions for each example.
        targets (Tensor): A float tensor with the same shape as inputs. Stores the binary
                classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha (float): Weighting factor in range (0,1) to balance
                positive vs negative examples or -1 for ignore. Default: ``0.25``.
        gamma (float): Exponent of the modulating factor (1 - p_t) to
                balance easy vs hard examples. Default: ``2``.
        reduction (string): ``'none'`` | ``'mean'`` | ``'sum'``
                ``'none'``: No reduction will be applied to the output.
                ``'mean'``: The output will be averaged.
                ``'sum'``: The output will be summed. Default: ``'none'``.
    Returns:
        Loss tensor with the reduction option applied.
    """
    def __init__(self, alpha=0.1, gamma=2, reduction='mean', ignore_index=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        # Apply ignore mask by removing elements entirely
        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            if not mask.any():
                # All elements are ignored
                return torch.tensor(0.0, device=inputs.device, requires_grad=True)
            
            inputs = inputs[mask]
            targets = targets[mask]
        
        # Standard focal loss computation on filtered inputs
        p = torch.sigmoid(inputs)
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce_loss * ((1 - p_t) ** self.gamma)

        if self.alpha >= 0:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * loss

        # Apply reduction
        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        elif self.reduction != "none":
            raise ValueError(
                f"Invalid value for arg 'reduction': '{self.reduction}' \n"
                f"Supported reduction modes: 'none', 'mean', 'sum'"
            )
        
        return loss

class WeightedMultiClassFocalLoss(nn.Module):
    """
    Multi-class Focal Loss with per-class alpha weighting.
    Useful when you have class imbalance.
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean', ignore_index=None):
        super(WeightedMultiClassFocalLoss, self).__init__()
        self.alpha = alpha  # Should be a list/tensor of per-class weights
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index
        
    def forward(self, inputs, targets):
        """
        Args:
            inputs: [N, C, H, W] - Raw logits from model
            targets: [N, H, W] - Ground truth class indices
        """
        # Standard cross entropy loss
        ce_loss = F.cross_entropy(inputs, targets, 
                                ignore_index=self.ignore_index,  # type: ignore
                                reduction='none')
        
        # Get class probabilities
        pt = F.softmax(inputs, dim=1)
        pt = pt.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Handle ignored indices
        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            pt = pt * mask.float()
            ce_loss = ce_loss * mask.float()
        
        # Apply focal weight
        focal_weight = (1 - pt) ** self.gamma
        focal_loss = focal_weight * ce_loss
        
        # Apply per-class alpha weighting
        if self.alpha is not None:
            if isinstance(self.alpha, (list, tuple)):
                alpha_tensor = torch.tensor(self.alpha, device=inputs.device)
            else:
                alpha_tensor = self.alpha
            
            # Get alpha values for each pixel based on its class
            alpha_t = alpha_tensor[targets]
            
            # Mask out ignored indices
            if self.ignore_index is not None:
                alpha_t = alpha_t * mask.float()
            
            focal_loss = alpha_t * focal_loss
        
        # Apply reduction
        if self.ignore_index is not None and self.reduction == 'mean':
            valid_elements = mask.sum()
            if valid_elements > 0:
                focal_loss = focal_loss.sum() / valid_elements
            else:
                focal_loss = focal_loss.sum()
        elif self.reduction == 'mean':
            focal_loss = focal_loss.mean()
        elif self.reduction == 'sum':
            focal_loss = focal_loss.sum()
        
        return focal_loss

class LandmassLoss(nn.Module):
    """
    A Loss function to encourage the model to accurately predict the overall mangrove coverage in the image.

    This will allow the model to train on the overall size of the mangrove area, rather than individual pixels.
    It is also a very simple calculation - essentially the normalized absolute difference.
    """
    def __init__(self):
        super(LandmassLoss, self).__init__()
    def forward(self, prediction, target):
        return (prediction.sum() - target.sum()) / (target.sum() + 1)