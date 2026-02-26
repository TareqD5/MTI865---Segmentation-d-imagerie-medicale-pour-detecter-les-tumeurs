import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision
import os
import skimage.transform as skiTransf
from progressBar import printProgressBar
import scipy.io as sio
import pdb
import time
from os.path import isfile, join
import statistics
from PIL import Image
from medpy.metric.binary import dc, hd, asd, assd
import scipy.spatial
import math

# from scipy.spatial.distance import directed_hausdorff


labels = {0: 'Background', 1: 'Foreground'}


def computeDSC(pred, gt, num_classes=4):
    """
    Compute Dice Score Coefficient for multi-class segmentation (metric).

    Args:
        pred: Predictions tensor of shape (batch, num_classes, H, W) or (batch, H, W) with class indices
        gt: Ground truth tensor of shape (batch, H, W) with class indices
        num_classes: Number of classes (default: 4)

    Returns:
        Mean DSC across all classes and all samples in the batch
    """
    dscAll = []

    if len(pred.shape) == 4 and pred.shape[1] == num_classes:
        pred_classes = torch.argmax(pred, dim=1)  # (batch, H, W)
    else:
        pred_classes = pred

    if isinstance(pred_classes, torch.Tensor):
        pred_classes = pred_classes.cpu().data.numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.cpu().data.numpy()

    # Compute DSC for each class and each sample
    for i_b in range(pred_classes.shape[0]):
        sample_dsc = []
        for class_id in range(num_classes):
            pred_binary = (pred_classes[i_b] == class_id).astype(np.uint8)
            gt_binary = (gt[i_b] == class_id).astype(np.uint8)

            if np.sum(gt_binary) == 0 and np.sum(pred_binary) == 0:
                dsc = 1.0
            else:
                dsc = dc(pred_binary, gt_binary)
            sample_dsc.append(dsc)

        # Mean DSC across all classes for this sample
        dscAll.append(np.mean(sample_dsc))

    DSC = np.asarray(dscAll)
    return DSC.mean()


def computeDSCPerClass(pred, gt, num_classes=4, class_names=None):
    """
    Compute Dice Score Coefficient per class for multi-class segmentation.
    
    This function returns the DSC for each class separately, which helps identify
    which classes are well/poorly segmented.
    
    Args:
        pred: Predictions tensor of shape (batch, num_classes, H, W) or (batch, H, W)
        gt: Ground truth tensor of shape (batch, H, W) with class indices
        num_classes: Number of classes (default: 4)
        class_names: Optional list of class names for display
    
    Returns:
        Dictionary with DSC per class and mean DSC
        Example: {'class_0': 0.95, 'class_1': 0.80, 'class_2': 0.60, 'class_3': 0.65, 'mean': 0.75}
    """
    if class_names is None:
        class_names = ['Background', 'Class_1', 'Class_2', 'Class_3']
    
    if len(pred.shape) == 4 and pred.shape[1] == num_classes:
        pred_classes = torch.argmax(pred, dim=1)
    else:
        pred_classes = pred

    if isinstance(pred_classes, torch.Tensor):
        pred_classes = pred_classes.cpu().data.numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.cpu().data.numpy()

    # Accumulate DSC for each class across all samples
    class_dsc = {class_id: [] for class_id in range(num_classes)}

    # Compute DSC for each class and each sample
    for i_b in range(pred_classes.shape[0]):
        for class_id in range(num_classes):
            pred_binary = (pred_classes[i_b] == class_id).astype(np.uint8)
            gt_binary = (gt[i_b] == class_id).astype(np.uint8)

            if np.sum(gt_binary) == 0 and np.sum(pred_binary) == 0:
                dsc = 1.0
            else:
                dsc = dc(pred_binary, gt_binary)
            class_dsc[class_id].append(dsc)

    # Compute mean DSC per class
    results = {}
    dsc_per_class = []
    for class_id in range(num_classes):
        mean_dsc = np.mean(class_dsc[class_id])
        results[class_names[class_id]] = mean_dsc
        dsc_per_class.append(mean_dsc)
    
    # Overall mean
    results['mean'] = np.mean(dsc_per_class)
    
    return results


class MultiClassDiceLoss(nn.Module):
    """
    Soft multi-class Dice loss with optional class weighting.

    This is differentiable and suitable as a loss function. It operates on
    probabilities (via softmax) and one-hot encoded targets.
    """

    def __init__(self, smooth=1e-5, class_weights=None):
        """
        Args:
            smooth: Smoothing factor to avoid division by zero
            class_weights: Optional tensor of shape (num_classes,) to weight each class
        """
        super(MultiClassDiceLoss, self).__init__()
        self.smooth = smooth
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None

    def forward(self, logits, targets, num_classes=4):
        """
        Args:
            logits: network outputs of shape (batch, num_classes, H, W)
            targets: ground truth of shape (batch, H, W) with class indices
            num_classes: number of classes
        Returns:
            weighted mean soft Dice across classes and batch
        """
        # Convert logits to probabilities
        probs = F.softmax(logits, dim=1)

        # One-hot encode targets
        targets_one_hot = F.one_hot(targets.long(), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        # Compute per-class Dice
        dims = (0, 2, 3)
        intersection = (probs * targets_one_hot).sum(dims)
        cardinality = probs.sum(dims) + targets_one_hot.sum(dims)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        # Apply class weights if provided
        if self.class_weights is not None:
            weights = self.class_weights
            if weights.device != dice_per_class.device:
                weights = weights.to(dice_per_class.device)
            dice_per_class = dice_per_class * weights
            dice_mean = dice_per_class.sum() / weights.sum()
        else:
            dice_mean = dice_per_class.mean()

        # We minimize 1 - Dice
        return 1.0 - dice_mean


def calculate_class_weights(dataloader, num_classes=4, device='cpu'):
    """
    Calculate class weights based on inverse frequency in the dataset.
    This helps handle class imbalance.
    
    Args:
        dataloader: DataLoader for the training set
        num_classes: Number of classes
        device: Device to place weights on
    
    Returns:
        Tensor of class weights of shape (num_classes,)
    """
    print("Calculating class weights from training data...")
    class_counts = torch.zeros(num_classes, dtype=torch.float32)
    total_pixels = 0
    
    for i, (images, labels, _) in enumerate(dataloader):
        if len(labels.shape) == 4 and labels.shape[1] == 1:
            labels_normalized = labels
        else:
            labels_normalized = labels.unsqueeze(1) if len(labels.shape) == 3 else labels
        
        # Convert to class indices (0, 1, 2, 3)
        labels_classes = getTargetSegmentation(labels_normalized)
        
        # Flatten for counting
        labels_flat = labels_classes.flatten().long()
        
        # Count pixels per class
        for class_id in range(num_classes):
            class_counts[class_id] += (labels_flat == class_id).sum().item()
        
        total_pixels += labels_flat.numel()
        
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1} batches...", end='\r')
    
    print(f"\n  Class pixel counts: {class_counts.tolist()}")
    print(f"  Total pixels: {total_pixels}")
    
    # Calculate inverse frequency weights
    # Add small epsilon to avoid division by zero
    epsilon = 1e-6
    class_frequencies = class_counts / (total_pixels + epsilon)
    
    class_weights = 1.0 / (class_frequencies + epsilon)
    
    # Normalize weights to sum to num_classes (so mean weight = 1)
    class_weights = class_weights / class_weights.mean() * num_classes
    
    print(f"  Class frequencies: {class_frequencies.tolist()}")
    print(f"  Class weights: {class_weights.tolist()}")
    print(f"  (Background, RV, Myocardium, LV)")
    
    return class_weights.to(device)


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance by focusing on hard examples.
    
    Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    where p_t is the predicted probability for the true class.
    
    Paper: "Focal Loss for Dense Object Detection" by Lin et al.
    """
    
    def __init__(self, alpha=None, gamma=2.0, weight=None, reduction='mean'):
        """
        Args:
            alpha: Weighting factor for rare class (can be tensor of shape (num_classes,))
            gamma: Focusing parameter (higher = more focus on hard examples)
            weight: Class weights (same as CrossEntropyLoss)
            reduction: 'mean' or 'sum'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction
        
        if isinstance(alpha, torch.Tensor):
            self.register_buffer('alpha', alpha)
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Logits of shape (N, C, H, W)
            targets: Class indices of shape (N, H, W)
        """
        # Compute cross entropy loss per pixel
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        
        pt = torch.exp(-ce_loss)
        
        focal_term = (1 - pt) ** self.gamma
        
        # Apply alpha weighting if provided
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                targets_flat = targets.flatten().long()
                alpha_t = self.alpha.gather(0, targets_flat)
                alpha_t = alpha_t.view_as(targets)
                focal_loss = alpha_t * focal_term * ce_loss
            else:
                focal_loss = self.alpha * focal_term * ce_loss
        else:
            focal_loss = focal_term * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def getImageImageList(imagesFolder):
    if os.path.exists(imagesFolder):
        imageNames = [f for f in os.listdir(imagesFolder) if isfile(join(imagesFolder, f))]

    imageNames.sort()

    return imageNames


def to_var(x):
    if torch.cuda.is_available():
        x = x.cuda()
    return Variable(x)


def DicesToDice(Dices):
    sums = Dices.sum(dim=0)
    return (2 * sums[0] + 1e-8) / (sums[1] + 1e-8)


def predToSegmentation(pred):
    Max = pred.max(dim=1, keepdim=True)[0]
    x = pred / Max
    # pdb.set_trace()
    return (x == 1).float()


def getTargetSegmentation(batch):

    denom = 0.33333334
    return (batch / denom).round().long().squeeze()


from scipy import ndimage


def class_mask_to_rgb(mask, num_classes=4):
    """
    Convert class index mask to RGB visualization.
    
    Args:
        mask: Tensor of shape (H, W) with class indices (0, 1, 2, 3)
        num_classes: Number of classes
    
    Returns:
        RGB tensor of shape (3, H, W) with distinct colors for each class
    """
    if len(mask.shape) == 3 and mask.shape[0] == 1:
        mask = mask.squeeze(0)
    
    # Background=0: Dark gray
    # RV=1: Bright Red
    # Myocardium=2: Bright Yellow 
    # LV=3: Bright Cyan 
    colors = torch.tensor([
        [0.2, 0.2, 0.2],      # Background: Dark Gray
        [1.0, 0.0, 0.0],      # RV: Bright Red
        [1.0, 1.0, 0.0],      # Myocardium: Bright Yellow 
        [0.0, 1.0, 1.0],      # LV: Bright Cyan
    ], device=mask.device, dtype=torch.float32)
    
    # Ensure mask is long type for indexing
    mask_long = mask.long()
    
    # Clamp mask values to valid class range
    mask_long = torch.clamp(mask_long, 0, num_classes - 1)
    
    # Convert to RGB
    h, w = mask.shape
    rgb_mask = torch.zeros(3, h, w, device=mask.device, dtype=torch.float32)
    
    for class_id in range(min(num_classes, colors.shape[0])):
        mask_class = (mask_long == class_id)
        rgb_mask[0, mask_class] = colors[class_id, 0]  # R
        rgb_mask[1, mask_class] = colors[class_id, 1]  # G
        rgb_mask[2, mask_class] = colors[class_id, 2]  # B
    
    return rgb_mask


def inference(net, img_batch, modelName, epoch, num_classes=4, CE_loss=None, dice_loss=None):
    """
    Perform inference on a batch of images and save visualizations.
    
    Args:
        net: Trained model
        img_batch: DataLoader for inference
        modelName: Name of the model (for saving paths)
        epoch: Epoch number (for saving paths)
        num_classes: Number of classes
        CE_loss: CrossEntropyLoss instance (optional, will create if None)
        dice_loss: MultiClassDiceLoss instance (optional, will create if None)
    """
    total = len(img_batch)
    net.eval()

    device = next(net.parameters()).device
    softMax = nn.Softmax(dim=1).to(device)
    
    # Use provided losses or create new ones
    if CE_loss is None:
        CE_loss = nn.CrossEntropyLoss().to(device)
    if dice_loss is None:
        dice_loss = MultiClassDiceLoss().to(device)

    losses = []
    for i, data in enumerate(img_batch):

        printProgressBar(i, total, prefix="[Inference] Getting segmentations...", length=30)
        images, labels, img_names = data

        images = to_var(images)
        labels = to_var(labels)

        net_predictions = net(images)
        segmentation_classes = getTargetSegmentation(labels)
        
        # combined loss
        if CE_loss is not None and dice_loss is not None:
            try:
                CE_loss_value = CE_loss(net_predictions, segmentation_classes)
                dice_loss_value = dice_loss(net_predictions, segmentation_classes, num_classes=num_classes)
                combined_loss = 0.5 * CE_loss_value + 0.5 * dice_loss_value
            except Exception as e:
                print(f"[Warning] Loss calculation skipped : {e}")
                combined_loss = None
        else:
            combined_loss = None
        
        if combined_loss is not None:
            losses.append(combined_loss.cpu().data.numpy())
        else:
            losses.append(0.0)        
        
        pred_y = softMax(net_predictions)
        masks = torch.argmax(pred_y, dim=1)

        path = os.path.join('./Results/Images/', modelName, str(epoch))

        if not os.path.exists(path):
            os.makedirs(path)

        # Save each batch image individually with descriptive name
        for b in range(images.shape[0]):
            img_original = images[b].cpu()
            gt_mask_normalized = labels[b].cpu()
            
            # Get prediction mask (already class indices: 0, 1, 2, 3)
            pred_mask_raw = masks[b].cpu()
            
            # Convert ground truth from normalized format (0, 1/3, 2/3, 1.0) to class indices (0, 1, 2, 3)
            if len(gt_mask_normalized.shape) == 2:
                gt_mask_normalized = gt_mask_normalized.unsqueeze(0)
            gt_mask_raw = getTargetSegmentation(gt_mask_normalized)
            
            # Ensure gt_mask_raw is 2D (H, W)
            if len(gt_mask_raw.shape) == 3:
                if gt_mask_raw.shape[0] == 1:
                    gt_mask_raw = gt_mask_raw.squeeze(0)
                else:
                    gt_mask_raw = gt_mask_raw[0]
            elif len(gt_mask_raw.shape) == 1:
                h = int(np.sqrt(gt_mask_raw.shape[0]))
                if h * h == gt_mask_raw.shape[0]:
                    gt_mask_raw = gt_mask_raw.view(h, h)
            
            # Convert class indices to RGB for visualization
            gt_mask_rgb = class_mask_to_rgb(gt_mask_raw, num_classes=num_classes)
            pred_mask_rgb = class_mask_to_rgb(pred_mask_raw, num_classes=num_classes)
            
            # Convert original image to RGB if it's grayscale 
            if len(img_original.shape) == 2:
                img_original = img_original.unsqueeze(0)
            if img_original.shape[0] == 1:
                # Duplicate grayscale channel to create RGB image
                img_original = img_original.repeat(3, 1, 1)
            elif img_original.shape[0] != 3:
                # Handle other cases
                if img_original.shape[0] > 3:
                    img_original = img_original[:3]
                else:
                    # Pad with zeros if needed
                    padding = torch.zeros(3 - img_original.shape[0], img_original.shape[1], img_original.shape[2])
                    img_original = torch.cat([img_original, padding], dim=0)
            

            if i == 0 and b == 0:
                unique_pred = torch.unique(pred_mask_raw)
                unique_gt = torch.unique(gt_mask_raw)
                print(f"\nUnique predicted classes: {unique_pred.tolist()}")
                print(f"Unique GT classes: {unique_gt.tolist()}")
                print(f"GT mask shape: {gt_mask_raw.shape}, Pred mask shape: {pred_mask_raw.shape}")
                
                # Calculate pixel counts per class
                class_names = ['Background', 'RV', 'Myocardium', 'LV']
                pred_counts = {}
                gt_counts = {}
                total_pixels = pred_mask_raw.numel()
                
                for class_id in range(num_classes):
                    pred_count = (pred_mask_raw == class_id).sum().item()
                    gt_count = (gt_mask_raw == class_id).sum().item()
                    pred_counts[class_names[class_id]] = pred_count
                    gt_counts[class_names[class_id]] = gt_count
                    pred_pct = (pred_count / total_pixels) * 100
                    gt_pct = (gt_count / total_pixels) * 100
                    print(f"  Class {class_id} ({class_names[class_id]}): Pred={pred_count} ({pred_pct:.1f}%), GT={gt_count} ({gt_pct:.1f}%)")
                
                print(f"Original image shape: {img_original.shape}, GT RGB shape: {gt_mask_rgb.shape}, Pred RGB shape: {pred_mask_rgb.shape}")
                print(f"Colors: Background=Dark Gray, RV=Red, Myocardium=Yellow, LV=Cyan\n")
            
            # Concatenate: [Original Image (RGB) | Ground Truth (RGB) | Prediction (RGB)]
            vis_image = torch.cat([img_original, gt_mask_rgb, pred_mask_rgb], dim=2)
            
            if isinstance(img_names, (list, tuple)) and len(img_names) > b:
                img_name = os.path.basename(img_names[b]) if isinstance(img_names[b], str) else f"batch_{i}_img_{b}.png"
            else:
                img_name = f"batch_{i}_img_{b}.png"
            
            img_name_base = os.path.splitext(img_name)[0]
            save_path = os.path.join(path, f"{img_name_base}_segmentation.png")
            
            torchvision.utils.save_image(vis_image, save_path, padding=2, normalize=False)

    printProgressBar(total, total, done="Segmentation Done !")

    losses = np.asarray(losses)

    return losses.mean()


class MaskToTensor(object):
    def __call__(self, img):
        return torch.from_numpy(np.array(img, dtype=np.int32)).float()


# TEACHER-STUDENT ARCHITECTURE FOR SEMI-SUPERVISED LEARNING

def update_ema_variables(student_model, teacher_model, alpha=0.999):
    """
    Update teacher model using Exponential Moving Average (EMA) of student weights.
    
    This is the core of the Mean Teacher approach. The teacher model is updated as:
        teacher_params = alpha * teacher_params + (1 - alpha) * student_params
    
    Args:
        student_model: The student model (trained with gradients)
        teacher_model: The teacher model (updated via EMA, no gradients)
        alpha: EMA decay factor
    
    Returns:
        None (updates teacher_model in-place)
    """
    for teacher_param, student_param in zip(teacher_model.parameters(), student_model.parameters()):
        teacher_param.data.mul_(alpha).add_(student_param.data, alpha=1 - alpha)


def consistency_loss(student_pred, teacher_pred, reduction='mean'):
    """
    Compute consistency loss between student and teacher predictions.
    
    The student should predict similarly to the teacher on the same (differently augmented) image.
    This encourages the model to be robust to augmentations.
    
    Args:
        student_pred: Student predictions (logits) of shape (batch, num_classes, H, W)
        teacher_pred: Teacher predictions (logits) of shape (batch, num_classes, H, W)
        reduction: 'mean' or 'sum' for loss reduction
    
    Returns:
        Consistency loss
    """
    mse_loss = torch.nn.functional.mse_loss(student_pred, teacher_pred, reduction=reduction)

    return mse_loss


def ramp_up_weight(epoch, ramp_up_epochs=80, max_weight=1.0):
    """
    Compute ramp-up weight for unsupervised loss.
    
    Gradually increases the weight of the unsupervised loss from 0 to max_weight
    over ramp_up_epochs. This prevents the model from being overwhelmed by noisy
    predictions early in training.
    
    Args:
        epoch: Current epoch (0-indexed)
        ramp_up_epochs: Number of epochs to ramp up over
        max_weight: Maximum weight to reach
    
    Returns:
        Weight between 0 and max_weight
    """
    if epoch >= ramp_up_epochs:
        return max_weight
    else:
        return max_weight * (epoch / ramp_up_epochs)
