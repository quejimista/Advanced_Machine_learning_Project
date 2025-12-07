import torch
import torch.nn.functional as F
from torch import nn
import os
import numpy as np
from collections import defaultdict
import wandb
import time
import copy
import torch
from torch import nn
import torchvision.transforms.functional
from torchvision import transforms, datasets, models
import torch.optim as optim
from torch.optim import lr_scheduler
import time
import copy
from collections import defaultdict
import wandb
import io
import os
from torch.utils.data import DataLoader, Subset, random_split
import torchvision.transforms as T
from dataloader import SegmentationDataset, UnlabeledImageDataset


# Two 3x3 convolution layers
class DoubleConvolution(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        # First 3x3 convolutional layer
        self.first = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()
        # Second 3x3 convolutional layer
        self.second = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()

    def forward(self, x: torch.Tensor):
        # Apply the two convolution layers and activations
        x = self.first(x)
        x = self.act1(x)
        x = self.second(x)
        return self.act2(x)
    

# Down-sample
# Each step in the contracting path down-samples the feature map with a 2x2 max pooling layer
class DownSample(nn.Module):
    def __init__(self):
        super().__init__()
        # Max pooling layer
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor):
        return self.pool(x)


# Up-sample
# Each step in the expansive path up-samples the feature map with a 2x2 convolution
class UpSample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        # Up-convolution
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor):
        return self.up(x)
    

# Crop and concatenate the feature map
# At every step in the expansive path we concatenate the corresponding feature map from the contracting path with the current feature map.
class CropAndConcat(nn.Module):
    def forward(self, x: torch.Tensor, contracting_x: torch.Tensor):
        # Crop the feature map from the contracting path to the size of the current feature map
        contracting_x = torchvision.transforms.functional.center_crop(contracting_x, [x.shape[2], x.shape[3]])
        # Concatenate the feature maps
        x = torch.cat([x, contracting_x], dim=1)
        return x
    

# U-Net model
class UNet(nn.Module):
    def __init__(self, out_channels: int, return_features=False):

        super().__init__()
        # Double convolution layers for the contracting path.
        # The number of features gets doubled at each step starting from 64.
        self.return_features = return_features
        down_conv_sizes = [(3, 64), (64, 128), (128, 256), (256, 512)]
        self.down_conv = nn.ModuleList([DoubleConvolution(i, o) for i, o in down_conv_sizes])
        
        # Down sampling layers for the contracting path
        self.down_sample = nn.ModuleList([DownSample() for _ in range(4)])

        # The two convolution layers at the lowest resolution (the bottom of the U).
        self.middle_conv = DoubleConvolution(512, 1024)

        # Up sampling layers for the expansive path.
        # The number of features is halved with up-sampling.
        upsample_sizes = [(1024, 512), (512, 256), (256, 128), (128, 64)]
        
        self.up_sample = nn.ModuleList([UpSample(i, o) for i, o in upsample_sizes])
        # Double convolution layers for the expansive path.
        # Their input is the concatenation of the current feature map and the feature map from the
        # contracting path. Therefore, the number of input features is double the number of features
        # from up-sampling.
        up_conv_sizes = [(1024, 512), (512, 256), (256, 128), (128, 64)]
        self.up_conv = nn.ModuleList([DoubleConvolution(i, o) for i, o in up_conv_sizes])

        # Crop and concatenate layers for the expansive path.
        self.concat = nn.ModuleList([CropAndConcat() for _ in range(4)])
        
        # Final 1x1 convolution layer to produce the output
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor):
        # To collect the outputs of contracting path for later concatenation with the expansive path.
        pass_through = []
        # Contracting path
        for i in range(len(self.down_conv)):
            # Two 3x3 convolutional layers
            x = self.down_conv[i](x)
            # Collect the output
            pass_through.append(x)
            # Down-sample
            x = self.down_sample[i](x)
            

        # Two 3x3 convolutional layers at the bottom of the U-Net
        x = self.middle_conv(x)
        features = x #save features for coral

        # Expansive path
        for i in range(len(self.up_conv)):
            # Up-sample
            x = self.up_sample[i](x)
            # Concatenate the output of the contracting path
            x = self.concat[i](x, pass_through.pop())
            # Two 3x3 convolutional layers
            x = self.up_conv[i](x)

        # Final 1x1 convolution layer
        out = self.final_conv(x)

        if self.return_features:
            return out, features
        return out


# TRAINING AND INFERENCE
def dice_loss(pred, target, smooth=1.):
    pred = pred.contiguous()
    target = target.contiguous()

    intersection = (pred * target).sum(dim=2).sum(dim=2)

    loss = (1 - ((2. * intersection + smooth) / (pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)))

    return loss.mean()


def calc_loss(pred, target, metrics, bce_weight=0.5):
    bce = F.binary_cross_entropy_with_logits(pred, target)

    pred = F.sigmoid(pred)
    dice = dice_loss(pred, target)

    loss = bce * bce_weight + dice * (1 - bce_weight)

    metrics['bce'] += bce.data.cpu().numpy() * target.size(0)
    metrics['dice'] += dice.data.cpu().numpy() * target.size(0)
    metrics['loss'] += loss.data.cpu().numpy() * target.size(0)

    return loss


def print_metrics(metrics, epoch_samples, phase):
    outputs = []
    for k in metrics.keys():
        outputs.append("{}: {:4f}".format(k, metrics[k] / epoch_samples))

    print("{}: {}".format(phase, ", ".join(outputs)))

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from collections import defaultdict
import copy
import time
import wandb
import tempfile

def train_model(model, train_loader, val_loader, optimizer, scheduler, num_epochs=25):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataloaders = {'train': train_loader, 'val': val_loader}
    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = float('inf')

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs-1}')
        print('-'*10)
        start_time = time.time()

        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()
            metrics = defaultdict(float)
            epoch_samples = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase=='train'):
                    outputs = model(inputs)
                    loss = calc_loss(outputs, labels, metrics)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                epoch_samples += inputs.size(0)

            # Average metrics
            avg_loss = metrics['loss'] / epoch_samples
            avg_bce = metrics['bce'] / epoch_samples
            avg_dice = metrics['dice'] / epoch_samples

            print(f"{phase} - loss: {avg_loss:.4f}, bce: {avg_bce:.4f}, dice: {avg_dice:.4f}")

            # Log metrics to W&B
            wandb.log({
                f"{phase}/loss": avg_loss,
                f"{phase}/bce": avg_bce,
                f"{phase}/dice": avg_dice,
                "epoch": epoch,
                "lr": optimizer.param_groups[0]['lr']
            })

            
            # Save best model locally and upload as WandB artifact
            if phase == 'val' and avg_loss < best_loss:
                best_loss = avg_loss
                best_model_wts = copy.deepcopy(model.state_dict())

                checkpoint_path = os.path.join("Advanced_Machine_learning_Project/checkpoints", "best_unet_ft.pth")
                torch.save(best_model_wts, checkpoint_path)

                artifact = wandb.Artifact('best_unet_model_ft', type='model')
                artifact.add_file(checkpoint_path, name="best_unet_ft.pth")
                wandb.log_artifact(artifact)
    

        scheduler.step()
        elapsed = time.time() - start_time
        print(f"Epoch time: {elapsed//60:.0f}m {elapsed%60:.0f}s, LR: {optimizer.param_groups[0]['lr']}")

    print(f'Best validation loss: {best_loss:.4f}')
    model.load_state_dict(best_model_wts)
    return model


def run_unet(train_loader, val_loader, model=None, epochs=25, lr=1e-4):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_class = 1

    wandb.init(
        project="sim10k_unet_segmentation",
        entity="advancedML_Project",
        config={
            "epochs": epochs,
            "batch_size": train_loader.batch_size,
            "lr": lr,
            "optimizer": "Adam",
            "scheduler_step": 20,
            "gamma": 0.1
        }
    )

    # If no model is passed, create a new one
    if model is None:
        model = UNet(num_class).to(device)
    else:
        model = model.to(device)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    model = train_model(model, train_loader, val_loader, optimizer, scheduler, num_epochs=epochs)
    wandb.finish()
    return model


# Weighting network 
class WeightNet(nn.Module):
    """
    Takes bottleneck feature map (low-res) and predicts per-pixel weights.
    Output is upsampled to match target resolution.
    """
    def __init__(self, in_channels=1024, mid_channels=256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(mid_channels, mid_channels//2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(mid_channels//2)

        # 1-channel logits for weights
        self.conv_logits = nn.Conv2d(mid_channels//2, 1, kernel_size=1)

    def forward(self, feat_bottleneck, out_size):
        """
        feat_bottleneck: tensor (B, C, Hb, Wb)
        out_size: (H_out, W_out) = target mask size
        returns: weights (B, 1, H_out, W_out) in [0,1]
        """
        x = self.conv1(feat_bottleneck)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        logits = self.conv_logits(x)                 # (B,1,Hb,Wb)
        weights = torch.sigmoid(F.interpolate(logits, size=out_size, mode='bilinear', align_corners=False))
        return weights


# ----- modify UNet to return bottleneck feature for WANN -----
class UNetWithFeat(UNet):
    """
    Reuse your UNet architecture but return bottleneck features (before middle -> or after middle_conv)
    We'll override forward to also return the bottleneck feature map.
    """
    def forward(self, x: torch.Tensor, return_feat=False):
        pass_through = []
        # Contracting path
        for i in range(len(self.down_conv)):
            x = self.down_conv[i](x)
            pass_through.append(x)
            x = self.down_sample[i](x)

        # middle_conv: this is our bottleneck feature
        x = self.middle_conv(x)
        feat_bottleneck = x  # low-res feature used by WeightNet

        # Expansive path
        for i in range(len(self.up_conv)):
            x = self.up_sample[i](x)
            x = self.concat[i](x, pass_through.pop())
            x = self.up_conv[i](x)

        out = self.final_conv(x)
        if return_feat:
            return out, feat_bottleneck
        else:
            return out


# ----- weighted dice and BCE calculations (per-pixel weighting) -----
def weighted_bce_with_logits(pred_logits, target, weights):
    """
    pred_logits: (B,1,H,W)
    target: (B,1,H,W) in {0,1}
    weights: (B,1,H,W) in [0,1]
    returns scalar mean
    """
    # per-pixel BCE
    bce_map = F.binary_cross_entropy_with_logits(pred_logits, target, reduction='none')  # (B,1,H,W)
    weighted = (bce_map * weights).sum() / (weights.sum() + 1e-6)
    return weighted


def weighted_dice(pred_sigmoid, target, weights, smooth=1.):
    """
    Weighted Dice (per-image averaged)
    pred_sigmoid, target, weights: (B,1,H,W)
    returns mean over batch
    """
    B = pred_sigmoid.shape[0]
    pred_flat = pred_sigmoid.view(B, -1)
    target_flat = target.view(B, -1)
    weights_flat = weights.view(B, -1)

    intersection = (weights_flat * pred_flat * target_flat).sum(dim=1)
    numerator = 2. * intersection + smooth
    denom = (weights_flat * pred_flat).sum(dim=1) + (weights_flat * target_flat).sum(dim=1) + smooth
    dice_per_image = 1. - numerator / denom
    return dice_per_image.mean()


def calc_loss_weighted(pred_logits, target, metrics, weights=None, bce_weight=0.5):
    """
    pred_logits: raw logits (B,1,H,W)
    target: (B,1,H,W)
    weights: (B,1,H,W) or None -> if None, ones are used
    updates metrics (bce, dice, loss) aggregated by batch size
    returns torch scalar loss
    """
    if weights is None:
        weights = torch.ones_like(target)

    # bce (weighted)
    bce = weighted_bce_with_logits(pred_logits, target, weights)

    # dice (weighted) uses sigmoid output
    pred_sig = torch.sigmoid(pred_logits)
    dice = weighted_dice(pred_sig, target, weights)

    loss = bce * bce_weight + dice * (1. - bce_weight)

    batch_size = target.size(0)
    metrics['bce'] += bce.detach().cpu().numpy() * batch_size
    metrics['dice'] += dice.detach().cpu().numpy() * batch_size
    metrics['loss'] += loss.detach().cpu().numpy() * batch_size

    return loss


# ----- target entropy for binary segmentation -----
def pixel_entropy_from_logits(pred_logits):
    """
    pred_logits: (B,1,H,W)
    return mean entropy over pixels.
    For binary segmentation: p = sigmoid(logits); entropy = -p log p - (1-p) log (1-p)
    """
    p = torch.sigmoid(pred_logits)
    eps = 1e-8
    ent = -(p * torch.log(p + eps) + (1 - p) * torch.log(1 - p + eps))
    return ent.mean()


# ----- training loop for WANN ----- 
def train_model_wann(
    seg_model, weight_net,
    train_loader_source, train_loader_target, val_loader,
    opt_seg, opt_wann, scheduler_seg,
    num_epochs=25, lambda_entropy=0.3, device=None
):
    device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    seg_model.to(device)
    weight_net.to(device)

    best_model_wts = copy.deepcopy(seg_model.state_dict())
    best_loss = float('inf')

    for epoch in range(num_epochs):
        print(f"Epoch {epoch}/{num_epochs-1}")
        for phase in ['train', 'val']:
            if phase == 'train':
                seg_model.train()
                weight_net.train()
            else:
                seg_model.eval()
                weight_net.eval()

            metrics = defaultdict(float)
            epoch_samples = 0

            # iterate over source batches; we'll draw a target batch per source batch (cycling target loader)
            target_iter = iter(train_loader_target) if phase == 'train' else None

            for inputs_s, labels_s in (train_loader_source if phase=='train' else val_loader):
                inputs_s = inputs_s.to(device)
                labels_s = labels_s.to(device)

                # compute seg outputs and bottleneck features
                if phase == 'train':
                    outputs_s, feat_b = seg_model(inputs_s, return_feat=True)
                else:
                    outputs_s, feat_b = seg_model(inputs_s, return_feat=True)

                # compute weight map for source (upsampled to labels size)
                H_out, W_out = labels_s.shape[2], labels_s.shape[3]
                weights_s = weight_net(feat_b, out_size=(H_out, W_out))  # (B,1,H,W)
                weights_s = torch.clamp(weights_s, min=0.2, max=0.9)

                # MONITOR WEIGHTS
                if phase=='train' and epoch % 5 == 0:
                    print("WeightNet min/max/mean:", weights_s.min().item(), weights_s.max().item(), weights_s.mean().item())


                # ----- compute weighted loss for source -----
                # For segmentor update we must detach the weights so WeightNet is fixed
                weights_for_seg = weights_s.detach()
                loss_seg = calc_loss_weighted(outputs_s, labels_s, metrics, weights=weights_for_seg)

                # if val phase: no updates (just log metrics)
                if phase == 'train':
                    # --- Update Segmentor: minimize weighted loss (weights detached) ---
                    opt_seg.zero_grad()
                    loss_seg.backward(retain_graph=True)
                    opt_seg.step()

                    # --- Update WeightNet: maximize weighted_loss + lambda * entropy_target ---
                    # Get a batch from target domain (cycle if needed)
                    try:
                        inputs_t = next(target_iter)
                    except StopIteration:
                        target_iter = iter(train_loader_target)
                        inputs_t = next(target_iter)

                    # inputs_t may be tuple (images, labels?) but target is unlabeled
                    if isinstance(inputs_t, (list, tuple)):
                        inputs_t = inputs_t[0]
                    inputs_t = inputs_t.to(device)

                    # compute target entropy with current segmentor (no grad to seg params)
                    # freeze segmentor params during weight net update
                    for p in seg_model.parameters():
                        p.requires_grad = False

                    opt_wann.zero_grad()

                    # recompute outputs_s and weights_s without detaching weights to allow gradients to flow to WANN
                    outputs_s_no_det, feat_b_no_det = seg_model(inputs_s, return_feat=True)
                    weights_s_no_det = weight_net(feat_b_no_det, out_size=(H_out, W_out))

                    weighted_loss_for_wann = calc_loss_weighted(outputs_s_no_det, labels_s, defaultdict(float), weights=weights_s_no_det)
                    # compute entropy on target (higher entropy -> weight net should upweight similar source samples)
                    outputs_t, feat_b_t = seg_model(inputs_t, return_feat=True)
                    entropy_t = pixel_entropy_from_logits(outputs_t)

                    # weight-net objective: maximize (weighted_loss + lambda * entropy_t)
                    # equivalently minimize loss_w = -weighted_loss - lambda * entropy_t
                    loss_w = -weighted_loss_for_wann - lambda_entropy * entropy_t
                    loss_w.backward()
                    opt_wann.step()

                    # unfreeze seg_model params
                    for p in seg_model.parameters():
                        p.requires_grad = True

                # accumulate stats
                epoch_samples += inputs_s.size(0)

            # compute averaged metrics
            avg_loss = metrics['loss'] / max(1, epoch_samples)
            avg_bce = metrics['bce'] / max(1, epoch_samples)
            avg_dice = metrics['dice'] / max(1, epoch_samples)

            print(f"{phase} - loss: {avg_loss:.4f}, bce: {avg_bce:.4f}, dice: {avg_dice:.4f}")
            wandb.log({f"{phase}/loss": avg_loss, f"{phase}/bce": avg_bce, f"{phase}/dice": avg_dice, "epoch": epoch})

            # save best
            if phase == 'val' and avg_loss < best_loss:
                best_loss = avg_loss
                best_model_wts = copy.deepcopy(seg_model.state_dict())
                # save artifact
                save_path = os.path.join("Advanced_Machine_learning_Project/checkpoints", "best_unet_wann_weightnet.pth")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(best_model_wts, save_path)
                artifact = wandb.Artifact('best_unet_wann', type='model')
                artifact.add_file(save_path, name="best_unet_wann_weightnet.pth")
                wandb.log_artifact(artifact)

        scheduler_seg.step()
        print(f"Epoch done. LR: {opt_seg.param_groups[0]['lr']}")

    # load best
    seg_model.load_state_dict(best_model_wts)
    return seg_model, weight_net


# ----- convenience run function for WANN training -----
def run_wann(train_loader_s, train_loader_t, val_loader, epochs=25, lr_seg=1e-4, lr_wann=1e-4, lambda_entropy=0.1):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    wandb.init(
        project="sim10k_unet_segmentation_wann",
        entity="advancedML_Project",
        config={
            "epochs": epochs,
            "batch_size": train_loader_s.batch_size,
            "lr_seg": lr_seg,
            "lr_wann": lr_wann,
            "lambda_entropy": lambda_entropy
        }
    )

    num_class = 1
    seg_model = UNetWithFeat(num_class).to(device)

    # # --- freeze early layers ---
    # for name, param in seg_model.named_parameters():
    #     if "down_conv.0" in name or "down_conv.1" in name:
    #         param.requires_grad = False

    # WeightNet input channels must match your middle_conv output channels (in your UNet it's 1024)
    weight_net = WeightNet(in_channels=1024, mid_channels=256).to(device)

    opt_seg = optim.Adam(filter(lambda p: p.requires_grad, seg_model.parameters()), lr=lr_seg)
    opt_wann = optim.Adam(filter(lambda p: p.requires_grad, weight_net.parameters()), lr=lr_wann)
    scheduler_seg = lr_scheduler.StepLR(opt_seg, step_size=20, gamma=0.1)

    seg_model, weight_net = train_model_wann(
        seg_model, weight_net,
        train_loader_s, train_loader_t, val_loader,
        opt_seg, opt_wann, scheduler_seg,
        num_epochs=epochs, lambda_entropy=lambda_entropy, device=device
    )

    wandb.finish()
    return seg_model, weight_net



if __name__ == "__main__":
    #add/modify later if needed
    transform = T.Compose([
        T.Resize((256, 256)), #resize to 256x256
        T.ToTensor()
    ])

    dataset_s = SegmentationDataset(
        images_dir='Advanced_Machine_learning_Project/datasets/images',
        masks_dir='Advanced_Machine_learning_Project/datasets/repro_10k_segmentations/VOC2012/SegmentationObject',
        transform=transform
    )

    # train/val split ratio
    val_ratio = 0.2   # 20% validation
    train_size_s = int(len(dataset_s) * (1 - val_ratio))
    val_size_s = len(dataset_s) - train_size_s

    train_s, val_s = random_split(dataset_s, [train_size_s, val_size_s])

    # DataLoaders
    train_loader_s = DataLoader(train_s, batch_size=8, shuffle=True)
    val_loader_s  = DataLoader(val_s, batch_size=8, shuffle=False)


    dataset_t = UnlabeledImageDataset(
    images_dir="cityscapes/images/train",
    transform=transform)

    train_loader_t = DataLoader(dataset_t, batch_size=8, shuffle=True)


    # # ---- Take 25% of the dataset ----
    # total_len = len(dataset_t)
    # subset_len = int(total_len * 0.25)

    # # Randomly choose 25% indices
    # indices = np.random.choice(total_len, subset_len, replace=False)

    # subset_dataset = Subset(dataset_t, indices)

    # train_loader_t = DataLoader(subset_dataset, batch_size=8, shuffle=True)

    seg_model, weight_net = run_wann(train_loader_s, train_loader_t, val_loader_s)

    os.makedirs("Advanced_Machine_learning_Project/checkpoints", exist_ok=True)
    torch.save(seg_model.state_dict(), "Advanced_Machine_learning_Project/checkpoints/best_unet_wann_seg_weights.pth")
    torch.save(weight_net.state_dict(), "Advanced_Machine_learning_Project/checkpoints/best_unet_wann_weightnet_weights.pth")