from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import os
import warnings
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import torchvision.transforms as T
import time
import datetime
from collections import defaultdict
import copy
import wandb
import torch.nn.functional as F
import matplotlib.pyplot as plt

from unet import UNet
from dataloader import SegmentationDataset, UnlabeledImageDataset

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

    metrics['bce'] += bce.data * target.size(0)
    metrics['dice_loss'] += dice.data * target.size(0)
    metrics['loss'] += loss.data * target.size(0)
    metrics['dice'] += (1 - dice.data) * target.size(0)

    return loss

def save_validation_examples(inputs, labels, preds, epoch, save_dir="/datafast/105-1/Datasets/INTERNS/anavarror/advanced/visualizations", num_samples=3):
    """
    Saves a grid of [Image, GT Mask, Pred Mask] for the first 'num_samples' in the batch.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Ensure we don't try to plot more than the batch size
    num_samples = min(num_samples, inputs.size(0))
    
    # Create figure: Rows = samples, Cols = 3 (Img, GT, Pred)
    fig, axs = plt.subplots(num_samples, 3, figsize=(10, 3 * num_samples))
    
    # Process predictions (Sigmoid + Threshold)
    pred_masks = (torch.sigmoid(preds) > 0.5).float()

    for i in range(num_samples):
        # 1. Original Image (C, H, W) -> (H, W, C)
        img = inputs[i].permute(1, 2, 0).cpu().numpy()
        
        # 2. GT Mask (1, H, W) -> (H, W)
        gt = labels[i].squeeze().cpu().numpy()
        
        # 3. Predicted Mask (1, H, W) -> (H, W)
        pred = pred_masks[i].squeeze().cpu().numpy()

        # --- Plotting ---
        
        # Column 1: Image
        axs[i, 0].imshow(img)
        axs[i, 0].set_title(f"Image {i}")
        axs[i, 0].axis('off')

        # Column 2: GT Mask
        axs[i, 1].imshow(gt, cmap='viridis') # 'viridis' gives the yellow/purple look
        axs[i, 1].set_title("GT Mask")
        axs[i, 1].axis('off')

        # Column 3: Pred Mask
        axs[i, 2].imshow(pred, cmap='viridis')
        axs[i, 2].set_title("Pred Mask")
        axs[i, 2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"epoch_{epoch}_examples.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved visualization to {save_path}")


class MMDLoss(nn.Module):
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5, fix_sigma=None, 
                 poly_degree=2, poly_alpha=1.0, poly_c=1.0):
        """
        Args:
            kernel_type: 'rbf', 'linear', 'poly', 'sigmoid'
            kernel_mul: (RBF) Multiplier for multi-scale kernel
            kernel_num: (RBF) Number of kernels
            fix_sigma: (RBF) Fixed bandwidth. If None, it's calculated heuristically.
            poly_degree: (Poly) Degree d in (alpha*x^T*y + c)^d
            poly_alpha: (Poly/Sigmoid) Scaling factor
            poly_c: (Poly/Sigmoid) Constant/Bias
        """
        super(MMDLoss, self).__init__()
        self.kernel_type = kernel_type.lower()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = fix_sigma
        
        # Polynomial / Sigmoid parameters
        self.poly_degree = poly_degree
        self.poly_alpha = poly_alpha
        self.poly_c = poly_c

    def gaussian_kernel(self, source, target):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        
        # L2 distance:  (a-b)^2 = a^2 + b^2 - 2ab
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2)

        
        if self.fix_sigma is not None:
            bandwidth = self.fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2 - n_samples)
            
        bandwidth /= self.kernel_mul ** (self.kernel_num // 2)
        bandwidth_list = [bandwidth * (self.kernel_mul**i) for i in range(self.kernel_num)]
        
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val) # (N, N)

    def linear_kernel(self, source, target):
        total = torch.cat([source, target], dim=0)
        # Linear kernel: X @ Y.T
        return torch.mm(total, total.t())

    def polynomial_kernel(self, source, target):
        total = torch.cat([source, target], dim=0)
        # Poly kernel: (alpha * (X @ Y.T) + c)^degree
        return (self.poly_alpha * torch.mm(total, total.t()) + self.poly_c).pow(self.poly_degree)
    
    def sigmoid_kernel(self, source, target):
        total = torch.cat([source, target], dim=0)
        # Sigmoid/Tanh kernel: tanh(alpha * (X @ Y.T) + c)
        return torch.tanh(self.poly_alpha * torch.mm(total, total.t()) + self.poly_c)
    
    def forward(self, source_features, target_features):
        # source_features shape: [B, C, H, W]
        
        if len(source_features.shape) == 4:
            # ALTERNATIVE TO GAP: Adaptive Pooling (4x4 grid)
            pool_size = (4, 4) 
            source_features = nn.functional.adaptive_avg_pool2d(source_features, pool_size)
            target_features = nn.functional.adaptive_avg_pool2d(target_features, pool_size)
            
            # Flatten spatial dimensions into the batch dimension
            b, c, h, w = source_features.shape
            source_features = source_features.view(b, c, -1).permute(0, 2, 1).reshape(-1, c)
            target_features = target_features.view(b, c, -1).permute(0, 2, 1).reshape(-1, c)

        # Feature normalization
        source_features = nn.functional.layer_norm(source_features, source_features.shape[1:])
        target_features = nn.functional.layer_norm(target_features, target_features.shape[1:])
      
        # The rest of the calculation uses the inflated batch size (B * 16)
        batch_size = source_features.size(0) 
        
        # Kernel Selection
        if self.kernel_type == 'rbf':
            kernels = self.gaussian_kernel(source_features, target_features)
        elif self.kernel_type == 'linear':
            kernels = self.linear_kernel(source_features, target_features)
        elif self.kernel_type == 'poly':
            kernels = self.polynomial_kernel(source_features, target_features)
        elif self.kernel_type == 'sigmoid':
            kernels = self.sigmoid_kernel(source_features, target_features)
        else:
            raise ValueError(f"Undefined kernel type: {self.kernel_type}")
        
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        
        loss = torch.mean(XX) + torch.mean(YY) - torch.mean(XY) - torch.mean(YX)

        return loss

    def previous_forward(self, source_features, target_features):
        # Global Average Pooling: (B, C, H, W) -> (B, C)
        if len(source_features.shape) == 4:
            source_features = source_features.mean(dim=[2, 3])
            target_features = target_features.mean(dim=[2, 3])

        # Feature normalization (Optional but good for stability)
        source_features = nn.functional.layer_norm(source_features, source_features.shape[1:])
        target_features = nn.functional.layer_norm(target_features, target_features.shape[1:])
      
        # Get batch sizes dynamically
        batch_size = source_features.size(0)

        # Kernel Selection
        if self.kernel_type == 'rbf':
            kernels = self.gaussian_kernel(source_features, target_features)
        elif self.kernel_type == 'linear':
            kernels = self.linear_kernel(source_features, target_features)
        elif self.kernel_type == 'poly':
            kernels = self.polynomial_kernel(source_features, target_features)
        elif self.kernel_type == 'sigmoid':
            kernels = self.sigmoid_kernel(source_features, target_features)
        else:
            raise ValueError(f"Undefined kernel type: {self.kernel_type}")
        
        # Slice the kernel matrix based on the actual sizes
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        
        # Robust MMD Formula: Compute means separately to handle different batch sizes
        loss = torch.mean(XX) + torch.mean(YY) - torch.mean(XY) - torch.mean(YX)

        return loss


def train_model_mmd(model, src_loader, tgt_train_loader, tgt_val_loader,
                    optimizer, scheduler, lambda_mmd=0.25, num_epochs=25, kernel_type="rbf"):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    checkpoint_dir = "/datafast/105-1/Datasets/INTERNS/anavarror/advanced/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    SAVE_EVERY_N_EPOCHS = 10
    initial_lr = optimizer.param_groups[0]['lr']

    mmd_criterion = MMDLoss(kernel_type=kernel_type, kernel_mul=2.0, kernel_num=5, fix_sigma=None, 
                 poly_degree=2, poly_alpha=1.0, poly_c=1.0)
    
    # Track the best VALIDATION Dice (on Cityscapes)
    best_target_dice = 0.0 

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch}/{num_epochs-1}')
        print('-' * 20)
        start_time = time.time()

        # --- TRAIN PHASE ---
        model.train()
        metrics = defaultdict(float)
        epoch_samples = 0
        target_iter = iter(tgt_train_loader)
        

        # Flag to save train images only once per epoch
        train_visualized = False


        for i, (inputs_s, labels_s) in enumerate(src_loader):
            inputs_s = inputs_s.to(device)
            labels_s = labels_s.to(device)

            try:
                batch_t = next(target_iter)
            except StopIteration: # if no more data left on the target take more until batch full
                target_iter = iter(tgt_train_loader)
                batch_t = next(target_iter)
            
            if isinstance(batch_t, (list, tuple)):
                inputs_t = batch_t[0]
            else:
                inputs_t = batch_t
            inputs_t = inputs_t.to(device)

            optimizer.zero_grad()

            # predicting on source dataset
            preds_s, feats_s = model(inputs_s)
            # predicting on target dataset
            _, feats_t = model(inputs_t)

            # calculating the different loss components
            seg_loss = calc_loss(preds_s, labels_s, metrics) 
            mmd_loss = mmd_criterion(feats_s, feats_t)
            
            # TOTAL LOSS
            total_loss = seg_loss + (lambda_mmd * mmd_loss)
            
            # doing backpropagation
            total_loss.backward()
            optimizer.step()


            if not train_visualized:
                save_validation_examples(
                    inputs=inputs_s, 
                    labels=labels_s, 
                    preds=preds_s, 
                    epoch=epoch, 
                    save_dir=os.path.join(f"/datafast/105-1/Datasets/INTERNS/anavarror/advanced/mmd_{kernel_type}_lr{initial_lr}_lambda{lambda_mmd}_epochs{num_epochs}_batch{src_loader.batch_size}", "train_source") 
                )
                train_visualized = True

            # saving the metrics for the epoch
            batch_size = inputs_s.size(0)
            metrics['seg_loss'] += seg_loss.item() * batch_size 
            metrics['loss'] += total_loss.item() * batch_size 
            metrics['mmd'] += mmd_loss.item() * batch_size
            epoch_samples += batch_size

        # Print Train Metrics
        avg_loss = metrics['loss'] / epoch_samples
        avg_seg = metrics['seg_loss'] / epoch_samples
        avg_dice = metrics['dice'] / epoch_samples
        avg_mmd = metrics['mmd'] / epoch_samples

        print(f"Train | Loss: {avg_loss:.4f} | Seg: {avg_seg:.4f} | MMD: {avg_mmd:.4e} | SrcDice: {avg_dice:.4f}")
        
        wandb.log({
            "train/total_loss": avg_loss,
            "train/seg_loss": avg_seg,
            "train/source_dice": avg_dice,
            "train/mmd": avg_mmd,
            "epoch": epoch,
            "lr": optimizer.param_groups[0]['lr']
        })

        # --- VALIDATION PHASE (Cityscapes) ---
        model.eval()
        val_metrics = defaultdict(float)
        val_samples = 0
        
        # Visualization placeholder
        example_images = []
        # Flag to ensure we only save one plot per epoch
        visualized_batch = False

        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(tgt_val_loader):
                inputs = inputs.to(device)
                labels = labels.to(device)

                preds, _ = model(inputs)
                _ = calc_loss(preds, labels, val_metrics)
                val_samples += inputs.size(0)

                # --- VISUALIZATION LOGIC ---
                # We visualize the first batch that actually contains cars (labels.sum() > 0)
                if not visualized_batch and labels.sum() > 0:
                    save_validation_examples(
                        inputs=inputs, 
                        labels=labels, 
                        preds=preds, 
                        epoch=epoch, 
                        save_dir=os.path.join(f"/datafast/105-1/Datasets/INTERNS/anavarror/advanced/mmd_{kernel_type}_lr{initial_lr}_lambda{lambda_mmd}_epochs{num_epochs}_batch{src_loader.batch_size}", "val_source"),
                        num_samples=10
                    )
                    visualized_batch = True

                # VISUALIZATION: Save the first batch of images to WandB
                # Only if the image actually has a car (sum > 0) to avoid black images
                if len(example_images) < 3 and labels.sum() > 0:
                    pred_mask = (torch.sigmoid(preds) > 0.5).float()
                    # Just grab the first image in the batch that has cars
                    for k in range(inputs.size(0)):
                        if labels[k].sum() > 0: # Check if GT has a car
                            example_images.append([
                                wandb.Image(inputs[k], caption=f"Ep{epoch}_In"),
                                wandb.Image(labels[k], caption=f"Ep{epoch}_GT"),
                                wandb.Image(pred_mask[k], caption=f"Ep{epoch}_Pred")
                            ])
                            break

        val_loss = val_metrics['loss'] / val_samples
        val_dice = val_metrics['dice_loss'] / val_samples 
        val_bce = val_metrics['bce'] / val_samples        

        # Calculate standard Dice Score (0 to 1) for readability if you want both
        print(f"Val   | Tgt Dice Loss: {val_dice:.4f} | Tgt Loss: {val_loss:.4f} | BCE: {val_bce:.4f}")

        # Log Metrics & Images
        log_dict = {
            "val/target_dice_loss": val_dice, 
            "val/target_loss": val_loss,
            "val/bce": val_bce,                   
        }
        
        # Add images if we found any good ones
        if example_images:
            # Flatten list
            log_dict["val_examples"] = example_images[0] 

        wandb.log(log_dict)

        # --- CHECKPOINTING ---
        last_path = os.path.join(checkpoint_dir, "checkpoint_last.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_dice': val_dice
        }, last_path)

        # Save Best
        if val_dice > best_target_dice:
            best_target_dice = val_dice
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, os.path.join(checkpoint_dir, "best_unet_mmd.pth"))
            print(f"--> Best model saved: {best_target_dice:.4f}")

        # Periodic
        if (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0:
            periodic_path = os.path.join(checkpoint_dir, f"checkpoint_mmd_ep{epoch+1}.pth")
            torch.save(model.state_dict(), periodic_path)

        scheduler.step()
        elapsed = time.time() - start_time
        print(f"Time: {elapsed//60:.0f}m {elapsed%60:.0f}s")

    model.load_state_dict(best_model_wts)
    return model


def run_unet_mmd(src_loader, tgt_train_loader, tgt_val_loader,
                 model=None, epochs=25, lr=1e-4, lambda_mmd=0.25, kernel_type='rbf'):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_classes = 1

    wandb.init(
        project="sim10k_unet_segmentation_mmd",
        entity="advancedML_Project",
        name=f"mmd_trying_batch_{kernel_type}_lr{lr}_lambda{lambda_mmd}_batch{src_loader.batch_size}_epochs{epochs}",
        config={
            "method": "MMD",
            "epochs": epochs,
            "batch_size": src_loader.batch_size,
            "lr": lr,
            "optimizer": "Adam",
            "lambda_mmd": lambda_mmd,
        }
    )

    # Initialize Model with return_features=True
    if model is None:
        model = UNet(num_classes, return_features=True).to(device)
    else:
        model = model.to(device)
        model.return_features = True

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    model = train_model_mmd(
        model=model,
        src_loader=src_loader,
        tgt_train_loader=tgt_train_loader,
        tgt_val_loader=tgt_val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        lambda_mmd=lambda_mmd,
        num_epochs=epochs,
        kernel_type=kernel_type
    )

    wandb.finish()
    return model






if __name__ == "__main__":
    
    # Configuration
    BATCH_SIZE = 8
    EPOCHS = 50
    LR = 1e-4 # 1e-5
    LAMBDA_MMD = 0.5 # 0.01 # Weight for the adaptation loss
    KERNEL_TYPE = 'rbf' # 'rbf', 'linear', 'poly', 'sigmoid'
    NUM_WORKERS = 2  # Set to 0 if debugging on Windows causes issues


    transform = T.Compose([
        T.Resize((256, 256)), 
        T.ToTensor()
    ])

    print("Initializing Datasets...")
    
    # Use this to learn the 'Task' (What is a car?)
    src_dataset = SegmentationDataset(
        images_dir='/datafast/105-1/Datasets/INTERNS/anavarror/advanced/datasets/images',
        masks_dir='/datafast/105-1/Datasets/INTERNS/anavarror/advanced/datasets/repro_10k_segmentations/VOC2012/SegmentationObject',
        transform=transform
    )
    
    # We don't need a source validation set because high performance on Sim10k 
    # doesn't guarantee performance on Cityscapes. We validate on Cityscapes directly.
    src_loader = DataLoader(src_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    # Use this for MMD alignment (making features look real)
    tgt_train_dataset = UnlabeledImageDataset(
        images_dir=r"/datafast/105-1/Datasets/INTERNS/anavarror/advanced/images/train",
        transform=transform
    )
    tgt_train_loader = DataLoader(tgt_train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    # Use this to measure success.
    tgt_val_dataset = SegmentationDataset(
        images_dir=r"/datafast/105-1/Datasets/INTERNS/anavarror/advanced/images/val",
        masks_dir=r'/datafast/105-1/Datasets/INTERNS/anavarror/advanced/segmentations_filtered/val',
        transform=transform
    )
    tgt_val_loader = DataLoader(tgt_val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # Sanity Checks
    if len(src_dataset) == 0: raise ValueError("Source dataset empty!")
    if len(tgt_train_dataset) == 0: raise ValueError("Target Train dataset empty!")
    if len(tgt_val_dataset) == 0: raise ValueError("Target Val dataset empty!")

    print(f"Source Samples (Train): {len(src_dataset)}")
    print(f"Target Samples (Adapt): {len(tgt_train_dataset)}")
    print(f"Target Samples (Test):  {len(tgt_val_dataset)}")

    start_training = datetime.datetime.now()
    print(f'START TIME TRAINING {start_training}')

    # Run Training
    run_unet_mmd(
        src_loader=src_loader,
        tgt_train_loader=tgt_train_loader,
        tgt_val_loader=tgt_val_loader,
        model=None,
        epochs=EPOCHS,
        lr=LR,
        lambda_mmd=LAMBDA_MMD,
        kernel_type=KERNEL_TYPE,
    )

    finish_training = datetime.datetime.now() - start_training
    print(f'TOTAL TIME TRAINING {finish_training}')