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
from collections import defaultdict
import copy
import wandb

from unet import UNet, calc_loss
from dataloader import SegmentationDataset, UnlabeledImageDataset




class MMDLoss(nn.Module):
    def __init__(self, kernel_mul=2.0, kernel_num=5):
        super(MMDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None

    def gaussian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        
        # L2 distance
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2) 
        
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2 - n_samples)
            
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
        
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source_features, target_features):
        # Global Average Pooling: (B, C, H, W) -> (B, C)
        # We must flatten spatial dimensions to compute MMD efficiently
        if len(source_features.shape) == 4:
            source_features = source_features.mean(dim=[2, 3])
            target_features = target_features.mean(dim=[2, 3])

        batch_size = source_features.size(0)
        kernels = self.gaussian_kernel(source_features, target_features,
                                     kernel_mul=self.kernel_mul, 
                                     kernel_num=self.kernel_num, 
                                     fix_sigma=self.fix_sigma)
        
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        
        loss = torch.mean(XX + YY - XY - YX)
        return loss




def train_model_mmd(model, src_loader, tgt_train_loader, tgt_val_loader,
                    optimizer, scheduler, lambda_mmd=0.25, num_epochs=25):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_target_dice = 0.0 # Track best Dice on Target (Real World)
    
    mmd_criterion = MMDLoss()

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch}/{num_epochs-1}')
        print('-' * 20)
        start_time = time.time()

        # --- TRAIN PHASE ---
        model.train()
        metrics = defaultdict(float)
        epoch_samples = 0
        
        # Iterator for Unlabeled Target Data
        target_iter = iter(tgt_train_loader)

        for i, (inputs_s, labels_s) in enumerate(src_loader):
            inputs_s = inputs_s.to(device)
            labels_s = labels_s.to(device)

            # Get target batch (cycle if needed)
            try:
                batch_t = next(target_iter)
            except StopIteration:
                target_iter = iter(tgt_train_loader)
                batch_t = next(target_iter)
            
            # Handle dataset format (image vs tuple)
            if isinstance(batch_t, (list, tuple)):
                inputs_t = batch_t[0]
            else:
                inputs_t = batch_t
            inputs_t = inputs_t.to(device)

            optimizer.zero_grad()

            # 1. Forward Source (Sim10k) -> Returns Preds + Features
            preds_s, feats_s = model(inputs_s)
            
            # 2. Forward Target (Cityscapes) -> Returns Features only
            _, feats_t = model(inputs_t)

            # 3. Calculate Losses
            # Task Loss (Segmentation) on Source
            seg_loss = calc_loss(preds_s, labels_s, metrics) 
            
            # Adaptation Loss (MMD) between Source and Target Features
            mmd_loss = mmd_criterion(feats_s, feats_t)
            
            # Total Loss
            total_loss = seg_loss + (lambda_mmd * mmd_loss)
            
            # 4. Backward
            total_loss.backward()
            optimizer.step()

            # Logging
            batch_size = inputs_s.size(0)
            metrics['seg_loss'] += seg_loss.item() * batch_size 
            metrics['loss'] += total_loss.item() * batch_size 
            metrics['mmd'] += mmd_loss.item() * batch_size
            epoch_samples += batch_size

        # Average Train Metrics
        avg_loss = metrics['loss'] / epoch_samples
        avg_seg = metrics['seg_loss'] / epoch_samples
        avg_dice = metrics['dice'] / epoch_samples # This is Source Dice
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

        # --- VALIDATION PHASE (Target / Cityscapes) ---
        # Crucial: We validate on the REAL images to see if adaptation worked
        model.eval()
        val_metrics = defaultdict(float)
        val_samples = 0

        with torch.no_grad():
            for inputs, labels in tgt_val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                preds, _ = model(inputs)
                _ = calc_loss(preds, labels, val_metrics)
                val_samples += inputs.size(0)

        val_loss = val_metrics['loss'] / val_samples
        val_dice = val_metrics['dice'] / val_samples

        print(f"Val   | Tgt Dice: {val_dice:.4f} | Tgt Loss: {val_loss:.4f}")

        wandb.log({
            "val/target_dice": val_dice,
            "val/target_loss": val_loss,
        })

        # --- CHECKPOINTING ---
        # Save model if Target Dice improves
        if val_dice > best_target_dice:
            best_target_dice = val_dice
            best_model_wts = copy.deepcopy(model.state_dict())
            
            checkpoint_dir = "Advanced_Machine_learning_Project/checkpoints"
            os.makedirs(checkpoint_dir, exist_ok=True)
            save_path = os.path.join(checkpoint_dir, "best_unet_mmd.pth")
            
            torch.save(best_model_wts, save_path)
            
            # Log to WandB
            try:
                artifact = wandb.Artifact('best_unet_mmd', type='model')
                artifact.add_file(save_path)
                wandb.log_artifact(artifact)
            except Exception as e:
                print(f"WandB artifact log failed (minor): {e}")

            print(f"--> Best model saved with Target Dice: {best_target_dice:.4f}")

        scheduler.step()
        elapsed = time.time() - start_time
        print(f"Time: {elapsed//60:.0f}m {elapsed%60:.0f}s")

    print(f'Best Target Dice: {best_target_dice:.4f}')
    model.load_state_dict(best_model_wts)
    return model




def run_unet_mmd(src_loader, tgt_train_loader, tgt_val_loader,
                 model=None, epochs=25, lr=1e-4, lambda_mmd=0.25):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_classes = 1

    wandb.init(
        project="sim10k_unet_segmentation_mmd",
        entity="advancedML_Project",
        name=f"mmd_lr{lr}_lambda{lambda_mmd}_batch{src_loader.batch_size}_epochs{epochs}",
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
        num_epochs=epochs
    )

    wandb.finish()
    return model


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    
    # Configuration
    BATCH_SIZE = 8
    EPOCHS = 50
    LR = 1e-5
    LAMBDA_MMD = 0.5 # Weight for the adaptation loss
    NUM_WORKERS = 2  # Set to 0 if debugging on Windows causes issues

    transform = T.Compose([
        T.Resize((256, 256)), 
        T.ToTensor()
    ])

    print("Initializing Datasets...")
    
    # Use this to learn the 'Task' (What is a car?)
    src_dataset = SegmentationDataset(
        images_dir='datasets/images',
        masks_dir='datasets/repro_10k_segmentations/VOC2012/SegmentationObject',
        transform=transform
    )
    
    # We don't need a source validation set because high performance on Sim10k 
    # doesn't guarantee performance on Cityscapes. We validate on Cityscapes directly.
    src_loader = DataLoader(src_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    # Use this for MMD alignment (making features look real)
    tgt_train_dataset = UnlabeledImageDataset(
        images_dir=r"C:\Users\ainav\OneDrive\Documents\Uni\4th_year\1st_semester\advanced_ml\project\cityscapes\images\train",
        transform=transform
    )
    tgt_train_loader = DataLoader(tgt_train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    # Use this to measure success.
    tgt_val_dataset = SegmentationDataset(
        images_dir=r"C:\Users\ainav\OneDrive\Documents\Uni\4th_year\1st_semester\advanced_ml\project\cityscapes\images\val",
        masks_dir=r'C:\Users\ainav\OneDrive\Documents\Uni\4th_year\1st_semester\advanced_ml\project\cityscapes\segmentations_filtered\val',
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

    # Run Training
    run_unet_mmd(
        src_loader=src_loader,
        tgt_train_loader=tgt_train_loader,
        tgt_val_loader=tgt_val_loader,
        model=None,
        epochs=EPOCHS,
        lr=LR,
        lambda_mmd=LAMBDA_MMD
    )