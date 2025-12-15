import os
import warnings
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import time
from collections import defaultdict
import copy
import tempfile
from torch.optim import lr_scheduler
import wandb
import numpy as np
import random
from torch.utils.data import DataLoader, random_split, Dataset
import torchvision.transforms as T
from unet import UNet, calc_loss, run_unet
from dataloader import SegmentationDataset

def low_freq_mutate(amp_src, amp_trg, L=0.1):
    """
    Swap the low-frequency amplitude (style) from amp_trg to amp_src.
    """
    _, h, w = amp_src.size()
    b = (np.floor(np.amin((h,w))*L)).astype(int)     # Size of the central window
    
    # Create mask for center (low frequencies)
    mask = torch.zeros((h, w), dtype=torch.float32, device=amp_src.device)
    c_h, c_w = int(h/2), int(w/2)
    
    h1, h2 = max(0, c_h-b), min(c_h+b, h)
    w1, w2 = max(0, c_w-b), min(c_w+b, w)
    mask[h1:h2, w1:w2] = 1

    #swap: The new amplitude is the Source amplitude everywhere, EXCEPT in the center (Target style)
    amp_src = amp_src * (1 - mask) + amp_trg * mask
    return amp_src

def FDA_source_to_target(src_img, trg_img, beta=0.01):
    """
    Transfiere el estilo de trg_img a src_img usando FFT.
    """
    # 1. FFT
    fft_src = torch.fft.fft2(src_img.clone())
    fft_trg = torch.fft.fft2(trg_img.clone())

    # 2. extract Amplitude and Phase
    amp_src, pha_src = torch.abs(fft_src), torch.angle(fft_src)
    amp_trg, pha_trg = torch.abs(fft_trg), torch.angle(fft_trg)

    # 3. Shift to center low frequencies
    amp_src_shift = torch.fft.fftshift(amp_src)
    amp_trg_shift = torch.fft.fftshift(amp_trg)

    # 4. Mutate style (FDA)
    amp_src_shift = low_freq_mutate(amp_src_shift, amp_trg_shift, L=beta)

    # 5. Inverse Shift
    amp_src_new = torch.fft.ifftshift(amp_src_shift)

    # 6. Reconstruct image (IFFT)
    fft_src_new = amp_src_new * torch.exp(1j * pha_src)
    src_in_trg = torch.fft.ifft2(fft_src_new)

    # 7. Real part and clamp
    src_in_trg = torch.real(src_in_trg)
    src_in_trg = torch.clamp(src_in_trg, 0, 1)

    return src_in_trg

class FDA_DatasetWrapper(Dataset):
    """
    wraps the source dataset (Sim10k) and the target dataset (Cityscapes).
    Each time it requests an image from Sim10k, it applies the style of a random Cityscapes image.
    """
    def __init__(self, source_dataset, target_dataset, beta=0.01):
        self.source_dataset = source_dataset
        self.target_dataset = target_dataset
        self.beta = beta
        self.target_indices = list(range(len(target_dataset)))

    def __len__(self):
        return len(self.source_dataset)

    def __getitem__(self, idx):
        # 1. Get source image and mask (Sim10k)
        img_src, mask_src = self.source_dataset[idx]
        
        # 2. Get random target image (Cityscapes) to steal style
        rand_idx = random.choice(self.target_indices)
        img_trg, _ = self.target_dataset[rand_idx] # Ignore target mask

        # 3. Apply FDA if beta > 0
        if self.beta > 0:
            # Ensure they are float tensors in [0, 1] and same dimension    
            if img_src.shape != img_trg.shape:
                 # If resize rounding error causes mismatch, force resize target to source
                 resize_op = T.Resize((img_src.shape[1], img_src.shape[2]))
                 img_trg = resize_op(img_trg)

            img_src = FDA_source_to_target(img_src, img_trg, beta=self.beta)

        return img_src, mask_src


#training loop with FDA
def train_model_fda(model, train_loader, val_loader, optimizer, scheduler, num_epochs=25, bce_weight=0.3):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = float('inf')

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch}/{num_epochs-1}')
        print('-' * 20)
        start_time = time.time()

        # ---- TRAIN PHASE ----
        model.train()
        metrics = defaultdict(float)
        epoch_samples = 0

        # Now it's a simple loop, because the DataLoader already gives us "adapted" images
        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            # Forward (Standard U-Net)
            outputs = model(inputs) # No need for the return_features=True like coral
            
            # Loss (supervised)
            loss = calc_loss(outputs, labels, metrics, bce_weight=0.3) #modify if necessary

            loss.backward()
            optimizer.step()

            epoch_samples += inputs.size(0)
            
            if i % 20 == 0:
                print(f"Epoch {epoch}: Batch {i} | Loss: {loss.item():.4f}")

        # Train Metrics
        avg_loss = metrics['loss'] / epoch_samples
        avg_dice = metrics['dice'] / epoch_samples
        
        print(f"TRAIN EP {epoch}: Loss: {avg_loss:.4f} | Dice: {avg_dice:.4f}")
        
        wandb.log({
            "train/loss": avg_loss,
            "train/dice": avg_dice,
            "epoch": epoch,
            "lr": optimizer.param_groups[0]['lr']
        })

        # ---- VALIDATION PHASE (Cityscapes Real) ----
        model.eval()
        val_metrics = defaultdict(float)
        val_samples = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                calc_loss(outputs, labels, val_metrics)
                val_samples += inputs.size(0)

        val_loss = val_metrics['loss'] / val_samples
        val_dice = val_metrics['dice'] / val_samples

        print(f"VAL   EP {epoch}: Loss: {val_loss:.4f} | Dice: {val_dice:.4f}")
        
        wandb.log({
            "val/loss": val_loss,
            "val/dice": val_dice,
        })

        # Save Best Model
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            
            # Save artifact to wandb
            tmp = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
            tmp.close()
            torch.save(best_model_wts, tmp.name)
            artifact = wandb.Artifact('best_unet_fda', type='model')
            artifact.add_file(tmp.name, name='best_model.pth')
            wandb.log_artifact(artifact)

        scheduler.step()
        
        elapsed = time.time() - start_time
        print(f"Epoch time: {elapsed//60:.0f}m {elapsed%60:.0f}s")

    print(f'Best validation loss: {best_loss:.4f}')
    model.load_state_dict(best_model_wts)
    return model

def run_unet_fda(src_dataset, tgt_train_dataset, val_loader, epochs=25, lr=1e-4, beta=0.01, bce_weight=0.3):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Wrap datasets for FDA
    #this creates the "Mutant" dataset: Sim10k content + Cityscapes style
    fda_train_dataset = FDA_DatasetWrapper(src_dataset, tgt_train_dataset, beta=beta)
    
    # DataLoader for the FDA dataset
    fda_loader = DataLoader(fda_train_dataset, batch_size=32, shuffle=True, num_workers=4)

    run_name = f"FDA_Beta{beta}_lr{lr}"
    wandb.init(
        project="sim10k_unet_segmentation_fda",
        entity="advancedML_Project",
        name=run_name,
        config={
            "method": "FDA",
            "epochs": epochs,
            "lr": lr,
            "beta": beta,
            "bce_weight": bce_weight
        }
    )

    model = UNet(out_channels = 1).to(device) # Standard UNet
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

    model = train_model_fda(
        model=model,
        train_loader=fda_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=epochs,
        bce_weight=bce_weight
    )

    wandb.finish()
    return model

# ==========================================
# 3. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    # Define Transforms (Resize is critical for FDA to work easily)
    transform = T.Compose([
        T.Resize((128, 128)),
        T.ToTensor()
    ])

    # 1. Load Source (Sim10k)
    src_dataset = SegmentationDataset(
        images_dir='Advanced_Machine_learning_Project/datasets/images',
        masks_dir='Advanced_Machine_learning_Project/datasets/repro_10k_segmentations/VOC2012/SegmentationObject',
        transform=transform
    )

    # 2. Load Target (Cityscapes)
    tgt_dataset = SegmentationDataset(
        images_dir='cityscapes/images/train',
        masks_dir='cityscapes/segmentations_filtered/train',
        transform=transform
    )

    # Split Target for Validation
    val_ratio = 0.2
    train_size = int(len(tgt_dataset) * (1 - val_ratio))
    val_size   = len(tgt_dataset) - train_size
    
    tgt_train_dataset, tgt_val_dataset = random_split(tgt_dataset, [train_size, val_size])
    
    # Validation Loader (Cityscapes Real)
    tgt_val_loader = DataLoader(tgt_val_dataset, batch_size=32, shuffle=False, num_workers=4)

    # 3. Run FDA Training
    run_unet_fda(
        src_dataset=src_dataset,
        tgt_train_dataset=tgt_train_dataset,
        val_loader=tgt_val_loader,
        epochs=50,
        lr=1e-4,
        beta=0.005,
        bce_weight=0.7
    )