import torch
import torch.nn as nn
from unet import calc_loss
import wandb
import time
from collections import defaultdict
import copy
import tempfile
from torch.optim import lr_scheduler


#implementation of the coral loss. In the project to compute the total loss of the model 
#is the segmentation loss + the coral loss * lambda parameter.

#it is meant to be used after global pooling i believe, so for example when shape is (8, 128)
#because calculating the covariance with matrix shape (batch, channels, width, height) is VERY expensive

class CoralLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, f_source: torch.Tensor, f_target: torch.Tensor):
        """
        f_source, f_target: feature maps from U-Net [B, C, H, W]
        """
        B, C, H, W = f_source.shape

        #flatten spatial dimensions
        f_source = f_source.view(B, -1)  # [B, C*H*W]
        f_target = f_target.view(B, -1)

        d = f_source.shape[1]  # feature dimension after flatten

        #center the features
        f_source_centered = f_source - f_source.mean(dim=0, keepdim=True)
        f_target_centered = f_target - f_target.mean(dim=0, keepdim=True)

        #covariance matrices
        cov_s = (f_source_centered.T @ f_source_centered) / (B - 1)
        cov_t = (f_target_centered.T @ f_target_centered) / (B - 1)

        #frobenius norm of covariance difference
        diff = cov_s - cov_t
        loss = torch.norm(diff, p="fro")**2 / (4 * d * d)

        return loss
# f_s = torch.randn(8, 128) #example source batch
# f_t = torch.randn(8, 128) #example target batch


# loss_fn = CoralLoss()
# loss_value = loss_fn(f_s, f_t)
# print("CORAL loss:", loss_value.item())

from unet import UNet, run_unet
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from dataloader import SegmentationDataset

# Cityscapes dataset
transform = T.Compose([
    T.Resize((256, 256)), #resize to 256x256
    T.ToTensor()
])

tgt_dataset = SegmentationDataset(
    images_dir='datasets/cityscapes',
    masks_dir='datasets/cityscapes_segmentations',
    transform=transform
)


src_dataset = SegmentationDataset(
    images_dir='datasets/images',
    masks_dir='datasets/repro_10k_segmentations/VOC2012/SegmentationObject',
    transform=transform
)

# train/val split ratio
val_ratio = 0.2   # 20% validation
train_size = int(len(tgt_dataset) * (1 - val_ratio))
val_size   = len(tgt_dataset) - train_size
LAMBDA = 0.1

tgt_train_dataset, tgt_val_dataset = random_split(tgt_dataset, [train_size, val_size])

# DataLoaders
src_loader = DataLoader(src_dataset, batch_size=8, shuffle=True)
tgt_train_loader = DataLoader(tgt_train_dataset, batch_size=8, shuffle=True)
tgt_val_loader   = DataLoader(tgt_val_dataset, batch_size=8, shuffle=False)

# Val and test or only val??

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
num_classes = 1  # Adjust for target task if needed

# Initialize model
model = UNet(num_classes, return_features=True).to(device)

# Load pretrained weights
pretrained_path = "best_model.pth"
state_dict = torch.load(pretrained_path, map_location=device)
model.load_state_dict(state_dict)

for param in model.parameters():
    param.requires_grad = True


def train_model_coral(model, src_loader, tgt_loader, val_loader,
                      optimizer, scheduler, lambda_coral=0.1, num_epochs=25):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = float('inf')

    #iterators to sync source and target
    def cycle(loader):
        while True:
            for batch in loader:
                yield batch

    src_iter = cycle(src_loader)
    tgt_iter = cycle(tgt_loader)

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs-1}')
        print('-' * 20)
        start_time = time.time()

        #train phase
        model.train()
        metrics = defaultdict(float)
        epoch_samples = 0

        #iter num = source iterations
        for _ in range(len(src_loader)):
            
            # ---- SOURCE ----
            inputs_s, labels_s = next(src_iter)
            inputs_s = inputs_s.to(device)
            labels_s = labels_s.to(device)

            # ---- TARGET ----
            inputs_t, _ = next(tgt_iter)  #no need for labels
            inputs_t = inputs_t.to(device)

            optimizer.zero_grad()

            # ---- Forward SOURCE ----
            preds_s, feats_s = model(inputs_s)

            # CE + DICE loss
            seg_loss = calc_loss(preds_s, labels_s, metrics)

            # ---- Forward TARGET ----
            _, feats_t = model(inputs_t)

            # CORAL loss
            c_loss = CoralLoss(feats_s, feats_t)

            # ---- Combined loss ----
            loss = seg_loss + lambda_coral * c_loss

            # ---- Backprop ----
            loss.backward()
            optimizer.step()

            epoch_samples += inputs_s.size(0)

        #average metrics
        avg_loss = metrics['loss'] / epoch_samples
        avg_bce = metrics['bce'] / epoch_samples
        avg_dice = metrics['dice'] / epoch_samples

        print(f"train - loss: {avg_loss:.4f}, bce: {avg_bce:.4f}, dice: {avg_dice:.4f}")

        wandb.log({
            "train/loss": avg_loss,
            "train/bce": avg_bce,
            "train/dice": avg_dice,
            "epoch": epoch,
            "lr": optimizer.param_groups[0]['lr']
        })

        #val phase
        model.eval()
        val_metrics = defaultdict(float)
        val_samples = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                preds, _ = model(inputs)
                v_loss = calc_loss(preds, labels, val_metrics)

                val_samples += inputs.size(0)

        val_loss = val_metrics['loss'] / val_samples
        val_bce = val_metrics['bce'] / val_samples
        val_dice = val_metrics['dice'] / val_samples

        print(f"val   - loss: {val_loss:.4f}, bce: {val_bce:.4f}, dice: {val_dice:.4f}")

        wandb.log({
            "val/loss": val_loss,
            "val/bce": val_bce,
            "val/dice": val_dice,
        })

        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())

            with tempfile.NamedTemporaryFile(suffix=".pth") as tmp:
                torch.save(best_model_wts, tmp.name)
                artifact = wandb.Artifact('best_unet_model_coral', type='model')
                artifact.add_file(tmp.name, name='best_model.pth')
                wandb.log_artifact(artifact)

        scheduler.step()
        elapsed = time.time() - start_time
        print(f"Epoch time: {elapsed//60:.0f}m {elapsed%60:.0f}s\n")

    print(f'Best validation loss: {best_loss:.4f}')
    model.load_state_dict(best_model_wts)
    return model




def run_unet_coral(src_loader, tgt_train_loader, val_loader,
                   model=None, epochs=25, lr=1e-4, lambda_coral=0.1):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_classes = 1

    wandb.init(
        project="sim10k_unet_segmentation_coral",
        entity="advancedML_Project",
        config={
            "epochs": epochs,
            "batch_size": src_loader.batch_size,
            "lr": lr,
            "optimizer": "Adam",
            "scheduler_step": 20,
            "gamma": 0.1,
            "lambda_coral": lambda_coral
        }
    )

    #init the model if not passed, return_features=True for CORAL
    if model is None:
        model = UNet(num_classes, return_features=True).to(device)
    else:
        #pass model to device
        model = model.to(device)
        model.return_features = True

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    #train CORAL
    model = train_model_coral(
        model=model,
        src_loader=src_loader,
        tgt_loader=tgt_train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        lambda_coral=lambda_coral,
        num_epochs=epochs
    )

    wandb.finish()
    return model

run_unet_coral(src_loader=src_loader,
               tgt_train_loader=tgt_train_loader,
               val_loader=tgt_val_loader,
               model=model,
               epochs=50,
               lr=1e-5,
               lambda_coral=0.1)