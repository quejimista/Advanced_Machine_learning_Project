
import os
import warnings
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore") # Ignora todo por defecto (nuclear option para limpiar consola)
warnings.filterwarnings("ignore", module="pydantic")
warnings.filterwarnings("ignore", message=".*The 'repr' attribute.*")
warnings.filterwarnings("ignore", message=".*The 'frozen' attribute.*")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=Warning)
import torch
import torch.nn as nn
from unet import calc_loss
import time
from collections import defaultdict
import copy
import tempfile
from torch.optim import lr_scheduler
import warnings
import wandb

#implementation of the coral loss. In the project to compute the total loss of the model 
#is the segmentation loss + the coral loss * lambda parameter.

#it is meant to be used after global pooling i believe, so for example when shape is (8, 128)
#because calculating the covariance with matrix shape (batch, channels, width, height) is VERY expensive

import torch
import torch.nn as nn

class CoralLoss(nn.Module):
    def __init__(self, scale=1.0):
        """
        scale: optional factor to bring CORAL loss to comparable magnitude with task loss
        """
        super().__init__()
        # self.scale = scale


    def forward(self, f_source: torch.Tensor, f_target: torch.Tensor):
        """
        f_source, f_target: feature maps from U-Net [B, C, H, W]
        """
        assert f_source.device == f_target.device, "Features must be on the same device"

        # ---- 1. Global Average Pooling ----
        # [B, C, H, W] -> [B, C]
        f_source = f_source.mean(dim=[2, 3])
        f_target = f_target.mean(dim=[2, 3])

        # ---- 2. Normalize per channel ----
        #f_source = (f_source - f_source.mean(dim=0, keepdim=True)) / (f_source.std(dim=0, keepdim=True) + 1e-6)
        #f_target = (f_target - f_target.mean(dim=0, keepdim=True)) / (f_target.std(dim=0, keepdim=True) + 1e-6)


        # f_source = f_source * 100
        # f_target = f_target * 100 #no need anymore since I solved the problem with the relus
        # ---- 3. Compute covariance ----
        cov_s = self.compute_covariance(f_source)
        cov_t = self.compute_covariance(f_target)
        

        # ---- 4. Frobenius norm ----
        d = f_source.size(1)  #feature dimension (d)
        diff = cov_s - cov_t
        #loss = torch.norm(diff, p='fro')**2 / (4 * d * d)
        loss = torch.norm(diff, p='fro')**2
        

        #optional scaling
        # loss = loss * self.scale

        return loss

    def compute_covariance(self, features):
        """
        Computes covariance of a [B, C] matrix.
        Returns [C, C] matrix.
        """

        #features_transposed: [C, B]
        #features = [B, C]
        # result = [C, C]
        n = features.size(0)
        mean_features = torch.mean(features, dim=0, keepdim=True)
        features_centered = features - mean_features
        covariance = (features_centered.t() @ features_centered) / (n - 1)
        return covariance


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
    T.Resize((128, 128)), #resize
    T.ToTensor()
])




# Initialize model
# model = UNet(num_classes, return_features=True).to(device)

# # Load pretrained weights
# pretrained_path = "best_model.pth"
# state_dict = torch.load(pretrained_path, map_location=device)
# model.load_state_dict(state_dict)

# for param in model.parameters():
#     param.requires_grad = True


def train_model_coral(model, src_loader, tgt_loader, val_loader,
                      optimizer, scheduler, lambda_coral=0.1, num_epochs=25):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = float('inf')

    #iterators to sync source and target, this way it doesnt end when one ends.
    #no worries if they have different lengths
    def cycle(loader):
        while True:
            for batch in loader:
                yield batch

    src_iter = cycle(src_loader)
    tgt_iter = cycle(tgt_loader)
    target_lambda = lambda_coral

    for epoch in range(num_epochs):
        if epoch < 5:
            current_lambda = 0
            phase_name = "WARMING UP"
        else:
            current_lambda = target_lambda
            phase_name = "ADAPTATION"
        print(f'\nEpoch {epoch}/{num_epochs-1} | Phase: {phase_name} | Lambda: {current_lambda}')
        print(f'Epoch {epoch}/{num_epochs-1}')
        print('-' * 20)
        start_time = time.time()

        #train phase
        model.train()
        metrics = defaultdict(float)
        epoch_samples = 0

        #iter num = source iterations
        print(f"Source loader length: {len(src_loader)}")
        for i in range(len(src_loader)):

            
            # ---- SOURCE ----
            inputs_s, labels_s = next(src_iter)
            inputs_s = inputs_s.to(device)
            labels_s = labels_s.to(device)

            # ---- TARGET ----
            inputs_t, _ = next(tgt_iter)  #no need for labels
            inputs_t = inputs_t.to(device)

            optimizer.zero_grad()

            # ---- Forward SOURCE ----
            preds_s, feats_dict_s = model(inputs_s)

            # CE + DICE loss
            seg_loss = calc_loss(preds_s, labels_s, metrics,bce_weight=0.1)

            # ---- Forward TARGET ----
            _, feats_dict_t = model(inputs_t)
            total_coral_loss = 0.0
            for key in feats_dict_s:
                #compute CORAL for each layer indepently
                layer_loss = criterion(feats_dict_s[key], feats_dict_t[key])
                total_coral_loss += layer_loss
            # CORAL loss
            
            batch_size = inputs_s.size(0)
            metrics['coral'] += total_coral_loss.item() * batch_size
            weighted_coral = current_lambda * total_coral_loss
            metrics['loss'] += weighted_coral.item() * batch_size

            # ---- Combined loss ----
            loss = seg_loss + weighted_coral

            # ---- Backprop ----
            loss.backward()
            optimizer.step()

            epoch_samples += inputs_s.size(0)
            if i % 20 == 0:
                print(f"Epoch {epoch}: Batch {i} | Loss: {loss.item():.4f} | Seg: {seg_loss.item():.4f} | Coral(W): {weighted_coral.item():.4e} | Coral(Raw): {total_coral_loss.item():.4e}")

        #average metrics
        avg_total_loss = metrics['loss'] / epoch_samples
        avg_bce = metrics['bce'] / epoch_samples
        avg_dice = metrics['dice'] / epoch_samples
        avg_coral_total = metrics['coral'] / epoch_samples

        print(f"\nTRAIN SUMMARY EP {epoch}: Loss: {avg_total_loss:.4f} | BCE: {avg_bce:.4f} | DiceLoss: {avg_dice:.4f} | RawCoral: {avg_coral_total:.4e}")

        wandb.log({
            "train/loss": avg_total_loss,
            "train/bce": avg_bce,
            "train/dice": avg_dice,
            "train/coral_raw": avg_coral_total,
            "train/coral_weighted": weighted_coral,
            "train/lambda": current_lambda,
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
                out = model(inputs)
                if isinstance(out, tuple): 
                    preds = out[0]
                else: 
                    preds = out
                calc_loss(preds, labels, val_metrics) #no need to asign because its a dict passed as reference, no need to get it as computational graph
                val_samples += inputs.size(0)

        val_loss = val_metrics['loss'] / val_samples
        val_bce = val_metrics['bce'] / val_samples
        val_dice = val_metrics['dice'] / val_samples
        # val_coral = val_metrics['coral'] / val_samples

        print(f"VAL SUMMARY   EP {epoch}: Loss: {val_loss:.4f} | DiceLoss: {val_dice:.4f}")
        print("-" * 80)

        wandb.log({
            "val/loss": val_loss,
            "val/bce": val_bce,
            "val/dice": val_dice,
            # "val/coral": val_coral, #no such thing as val coral loss i think
        })

        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())

            tmp = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
            tmp.close()  #close it so that torch.save can write to it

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

    run_name = f"Coral_L{lambda_coral}_lr{lr}_BS{src_loader.batch_size}"
    wandb.init(
        project="sim10k_unet_segmentation_coral",
        entity="advancedML_Project",
        name=run_name,
        config={
            "epochs": epochs,
            "batch_size": src_loader.batch_size,
            "lr": lr,
            "optimizer": "Adam",
            "scheduler_step": 20,
            "gamma": 0.1,
            "lambda_coral": lambda_coral,
        }
        # mode = 'offline' #remove this line when running with wandb online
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

if __name__ == "__main__":


    tgt_dataset = SegmentationDataset(
    images_dir='datasets/CITYSCAPES/images/train',
    masks_dir='datasets/CITYSCAPES/segmentations_filtered/train',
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
    LAMBDA = 200

    tgt_train_dataset, tgt_val_dataset = random_split(tgt_dataset, [train_size, val_size])

    # DataLoaders
    src_loader = DataLoader(src_dataset, batch_size=32, shuffle=True, num_workers = 4)
    tgt_train_loader = DataLoader(tgt_train_dataset, batch_size=32, shuffle=True, num_workers = 4)
    tgt_val_loader= DataLoader(tgt_val_dataset, batch_size=32, shuffle=False, num_workers = 4)
    criterion = CoralLoss()

    # Val and test or only val??

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_classes = 1  # Adjust for target task if needed

    run_unet_coral(src_loader=src_loader,
                tgt_train_loader=tgt_train_loader,
                val_loader=tgt_val_loader,
                model=None,
                epochs=50,
                lr=1e-4,
                lambda_coral=LAMBDA)

