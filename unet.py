import torch
from torch import nn
import torchvision.transforms.functional
from torchvision import transforms, datasets, models
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
import time
import copy
from collections import defaultdict
import wandb
import io
import os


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

                checkpoint_path = os.path.join("Advanced_Machine_learning_Project/checkpoints", "best_unet_ft_25perc.pth")
                torch.save(best_model_wts, checkpoint_path)

                artifact = wandb.Artifact('best_unet_model_ft', type='model')
                artifact.add_file(checkpoint_path, name="best_unet_ft_25perc.pth")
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