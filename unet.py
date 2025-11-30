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


# # Training function
# def train_model(model, train_loader, val_loader, optimizer, scheduler, num_epochs=25):
#     dataloaders = {
#         'train': train_loader,
#         'val': val_loader
#         }
    
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     best_model_wts = copy.deepcopy(model.state_dict())
#     best_loss = 1e10

#     for epoch in range(num_epochs):
#         print('Epoch {}/{}'.format(epoch, num_epochs - 1))
#         print('-' * 10)

#         since = time.time()

#         # Each epoch has a training and validation phase
#         for phase in ['train', 'val']:
#             if phase == 'train':
#                 model.train()  # Set model to training mode
#             else:
#                 model.eval()  # Set model to evaluate mode

#             metrics = defaultdict(float)
#             epoch_samples = 0

#             for inputs, labels in dataloaders[phase]:
#                 inputs = inputs.to(device)
#                 labels = labels.to(device)

#                 # zero the parameter gradients
#                 optimizer.zero_grad()

#                 # forward
#                 # track history if only in train
#                 with torch.set_grad_enabled(phase == 'train'):
#                     outputs = model(inputs)
#                     loss = calc_loss(outputs, labels, metrics)

#                     # backward + optimize only if in training phase
#                     if phase == 'train':
#                         loss.backward()
#                         optimizer.step()

#                 # statistics
#                 epoch_samples += inputs.size(0)

#             print_metrics(metrics, epoch_samples, phase)
#             epoch_loss = metrics['loss'] / epoch_samples

#             wandb.log({
#             f"{phase}/loss": epoch_loss,
#             f"{phase}/bce": metrics['bce'] / epoch_samples,
#             f"{phase}/dice": metrics['dice'] / epoch_samples,
#             "epoch": epoch,
#             "lr": optimizer.param_groups[0]["lr"]
#             })

#             # deep copy the model
#             if phase == 'val' and epoch_loss < best_loss:
#                 print("saving best model")
#                 best_loss = epoch_loss
#                 best_model_wts = copy.deepcopy(model.state_dict())

#                 # upload checkpoint to wandb
#                 torch.save(best_model_wts, "best_model.pth")
#                 wandb.save("best_model.pth")

#             if phase == "val" and epoch % 5 == 0:   # log only first epoch or change logic
#                 pred_masks = torch.sigmoid(outputs) > 0.5
#                 wandb.log({
#                     "examples": [
#                         wandb.Image(inputs[i].cpu(), masks={
#                             "predictions": pred_masks[i].float().cpu(),
#                             "ground_truth": labels[i].float().cpu()
#                         }) for i in range(min(4, inputs.size(0)))
#                     ]
#                 })

#         scheduler.step()
#         print(f"Epoch {epoch}: LR = {optimizer.param_groups[0]['lr']}")


#         time_elapsed = time.time() - since
#         print('{:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

#     print('Best val loss: {:4f}'.format(best_loss))

#     # load best model weights
#     model.load_state_dict(best_model_wts)
#     return model


# # Training + Evaluation Loop
# def run_unet(train_loader, val_loader):
#     num_class = 1
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#     wandb.init(
#         project="sim10k_unet_segmentation",   
#         entity="advancedML_Project",            
#         config={
#             "epochs": 25,
#             "batch_size": train_loader.batch_size,
#             "lr": 1e-4,
#             "optimizer": "Adam",
#             "scheduler_step": 20,
#             "gamma": 0.1,
#         }
#     )

#     model = UNet(num_class).to(device)

#     optimizer_ft = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

#     exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=20, gamma=0.1)

#     model = train_model(model, train_loader, val_loader, optimizer_ft, exp_lr_scheduler, num_epochs=25)

#     wandb.finish()

#     # model.eval()  # Set model to the evaluation mode

#     # trans = transforms.Compose([
#     #     transforms.ToTensor(),
#     #     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # imagenet
#     # ])

#     # # # Create another simulation dataset for test
#     # test_dataset = SimDataset(3, transform = trans)
#     # test_loader = DataLoader(test_dataset, batch_size=3, shuffle=False, num_workers=0)

#     # # Get the first batch
#     # inputs, labels = next(iter(test_loader))
#     # inputs = inputs.to(device)
#     # labels = labels.to(device)

#     # # Predict
#     # pred = model(inputs)
#     # # The loss functions include the sigmoid function.
#     # pred = F.sigmoid(pred)
#     # pred = pred.data.cpu().numpy()
#     # print(pred.shape)

#     # # Change channel-order and make 3 channels for matplot
#     # input_images_rgb = [reverse_transform(x) for x in inputs.cpu()]

#     # # Map each channel (i.e. class) to each color
#     # target_masks_rgb = [masks_to_colorimg(x) for x in labels.cpu().numpy()]
#     # pred_rgb = [masks_to_colorimg(x) for x in pred]

#     # plot_side_by_side([input_images_rgb, target_masks_rgb, pred_rgb])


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

            # Save best model to W&B as artifact
            if phase == 'val' and avg_loss < best_loss:
                best_loss = avg_loss
                best_model_wts = copy.deepcopy(model.state_dict())

                with tempfile.NamedTemporaryFile(suffix=".pth") as tmp:
                    torch.save(best_model_wts, tmp.name)
                    artifact = wandb.Artifact('best_unet_model', type='model')
                    artifact.add_file(tmp.name, name='best_model.pth')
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