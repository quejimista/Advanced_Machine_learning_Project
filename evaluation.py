import torch
import torch.nn.functional as F
import torchvision.transforms as T
from dataloader import SegmentationDataset, UnlabeledImageDataset
from wann import UNetWithFeat, UNet
import os
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

def dice_score(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()   # threshold sigmoid output
    target = target.float()

    intersection = (pred * target).sum(dim=(2,3))
    union = pred.sum(dim=(2,3)) + target.sum(dim=(2,3))

    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.mean().item()

def evaluate(seg_model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_model = seg_model.to(device)
    seg_model.eval()

    total_dice = 0.0
    total_bce = 0.0
    total_pixels = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            # forward pass
            # logits, _ = seg_model(inputs, return_feat=True)
            logits, _ = seg_model(inputs)
            probs = torch.sigmoid(logits)

            # BCE loss
            bce = F.binary_cross_entropy(probs, labels, reduction="mean").item()
            total_bce += bce * inputs.size(0)

            # Dice score
            dsc = dice_score(probs, labels)
            total_dice += dsc * inputs.size(0)

            total_pixels += inputs.size(0)

    avg_dice = total_dice / total_pixels
    avg_bce = total_bce / total_pixels

    print("==== TEST RESULTS ====")
    print(f"Dice Score: {avg_dice:.4f}")
    print(f"BCE Loss:   {avg_bce:.4f}")

    return avg_dice, avg_bce




transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

test_dataset = SegmentationDataset(
    images_dir="cityscapes/images/val",
    masks_dir="cityscapes/segmentations_filtered/val",
    transform=transform
)

test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# Load segmenter model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_class = 1  # same as during training


# 1. Instantiate the model
seg_model = UNet(num_class, return_features=True)

# 2. Load the checkpoint
checkpoint_path = "checkpoints/best_wann_weightClamping.pth"
state_dict = torch.load(checkpoint_path, map_location=device)
seg_model.load_state_dict(state_dict)

# 3. Move to device
seg_model = seg_model.to(device)
seg_model.eval()


# Load test set
avg_dice, avg_bce = evaluate(seg_model, test_loader)


# Visualize
inputs, labels = next(iter(test_loader))
logits, _ = seg_model(inputs.to(device))
preds = torch.sigmoid(logits).cpu()

plt.subplot(1,3,1); plt.imshow(inputs[0].permute(1,2,0)); plt.title("Image")
plt.subplot(1,3,2); plt.imshow(labels[0,0]); plt.title("GT Mask")
plt.subplot(1,3,3); plt.imshow(preds[0,0]>0.1); plt.title("Pred Mask")
plt.savefig("example_prediction_wann_weightClamp.png")
print("Saved plot")