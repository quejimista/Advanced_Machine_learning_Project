import torch
import torch.nn.functional as F
import torchvision.transforms as T
from dataloader import SegmentationDataset, UnlabeledImageDataset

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
            logits, _ = seg_model(inputs, return_feat=True)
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
    images_dir="path/to/test/images",
    masks_dir="path/to/test/masks",
    transform=transform
)

test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# Load segmenter model


# Load test set
avg_dice, avg_bce = evaluate(seg_model, test_loader)