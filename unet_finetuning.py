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

dataset = SegmentationDataset(
    images_dir='cityscapes/images/train',
    masks_dir='cityscapes/segmentations_filtered/train',
    transform=transform
)

# Use only 50% of the dataset
subset_fraction = 0.25
subset_size = int(len(dataset) * subset_fraction)
subset, _ = random_split(dataset, [subset_size, len(dataset) - subset_size])

# Now do 80/20 split on this subset
val_ratio = 0.2
train_size = int(subset_size * (1 - val_ratio))
val_size = subset_size - train_size

train_dataset, val_dataset = random_split(subset, [train_size, val_size])

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=8, shuffle=False)

# # train/val split ratio
# val_ratio = 0.2   # 20% validation
# train_size = int(len(dataset) * (1 - val_ratio))
# val_size = len(dataset) - train_size

# train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# # DataLoaders
# train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
# val_loader   = DataLoader(val_dataset, batch_size=8, shuffle=False)

# Val and test or only val??

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
num_classes = 1  # Adjust for target task if needed

# Initialize model
model = UNet(num_classes).to(device)

# Load pretrained weights
pretrained_path = "checkpoints/best_unet_pretrained.pth"
state_dict = torch.load(pretrained_path, map_location=device)
model.load_state_dict(state_dict)

for param in model.parameters():
    param.requires_grad = True

# Finetune the pretrained model
finetuned_model = run_unet(train_loader=train_loader,
                           val_loader=val_loader,
                           model=model,
                           epochs=15,
                           lr=1e-5)  # lower lr for finetuning wrt pretraining
