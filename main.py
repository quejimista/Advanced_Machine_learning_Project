from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from dataloader import SegmentationDataset
from unet import run_unet

#add/modify later if needed
transform = T.Compose([
    T.Resize((256, 256)), #resize to 256x256
    T.ToTensor()
])

dataset = SegmentationDataset(
    images_dir='datasets/images',
    masks_dir='datasets/repro_10k_segmentations/VOC2012/SegmentationObject',
    transform=transform
)

loader = DataLoader(dataset, batch_size=8, shuffle=True)
print(f"Total images in dataset: {len(dataset)}")

for images, masks in loader:
    print(images.shape, masks.shape) #should be images:(batch_size, 3, 256, 256), mask:(batch_size, 1, 256, 256)
    break
         
# loader.visualize_samples(loader, num_samples=4)

# train/val split ratio
val_ratio = 0.2   # 20% validation
train_size = int(len(dataset) * (1 - val_ratio))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=8, shuffle=False)


run_unet(train_loader=train_loader, val_loader=val_loader, epochs=50)