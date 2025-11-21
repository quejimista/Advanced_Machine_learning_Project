from torch.utils.data import DataLoader
import torchvision.transforms as T
from dataloader import SegmentationDataset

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
         
loader.visualize_samples(loader, num_samples=4)