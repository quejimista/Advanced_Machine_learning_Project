import os
import xml.etree.ElementTree as ET
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import matplotlib.pyplot as plt


#in case we need to read the xml file in the future, for object detection
def parse_voc_xml(xml_path):
    #takes a XML file path and returns the bounding boxes and labels.
    tree = ET.parse(xml_path)
    root = tree.getroot() #in the xml, the root is <annotation>
    boxes = []
    labels = []

    for obj in root.findall('object'): #in xml there can be many objects, with the tag <object>, one object for each car
        name = obj.find('name').text #<name>, car, person, etc
        bndbox = obj.find('bndbox') #<bndbox> tag, contains the coordinates

        #coords of the bounding box
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        boxes.append([xmin, ymin, xmax, ymax]) #append box (xmin, ymin, xmax, ymax)
        labels.append(name) #append label name ex: car, person, etc.
    return boxes, labels
#Ex output: boxes = [[xmin, ymin, xmax, ymax], [xmin, ymin, xmax, ymax]], labels = ['car', 'car']

class SegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir #path to images, ex: datasets/part1
        self.masks_dir = masks_dir #path to masks, ex: datasets/repro_10k_segmentations/VOC2012/SegmentationObject
        self.transform = transform #apply transforms, for imgs and also masks

        #get imgs
        self.images = []
        for root, _, files in os.walk(images_dir): #walk through all folders inside the image folder (so it gets part1 and part2 images)
            for f in files: #for each file
                if f.endswith(('.png', '.jpg', '.tiff')): #i believe all images are in jpg, but just in case
                    self.images.append(os.path.join(root, f)) #store the path to each img

    def __len__(self):
        return len(self.images) #size of the dataset

    def __getitem__(self, idx):
        img_path = self.images[idx] #get the path to the image in index idx
        
        #masks have the same name as the image file
        img_name = os.path.basename(img_path) #get the name of the image: ex: 3384639.jpg
        name_base = os.path.splitext(img_name)[0] #get the base name of the image: ex: 3384639
        mask_path = os.path.join(self.masks_dir, f"{name_base}.png") #"compute" the mask path, with the mask folder and the base name + png.

        image = Image.open(img_path).convert("RGB") #unet expects RGB
        mask = Image.open(mask_path).convert("L")  #grayscale

        if self.transform:
            image = self.transform(image) #apply transforms
            mask = self.transform(mask)

        return image, mask
    
    def visualize_samples(loader, num_samples=4):
        #shows images and mask from a dataloader
        for i, (images, masks) in enumerate(loader):
            for j in range(images.size(0)):  #iterate batch
                img_np = images[j].permute(1,2,0).numpy()  # CxHxW -> HxWxC [3, 256, 256] -> [256, 256, 3]
                mask_np = masks[j].squeeze().numpy()       # 1xHxW -> HxW [1, 256, 256] -> [256, 256]
                
                plt.figure(figsize=(8,4))
                plt.subplot(1,2,1)
                plt.imshow(img_np)
                plt.title("Image")
                plt.axis('off')
                
                plt.subplot(1,2,2)
                plt.imshow(mask_np, cmap='gray')
                plt.title("Mask")
                plt.axis('off')
                
                plt.show()
                
                if i*loader.batch_size + j + 1 >= num_samples:
                    return
    

class UnlabeledImageDataset(Dataset):
    """
    Loads only images (no masks).
    Suitable for the target domain in WANN.
    """
    def __init__(self, images_dir, transform=None):
        self.images_dir = images_dir
        self.transform = transform

        self.images = []
        for root, _, files in os.walk(images_dir):
            for f in files:
                if f.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
                    self.images.append(os.path.join(root, f))

        self.images.sort()  # optional

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image   # IMPORTANT: no mask!