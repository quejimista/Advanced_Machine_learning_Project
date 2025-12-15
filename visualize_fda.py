import torch
import matplotlib.pyplot as plt
import numpy as np
import torchvision.transforms as T
from torch.utils.data import DataLoader
import random
from fda import FDA_source_to_target, low_freq_mutate
from dataloader import SegmentationDataset  # Ensure this matches your project structure

# ==========================================
# 1. FDA Core Functions
# ==========================================

def low_freq_mutate(amp_src, amp_trg, L=0.1):
    """
    Exchanges the low-frequency amplitude (style) from the target image
    to the source image.
    
    Args:
        amp_src: Amplitude of the source image (Sim10k).
        amp_trg: Amplitude of the target image (Cityscapes).
        L: (Beta) Ratio of the central window to swap (0.0 to 1.0).
    """
    _, h, w = amp_src.size()
    
    # Calculate the size of the central window based on beta (L)
    b = (np.floor(np.amin((h, w)) * L)).astype(int)
    
    # Create a mask for the center (low frequencies)
    mask = torch.zeros((h, w), dtype=torch.float32, device=amp_src.device)
    c_h, c_w = int(h / 2), int(w / 2) # Image center
    
    # Define the coordinates of the central box
    h1, h2 = max(0, c_h - b), min(c_h + b, h)
    w1, w2 = max(0, c_w - b), min(c_w + b, w)
    mask[h1:h2, w1:w2] = 1

    # Apply the swap: 
    # The new amplitude is the Source amplitude everywhere, 
    # EXCEPT in the center, where we use the Target amplitude.
    amp_src = amp_src * (1 - mask) + amp_trg * mask
    return amp_src

def FDA_source_to_target(src_img, trg_img, beta=0.01):
    """
    Applies Fourier Domain Adaptation to a source image using the style of a target image.
    
    Args:
        src_img: Source tensor (C, H, W), normalized [0, 1].
        trg_img: Target tensor (C, H, W), normalized [0, 1].
        beta: Hyperparameter controlling the strength of the adaptation.
              Typical values: 0.01 (subtle) to 0.1 (strong).
    """
    # 1. Compute Fast Fourier Transform (FFT)
    fft_src = torch.fft.fft2(src_img.clone())
    fft_trg = torch.fft.fft2(trg_img.clone())

    # 2. Extract Amplitude and Phase
    # Phase contains semantic information (edges, objects).
    # Amplitude contains style information (illumination, texture).
    amp_src, pha_src = torch.abs(fft_src), torch.angle(fft_src)
    amp_trg, _ = torch.abs(fft_trg), torch.angle(fft_trg) # We ignore target phase

    # 3. Shift zero-frequency component to the center for easier filtering
    amp_src_shift = torch.fft.fftshift(amp_src)
    amp_trg_shift = torch.fft.fftshift(amp_trg)

    # 4. Mutate the amplitude (The core FDA operation)
    amp_src_shift = low_freq_mutate(amp_src_shift, amp_trg_shift, L=beta)

    # 5. Inverse shift to move zero-frequency back to corners
    amp_src_new = torch.fft.ifftshift(amp_src_shift)

    # 6. Reconstruct the image using Inverse FFT
    # We combine the NEW amplitude (Target style) with the ORIGINAL Phase (Source content)
    fft_src_new = amp_src_new * torch.exp(1j * pha_src)
    src_in_trg = torch.fft.ifft2(fft_src_new)

    # 7. Take the real part and clamp values to valid range [0, 1]
    src_in_trg = torch.real(src_in_trg)
    src_in_trg = torch.clamp(src_in_trg, 0, 1)

    return src_in_trg

# ==========================================
# 2. Visualization Logic
# ==========================================

def visualize_fda_effect(src_dataset, tgt_dataset, beta=0.01, num_samples=3):
    """
    Plots a grid comparing Source, Target, and Adapted images.
    """
    #create subplots: Rows = samples, Cols = [Source, Target, FDA Result]
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
    plt.subplots_adjust(wspace=0.1, hspace=0.2)
    
    #handle single sample case (ensure axes is iterable)
    if num_samples == 1: axes = [axes]

    print(f"Generating {num_samples} FDA samples with beta={beta}...")

    for i in range(num_samples):
        # --- 1. Load random Source Image (Sim10k) ---
        idx_src = random.randint(0, len(src_dataset) - 1)
        img_src, _ = src_dataset[idx_src] # Shape: (C, H, W)

        # --- 2. Load random Target Image (Cityscapes) ---
        idx_tgt = random.randint(0, len(tgt_dataset) - 1)
        img_trg, _ = tgt_dataset[idx_tgt] # Shape: (C, H, W)

        # --- 3. Apply FDA ---
        # Ensure dimensions match (resize target to match source if needed)
        if img_src.shape != img_trg.shape:
            resize = T.Resize((img_src.shape[1], img_src.shape[2]))
            img_trg = resize(img_trg)
            
        img_fda = FDA_source_to_target(img_src, img_trg, beta=beta)

        # --- 4. helper to prepare tensor for Matplotlib ---
        # Converts (C, H, W) -> (H, W, C) for plotting
        def to_plot(tensor):
            return tensor.permute(1, 2, 0).cpu().numpy()

        # --- plotting ---
        
        #column 1: Source
        ax = axes[i][0] if num_samples > 1 else axes[0]
        ax.imshow(to_plot(img_src))
        ax.set_title("Source (Sim10k)\n(Content Provider)", fontsize=10)
        ax.axis('off')

        #column 2: Target
        ax = axes[i][1] if num_samples > 1 else axes[1]
        ax.imshow(to_plot(img_trg))
        ax.set_title("Target (Cityscapes)\n(Style Provider)", fontsize=10)
        ax.axis('off')

        #column 3: Result
        ax = axes[i][2] if num_samples > 1 else axes[2]
        ax.imshow(to_plot(img_fda))
        ax.set_title(f"FDA Result (Beta={beta})\n(Sim10k Content + Cityscapes Style)", fontsize=10, fontweight='bold')
        ax.axis('off')

    plt.show()
    # plt.savefig('fda_visualization.png') #uncomment to save file


#main
if __name__ == "__main__":
    
    #define transforms for visualization
    #we are using Resize to have a decent viewing size, but NO normalization (mean/std)
    #matplotlib expects values in [0, 1] for RGB.
    viz_transform = T.Compose([
        T.Resize((256, 512)), 
        T.ToTensor()
    ])

    #initialize Datasets
    #update paths if necessary
    src_data = SegmentationDataset(
        images_dir='datasets/images', 
        masks_dir='datasets/repro_10k_segmentations/VOC2012/SegmentationObject', 
        transform=viz_transform
    )
    
    tgt_data = SegmentationDataset(
        images_dir='datasets/CITYSCAPES/images/train',
        masks_dir='datasets/CITYSCAPES/segmentations_filtered/train',
        transform=viz_transform
    )

    #run Visualization
    #play with beta to 0.05 or 0.09 to see stronger effects
    visualize_fda_effect(src_data, tgt_data, beta=0.01, num_samples=3)