# Advanced_Machine_learning_Project
# Sim-to-Real Domain Adaptation for Car Segmentation

![Group PI Logo](path/to/logo.png) **Group PI** | Computer Vision Project

## 📋 Overview

This project addresses the challenge of **Sim-to-Real Domain Adaptation** for semantic segmentation of cars. The goal is to train a U-Net model on synthetic data (GTA V engine) and adapt it to perform effectively on real-world urban scenes, minimizing the domain shift without relying heavily on labeled target data.

We evaluated and implemented several statistical and adversarial adaptation techniques to bridge the gap between the synthetic and real domains.

## 📂 Datasets

| Role | Dataset | Description |
| :--- | :--- | :--- |
| **Source** | **Sim10k** | Large synthetic dataset generated from Grand Theft Auto V (GTAV). Contains annotations for car masks. |
| **Target** | **Cityscapes** | Real-world urban driving scenes. Used as the target domain (unlabeled for adaptation, labeled for validation/testing). |

## 🛠️ Methodology & Pipeline

Our experimental workflow followed a structured three-stage approach:

1.  **Pretraining:** Training the U-Net backbone on the Source Dataset (Sim10k) to learn geometric features and shapes.
2.  **Finetuning (Baseline):** Supervised finetuning on the Target Dataset to establish a performance upper bound.
3.  **Adaptation Techniques:** Applying specific Domain Adaptation methods to align source and target representations.

### Architectures & Techniques Implemented

#### 1. Baseline (U-Net)
Standard supervised learning. We observed that pretraining on synthetic data allows the network to learn robust geometric features that transfer reasonably well to real data.

#### 2. CORAL (Correlation Alignment)
Aligns the second-order statistics (covariance) of the source and target feature distributions.
* **Key Modification:** We shifted from post-activation to **pre-activation features** to avoid sparsity caused by ReLUs, and adjusted the loss formulation to prevent gradient vanishing.

#### 3. MMD (Maximum Mean Discrepancy)
Minimizes the distance between the source and target distributions in a reproducing kernel Hilbert space.
* **Experimentation:** Tested Linear, Polynomial, and Gaussian kernels.
* **Spatial Awareness:** Moved from Global Average Pooling (GAP) to **Adaptive Average Pooling (AAP)** (4x4 grids) to try to preserve spatial structure during alignment.

#### 4. FDA (Fourier Domain Adaptation)
A spectral transfer method that swaps the low-frequency amplitude spectrum of the source images with that of the target images to align "style" (illumination, contrast) while keeping semantic content.

#### 5. WANN (Weight-Averaged / Weighted Adversarial Neural Network)
An adversarial approach that uses a **WeightNet** to generate pixel-wise importance maps. Unlike global statistical alignment, WANN selectively up-weights specific synthetic pixels that are most transferable to the target domain, ignoring confusing or noisy regions.

## 📊 Key Findings & Conclusions

Our experiments yielded a clear distinction between global alignment methods and targeted weighting strategies:

* **Global Alignment Limitations:** Methods like **CORAL, MMD, and FDA** struggled in this complex Sim-to-Real task.
    * *Feature Space:* CORAL and MMD tended to collapse the spatial structure necessary for segmentation when forcing statistical alignment.
    * *Input Space:* FDA's spectral swapping handled illumination well but failed to address high-frequency discrepancies (sensor noise, textures), introducing artifacts.
* **The Winner:** **WANN** demonstrated the best performance among adaptation techniques. Its ability to dynamically identify and prioritize useful training samples proved more effective than forcing a rigid global distribution match.

## 💻 Installation & Usage

### Prerequisites
* Python 3.8+
* PyTorch
* Torchvision
* Numpy, Matplotlib, Scikit-learn

### Installation
```bash
git clone [[https://github.com/GroupPI/sim-to-real-segmentation.git](https://github.com/GroupPI/sim-to-real-segmentation.git](https://github.com/quejimista/Advanced_Machine_learning_Project.git))
cd sim-to-real-segmentation
pip install -r requirements.txt
