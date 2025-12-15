# Advanced_Machine_learning_Project
# Sim-to-Real Domain Adaptation for Car Segmentation

<img src="https://stickwithfinn.com/cdn/shop/files/ppp-OB-0254.webp?v=1707430766" width="10%"> **Group PI** | Advanced Machine Learning Project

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
* **Experimentation:** Tested Linear, Polynomial, Sigmoid and Gaussian kernels.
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
* Numpy, Matplotlib


### How To Use
To clone and run this project, you will need Git and Conda installed on your computer.
An alternative of conda is have installed the packages on the environment.yml file.

If you have Conda installed, from your command line write the following instructions to create an environment with all the dependencies and then activate it:

```bash
# Clone this repository
$ git clone https://github.com/quejimista/Advanced_Machine_learning_Project.git

# Go into the repository
$ cd Advanced_Machine_learning_Project

# Creating the environment with the provided environment.yml file
$ conda env create --file environment.yml

# Activating the environment
$ conda activate advanced_ml_project

# For running the model in training data
python main.py

# For running the baseline fine-tuning
python unet_finetuning.py

# For running the WANN technique
python wann.py

# For running the CORAL technique
python domain_adaptation.py

# For running the MMD technique
python mmd.py

# For running FDA technique 
python fda.py
```

If you have trouble activating the environment and the error that shows up says something like:

-  Your shell has not been properly configured to use 'conda activate'

Do this instructions in the terminal:
```bash
# To know which type of shell you have 
$ echo $SHELL

# IF the output of the command above is for example: /bin/bash  

# To initialize the shell 
$ conda init bash

# To activate the environment
$ conda activate projectDL
```

If you are in Visual Studio Code, you would have to select the interpreter manually. To select the interpreter of the environment, press 'Ctrl+Shift+P', search 'Python: Select interpreter' and click on the environment interpreter.
If you can't see the interpreter, in the terminal write
```
which python
```
Copy the path that output. Press again 'Ctrl+Shift+P', press in 'Enter interpreter path' and paste the path you have copied before.



In case that you can't see all the branches, run the command:
```bash
git fetch --all
```

## 👥 Authors

| Name | Role | GitHub |
| :--- | :--- | :--- |
| **Ivan Martin** | Team Member | [@quejimista](https://github.com/quejimista) |
| **Aina Navarro** | Team Member | [@Aiinins06](https://github.com/Aiinins06) |
| **Amelia Gómez** | Team Member | [@ameliagmz](https://github.com/ameliagmz) |

Advanced Machine Learning
Degree in Artificial Intelligence
UAB, 2025-26
