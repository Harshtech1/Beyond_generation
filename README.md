# Beyond Generation: Forensic Image Classification

An unofficial, production-grade PyTorch implementation of the CVPR methodology for detecting AI-generated images using low-level forensic feature extraction and multi-task learning.

## 🧠 Architecture Overview

This pipeline leverages a Vision Transformer (ViT) to extract microscopic noise artifacts from images. It bypasses high-level semantic meaning (like identifying a dog or a car) and focuses strictly on pixel-level mathematical distributions.

1. **Pretext Data Generator (`data/pretext_generator.py`)**: Uses a pre-trained Stable Diffusion VAE and U-Net (with a DDIM Scheduler) to inject and predict controlled Gaussian noise. 
2. **Multi-Task ViT Backbone (`models/feature_extractor.py`)**: A modified ViT-B/16 model. The standard ImageNet head is replaced with two parallel heads:
   - **Classification:** Predicts the discrete noise timestep category.
   - **Regression:** Predicts the L1 pixel gap between the clean and noisy images.
3. **Statistical Firewall (`models/gmm_firewall.py`)**: Uses a 6-Component Gaussian Mixture Model (GMM) from `scikit-learn` to cluster real-image features and establish a rigid anomaly detection threshold.

## 📂 Repository Structure

- `configs/config.yaml`: Centralized control for hyper-parameters, loss balancing ($\lambda$), and training limits.
- `data/`: Automated ingestion for the Imagenette dataset and the SD-based noise loop.
- `models/`: The PyTorch and Scikit-Learn neural network definitions.
- `utils/`: Visual rendering dashboards and metric tracking tools.

## 🚀 Execution Guide

Ensure you are running on an environment with at least 16GB of VRAM (e.g., NVIDIA L4, A10G, or A100).

1. Install dependencies:
   ```bash
   pip install -r requirements.txt