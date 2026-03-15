# Medical Image Segmentation for Brain Tumor Detection — MTI865 Project

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red?logo=pytorch)
![Domain](https://img.shields.io/badge/Domain-Medical%20Imaging%20%7C%20Deep%20Learning-blueviolet)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

> Deep Learning-based pipeline for **automatic brain tumor segmentation** from MRI scans, built on a U-Net architecture with Dice loss optimization — designed to assist clinicians in diagnosis and treatment planning.

---

## Table of Contents

- [Overview](#overview)
- [Methodology](#methodology)
- [Model Architecture](#model-architecture)
- [Loss Functions & Evaluation](#loss-functions--evaluation)
- [Tech Stack](#tech-stack)
- [Results](#results)
- [Project Structure](#project-structure)
- [Author](#author)

---

## Overview

Brain tumor segmentation from MRI scans is a critical step in quantifying tumor volume and planning targeted treatment. Manual segmentation by radiologists is time-consuming and subject to inter-observer variability. This project, developed as part of the **MTI865** course at **UTC**, addresses this challenge by training **Convolutional Neural Networks (CNNs)** to automatically delineate tumor regions from healthy brain tissue.

The system targets three distinct tumor sub-regions:
- **Edema** — peritumoral swelling
- **Necrotic core** — non-enhancing, necrotic tumor tissue
- **Active tumor** — contrast-enhancing tumor region

---

## Methodology

The pipeline follows four main stages:

1. **Preprocessing**  
   MRI volume preprocessing including intensity normalization, bias field correction, and slice-level resizing to standardize inputs across patients and acquisition protocols.

2. **Architecture Design**  
   Implementation of a **U-Net**-based architecture, specifically adapted for 2D medical image segmentation. The encoder-decoder structure with skip connections preserves spatial detail critical for precise boundary delineation.

3. **Class Imbalance Handling**  
   Tumor regions represent a small fraction of the total image volume. Combined **Dice loss** and **weighted cross-entropy** are used to counteract the strong foreground/background imbalance.

4. **Evaluation & Validation**  
   Predicted segmentation masks are compared against manual expert annotations (ground truth) using standard medical segmentation metrics.

---

## Model Architecture

The model is based on the **U-Net** architecture, a proven encoder-decoder CNN widely used in biomedical image segmentation:
```
Input (MRI slice)
       │
  [Encoder] — Downsampling path with convolutional blocks
       │
  [Bottleneck] — Highest-level feature representation
       │
  [Decoder] — Upsampling path with skip connections from encoder
       │
Output (Segmentation mask)
```

Skip connections between encoder and decoder layers allow the model to combine low-level spatial features with high-level semantic context, which is essential for accurate tumor boundary detection.

---

## Loss Functions & Evaluation

| Component | Details |
|---|---|
| **Dice Loss** | Directly optimizes the overlap between predicted and ground truth masks |
| **Weighted Cross-Entropy** | Penalizes misclassification of underrepresented tumor pixels |
| **Combined Loss** | Dice + Weighted CE for robust training under class imbalance |

**Evaluation Metrics:**

| Metric | Description |
|---|---|
| Dice Score | Measures overlap between prediction and ground truth (primary metric) |
| Precision | Proportion of predicted tumor pixels that are truly tumor |
| Recall (Sensitivity) | Proportion of actual tumor pixels correctly detected |

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Deep Learning | PyTorch |
| Image Processing | OpenCV, SimpleITK, Scikit-Image |
| Data & Visualization | NumPy, Matplotlib |

---

## Results

The trained model produces accurate segmentation masks that clearly distinguish between the three tumor sub-regions. Performance is validated through comparison with expert manual segmentations (ground truth), demonstrating clinically relevant accuracy on held-out MRI volumes.

Key outcomes:
- Precise delineation of edema, necrotic core, and active tumor regions
- Robust performance under severe class imbalance through combined loss strategy
- Masks validated against radiologist-annotated ground truth

---

## Project Structure
```
MTI865---Segmentation-d-imagerie-medicale-pour-detecter-les-tumeurs/
│
├── notebooks/                  # Training & evaluation Jupyter notebooks
├── models/                     # U-Net architecture definition
├── preprocessing/              # MRI preprocessing scripts
├── utils/                      # Visualization & metric utilities
└── README.md
```

> *Note: Dataset not included in this repository due to size and privacy constraints. The project is compatible with the [BraTS (Brain Tumor Segmentation)](https://www.med.upenn.edu/cbica/brats/) benchmark dataset.*

---

## Author

| Name | Institution |
|---|---|
| Tareq Derdaki | UTC — Université de Technologie de Compiègne |

**Course:** MTI865 — Medical Imaging  
**Domain:** Medical Imaging / Deep Learning  
**Institution:** [Université de Technologie de Compiègne (UTC)](https://www.utc.fr)
