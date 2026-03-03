# DeepPark — Smart Parking Lot Occupancy Detection 🅿️

**Deep learning-based parking lot occupancy detection system.** Classifies parking spaces as *Empty* or *Occupied* from surveillance camera images with near-perfect accuracy.

> 📚 **Istanbul Topkapi University** — Deep Learning Final Project  
> 👤 **Abdulkadir Gedik** — 23040301069

---

## Overview

This project performs **binary image classification** (Empty vs. Occupied) on parking lot surveillance camera images. Two pretrained CNN architectures — **MobileNetV3-Large** and **ResNet18** — are fine-tuned via transfer learning and compared in terms of accuracy, speed, and model size.

### Key Highlights
- **Transfer Learning** with pretrained ImageNet weights
- **Data Augmentation** (horizontal flip, rotation, color jitter) for better generalization
- **Stratified Split** (80% train / 20% test) preserving class distribution
- **Automatic GPU detection** (CUDA, Apple MPS, or CPU fallback)

---

## Dataset

[PKLot Dataset](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) — Parking lot surveillance camera images.

| Class | Images | Description |
|-------|-------:|-------------|
| **Empty** | 14,032 | Vacant parking space |
| **Occupied** | 18,295 | Occupied parking space |
| **Total** | **32,327** | — |

- **Image Size:** 224×224 px (resized)
- **Split:** 80% Train (25,861) / 20% Test (6,466)

---

## Model Architectures

### 1. MobileNetV3-Large (Speed-Oriented)
- Lightweight architecture suitable for mobile/edge deployment
- Classifier head replaced for 2-class output
- **Learning Rate:** 0.001 | **Optimizer:** Adam | **Batch Size:** 32

### 2. ResNet18 (Industry Standard)
- Deep residual learning for robust feature extraction
- Final fully-connected layer replaced for 2-class output
- **Learning Rate:** 0.0001 | **Optimizer:** Adam | **Batch Size:** 32

**Shared configuration:**
- **Loss Function:** CrossEntropyLoss
- **Epochs:** 3
- **Normalization:** ImageNet standard (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

---

## Results

| Metric | MobileNetV3 | ResNet18 |
|--------|:-----------:|:--------:|
| **Accuracy** | 99.92% | 99.80% |
| **F1 Score** | 0.9992 | 0.9980 |
| **ROC AUC** | ~1.0000 | ~1.0000 |
| **Training Speed** | Faster | Slower |
| **Model Size** | 16 MB | 43 MB |

### Confusion Matrices

**MobileNetV3** — only 5 misclassifications out of 6,466 test images:

|  | Pred: Empty | Pred: Occupied |
|--|:---:|:---:|
| **Actual: Empty** | 2,803 | 3 |
| **Actual: Occupied** | 2 | 3,658 |

**ResNet18** — 13 misclassifications out of 6,466 test images:

|  | Pred: Empty | Pred: Occupied |
|--|:---:|:---:|
| **Actual: Empty** | 2,800 | 6 |
| **Actual: Occupied** | 7 | 3,653 |

---

## Project Structure

```
DeepPark/
├── README.md
├── ABDULKADİR_GEDİK_..._FinalProjectReport.pdf  # Final report
├── ABDULKADİR_GEDİK_..._ProjeSunum.pdf           # Project presentation
├── 2012-09-12/                  # PKLot dataset
│   ├── Empty/                   # 14,032 vacant parking space images
│   └── Occupied/                # 18,295 occupied parking space images
├── MobileNet/
│   ├── ABDULKADİR_GEDİK_..._MobileNet.ipynb   # Training notebook
│   └── Abdulkadir_Gedik_MobileNet.pth          # Trained weights (16 MB)
└── ResNet18/
    ├── ABDULKADİR_GEDİK_..._ResNet18.ipynb     # Training notebook
    └── Abdulkadir_Gedik_ResNet18.pth            # Trained weights (43 MB)
```

---

## Getting Started

### Requirements

```bash
pip install torch torchvision scikit-learn matplotlib seaborn numpy
```

### Re-training from Scratch

1. Open the relevant notebook (inside `MobileNet/` or `ResNet18/`)
2. Update the `VERI_YOLU` variable to point to your local dataset path
3. Run all cells sequentially

### Loading Pretrained Weights (Inference)

```python
import torch
from torchvision import models
import torch.nn as nn

# MobileNetV3
model = models.mobilenet_v3_large()
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model.load_state_dict(torch.load("MobileNet/Abdulkadir_Gedik_MobileNet.pth", map_location="cpu"))
model.eval()

# or ResNet18
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("ResNet18/Abdulkadir_Gedik_ResNet18.pth", map_location="cpu"))
model.eval()
```

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python 3.x | Core language |
| PyTorch | Deep learning framework |
| torchvision | Pretrained models & data transforms |
| scikit-learn | Metrics & stratified splitting |
| matplotlib | Training loss plots & visualization |
| seaborn | Confusion matrix heatmaps |
| NumPy | Numerical operations |

---

## License

This project was developed for academic purposes at Istanbul Topkapi University.

---

<p align="center">
  <b>Istanbul Topkapi University — 2025</b>
</p>
