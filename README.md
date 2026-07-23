# 🩺 CAFormer for Skin Lesion Classification

A PyTorch implementation of **CAFormer (ConvNet + Attention Former)** for automated skin lesion classification on the **HAM10000** dataset using transfer learning, progressive fine-tuning, Mixup/CutMix augmentation, Center Loss, and extensive evaluation techniques.

---

## 📌 Overview

Skin cancer is one of the most common cancers worldwide, and early diagnosis plays a crucial role in improving patient outcomes. This project explores the effectiveness of the **CAFormer-S18** architecture for multiclass skin lesion classification.

The model leverages **ImageNet pretrained weights** and incorporates modern training strategies to improve generalization and classification performance.

---

## ✨ Features

- ✅ Pretrained **CAFormer-S18** backbone (ImageNet)
- ✅ Progressive Fine-Tuning
- ✅ Mixup & CutMix Augmentation
- ✅ Focal Loss
- ✅ Center Loss
- ✅ Cosine Annealing Learning Rate Scheduler
- ✅ Grad-CAM Visualization
- ✅ t-SNE Feature Visualization
- ✅ External Validation using ISIC 2019 Dataset
- ✅ ROC Curve & Confusion Matrix Evaluation

---

## 🏗️ Model Architecture

```
Input Image (224×224×3)
        │
        ▼
CAFormer-S18 Backbone
(ImageNet Pretrained)
        │
        ▼
512-D Feature Embedding
        │
        ├────────► Center Loss
        │
        ▼
Linear Classifier
(512 → 7)
        │
        ▼
Prediction
```

---

## 📂 Project Structure

```
caformer-skin-lesion-classification
│
├── assets/
│   ├── gradcam_examples
│   ├── roc_curve
│   └── tsne_visualization
│
├── codes/
│   ├── dataset.py
│   ├── centre_loss.py
│   ├── gradcam.py
│   ├── evaluate.py
│   ├── prediction.py
│   └── ...
│
├── models/
│   └── caformer_model.py
│
├── training/
│   ├── main_caformer.py
│   └── train.py
│
├── README.md
├── LICENSE
├── requirements.txt
└── .gitignore
```

---

## 📊 Dataset

### HAM10000

The model is trained on the **HAM10000 ("Human Against Machine with 10000 training images")** dataset.

**Classes**

| Class | Description |
|--------|-------------|
| akiec | Actinic Keratoses |
| bcc | Basal Cell Carcinoma |
| bkl | Benign Keratosis-like Lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic Nevi |
| vasc | Vascular Lesions |

Dataset:

https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

---

## 🔬 External Validation

The trained model is evaluated on the **ISIC 2019** dataset to assess its generalization capability.

Dataset:

https://challenge.isic-archive.com/data/

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/mugunthh/caformer-skin-lesion-classification.git
cd caformer-skin-lesion-classification
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Training

Run

```bash
python training/main_caformer.py
```

---

## 📈 Evaluation

Evaluate the trained model

```bash
python codes/evaluate.py
```

Generate Grad-CAM

```bash
python codes/gradcam.py
```

External Validation

```bash
python codes/evaluate_isic.py
```

---

## 📊 Results

Example visualizations are available in the **assets/** folder.

- ROC Curve
- Grad-CAM
- t-SNE Embedding
- Class Distribution

---

## 🛠️ Training Configuration

| Parameter | Value |
|-----------|------:|
| Backbone | CAFormer-S18 |
| Image Size | 224 × 224 |
| Optimizer | SGD |
| Scheduler | Cosine Annealing LR |
| Progressive Fine-Tuning | Yes |
| Mixup | Yes |
| CutMix | Yes |
| Center Loss | Yes |
| Focal Loss | Yes |

---

## 📚 Libraries

- PyTorch
- timm
- torchvision
- NumPy
- Pandas
- Scikit-Learn
- OpenCV
- Matplotlib

---

## 📜 Citation

If you use this repository in your work, please cite:

```
@misc{caformer_skin_lesion,
  author = {Mugunth Sanjay P},
  title = {CAFormer for Skin Lesion Classification},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/mugunthh/caformer-skin-lesion-classification}
}
```

---

## 📄 License

This project is licensed under the MIT License.

---

## ⭐ Acknowledgements

- MetaFormer
- CAFormer
- timm
- HAM10000 Dataset
- ISIC Challenge
