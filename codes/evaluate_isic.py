import pandas as pd
import numpy as np
import torch
import os

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.preprocessing import (
    label_binarize
)

from torchvision import transforms
from torch.utils.data import DataLoader

from hybrid_model import HybridModel
from isic_dataset import ISICDataset

import matplotlib.pyplot as plt

# -----------------------
# Load ISIC CSV
# -----------------------

df = pd.read_csv(
    "isic_processed.csv"
)

# -----------------------
# Build Image Paths
# -----------------------

df["image_path"] = df["image"].apply(
    lambda x:
    f"ISIC_2019_Training_Input/ISIC_2019_Training_Input/{x}.jpg"
)

# -----------------------
# Transform
# -----------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# -----------------------
# Dataset
# -----------------------

dataset = ISICDataset(
    df,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False
)

# -----------------------
# Device
# -----------------------

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)

# -----------------------
# Load HAM-trained Model
# -----------------------

model = HybridModel()

checkpoint = torch.load(
    "best_hybrid_convnext.pth",
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)

model.eval()

# -----------------------
# Inference
# -----------------------

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        outputs = model(images)

        probs = torch.softmax(
            outputs,
            dim=1
        )

        preds = probs.argmax(
            dim=1
        )

        all_preds.extend(
            preds.cpu().numpy()
        )

        all_probs.extend(
            probs.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

# -----------------------
# Metrics
# -----------------------

class_names = [
    "AKIEC",
    "BCC",
    "BKL",
    "DF",
    "MEL",
    "NV",
    "VASC"
]

print("\nClassification Report\n")

print(
    classification_report(
        all_labels,
        all_preds,
        target_names=class_names
    )
)

print("\nConfusion Matrix\n")

print(
    confusion_matrix(
        all_labels,
        all_preds
    )
)

# -----------------------
# ROC-AUC
# -----------------------

all_probs = np.array(
    all_probs
)

all_labels_bin = label_binarize(
    all_labels,
    classes=[0,1,2,3,4,5,6]
)

plt.figure(
    figsize=(10,8)
)

auc_scores = []

for i in range(7):

    fpr, tpr, _ = roc_curve(
        all_labels_bin[:,i],
        all_probs[:,i]
    )

    roc_auc = auc(
        fpr,
        tpr
    )

    auc_scores.append(
        roc_auc
    )

    print(
        f"{class_names[i]} AUC: "
        f"{roc_auc:.4f}"
    )

    plt.plot(
        fpr,
        tpr,
        label=
        f"{class_names[i]}"
        f" (AUC={roc_auc:.3f})"
    )

plt.plot(
    [0,1],
    [0,1],
    linestyle="--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ISIC 2019 External Validation ROC"
)

plt.legend()

plt.grid(True)

plt.savefig(
    "isic_roc_curve.png",
    dpi=300
)

plt.show()

macro_auc = np.mean(
    auc_scores
)

print(
    f"\nMacro AUC: "
    f"{macro_auc:.4f}"
)