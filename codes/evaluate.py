import pandas as pd
import os
import torch
import timm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import label_binarize

from sklearn.metrics import (
    roc_curve,
    auc
)


from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from torchvision import transforms
from torch.utils.data import DataLoader

from dataset import skindataset

from hybrid_model import HybridModel
import torch.nn.functional as F

# -----------------------
# DATASET
# -----------------------

df = pd.read_csv("HAM10000_metadata.csv")

label_map = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6
}

df["label"] = df["dx"].map(label_map)


def get_image_path(image_id):

    path1 = f"HAM10000_images_part_1/{image_id}.jpg"
    path2 = f"HAM10000_images_part_2/{image_id}.jpg"

    if os.path.exists(path1):
        return path1

    return path2


df["image_path"] = df["image_id"].apply(get_image_path)


train_df, temp_df = train_test_split(
    df,
    test_size=0.3,
    stratify=df["label"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    stratify=temp_df["label"],
    random_state=42
)

# -----------------------
# TRANSFORM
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
# VALIDATION DATASET
# -----------------------

test_dataset = skindataset(
    test_df,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)

# -----------------------
# MODEL
# -----------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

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
# PREDICTIONS
# -----------------------

all_preds = []
all_labels = []
all_probs=[]


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probs = torch.softmax(
            outputs,
            dim=1
        )

        preds = probs.argmax(dim=1)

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
# REPORT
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

print("\nTest set classification Report\n")

print(
    classification_report(
        all_labels,
        all_preds,
        target_names=class_names
    )
)

print("\nTest set confusion Matrix\n")

print(
    confusion_matrix(
        all_labels,
        all_preds
    )
)

all_probs = np.array(
    all_probs
)

all_labels_bin = label_binarize(
    all_labels,
    classes=[0,1,2,3,4,5,6]
)

plt.figure(figsize=(10,8))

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

    plt.plot(
        fpr,
        tpr,
        label = f"{class_names[i]}"
                f"(AUC={roc_auc:.3f})"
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
    "ROC Curve - HAM10000"
)

plt.legend()

plt.grid(True)

plt.savefig(
    "roc_curve.png",
    dpi=300
)

plt.show()

macro_auc = np.mean(
    auc_scores
)

print(
    f"\nMacro Average AUC: "
    f"{macro_auc:.4f}"
)