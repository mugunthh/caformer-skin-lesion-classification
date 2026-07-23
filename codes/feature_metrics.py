import torch
import numpy as np

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

from torch.utils.data import DataLoader

from dataset import skindataset

from hybrid_model import HybridModel

import pandas as pd

import os

from sklearn.model_selection import train_test_split
from torchvision import transforms




df = pd.read_csv(
    "HAM10000_metadata.csv"
)


label_map = {
    "akiec" : 0,
    "bcc":1,
    "bkl":2,
    "df":3,
    "mel":4,
    "nv":5,
    "vasc":6
}

df["label"] = df["dx"].map(
    label_map
)

def get_image_path(image_id):

    path1 = (
        f"HAM10000_images_part_1/{image_id}.jpg"
    )

    path2 = (
        f"HAM10000_images_part_2/{image_id}.jpg"
    )

    if os.path.exists(path1):
        return path1

    return path2

df["image_path"] = df[
    "image_id"
].apply(get_image_path)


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

test_dataset = skindataset(
    test_df,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# -----------------------
# Model
# -----------------------

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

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
# Extract Features
# -----------------------

all_features = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        features = model.extract_features(
            images
        )

        all_features.append(
            features.cpu().numpy()
        )

        all_labels.append(
            labels.numpy()
        )

features = np.concatenate(
    all_features,
    axis=0
)

labels = np.concatenate(
    all_labels,
    axis=0
)

print(
    "Feature Shape:",
    features.shape
)

# -----------------------
# Metrics
# -----------------------

sil_score = silhouette_score(
    features,
    labels
)

db_score = davies_bouldin_score(
    features,
    labels
)

ch_score = calinski_harabasz_score(
    features,
    labels
)

print("\nFeature Separability Metrics\n")

print(
    f"Silhouette Score : "
    f"{sil_score:.4f}"
)

print(
    f"Davies-Bouldin  : "
    f"{db_score:.4f}"
)

print(
    f"Calinski-Harabasz : "
    f"{ch_score:.4f}"
)