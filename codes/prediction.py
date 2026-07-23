import pandas as pd
import os
from collections import Counter

import torch
import timm
from torchvision import transforms
from torch.utils.data import DataLoader

from dataset import skindataset


# -------------------------------
# Load Metadata
# -------------------------------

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


# -------------------------------
# Image Paths
# -------------------------------

def get_image_path(image_id):

    path1 = f"HAM10000_images_part_1/{image_id}.jpg"
    path2 = f"HAM10000_images_part_2/{image_id}.jpg"

    if os.path.exists(path1):
        return path1

    return path2


df["image_path"] = df["image_id"].apply(get_image_path)


# -------------------------------
# Recreate Validation Split
# -------------------------------

from sklearn.model_selection import train_test_split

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


# -------------------------------
# Transform
# -------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------------------
# Validation Dataset
# -------------------------------

val_dataset = skindataset(
    val_df,
    transform=transform
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)


# -------------------------------
# Device
# -------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# -------------------------------
# Load Model
# -------------------------------

model = timm.create_model(
    "convnext_tiny",
    pretrained=False,
    num_classes=7
)

checkpoint = torch.load(
    "best_convnext.pth",
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()


# -------------------------------
# Prediction Distribution
# -------------------------------

all_preds = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        preds = outputs.argmax(dim=1)

        all_preds.extend(
            preds.cpu().numpy()
        )


print("\nPredicted Distribution")
print(Counter(all_preds))

print("\nTrue Validation Distribution")
print(
    val_df["label"]
    .value_counts()
    .sort_index()
)