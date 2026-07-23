import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

from hybrid_model import HybridModel
from gradcam import generate_gradcam

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from torchvision import transforms
from dataset import skindataset

df = pd.read_csv(
    "HAM10000_metadata.csv"

)

label_map = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6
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
# Test Dataset
# -----------------------

test_dataset = skindataset(
    test_df,
    transform=transform
)

# -----------------------
# Load Model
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
# Class Names
# -----------------------

class_names = {
    0: "AKIEC",
    1: "BCC",
    2: "BKL",
    3: "DF",
    4: "MEL",
    5: "NV",
    6: "VASC"
}

# -----------------------
# Find One Correctly Predicted
# Sample Per Class
# -----------------------

selected_samples = {}

print("Searching samples...")

for idx in range(len(test_dataset)):

    image, label = test_dataset[idx]

    image_tensor = image.unsqueeze(0).to(device)

    with torch.no_grad():

        pred = model(
            image_tensor
        ).argmax(1).item()

    if pred == label:

        if label not in selected_samples:

            selected_samples[label] = image

            print(
                f"Found {class_names[label]}"
            )

    if len(selected_samples) == 7:
        break


# -----------------------
# Check if all classes found
# -----------------------

if len(selected_samples) != 7:

    print(
        "Could not find all classes."
    )

    print(
        f"Found only {len(selected_samples)} classes."
    )

    exit()


# -----------------------
# Create Figure
# -----------------------

fig, axes = plt.subplots(
    nrows=7,
    ncols=2,
    figsize=(10,28)
)

# -----------------------
# Generate GradCAM
# -----------------------

for class_id in range(7):

    image = selected_samples[
        class_id
    ]

    cam = generate_gradcam(
        model,
        image
    )

    cam = cv2.resize(
        cam,
        (224,224)
    )

    heatmap = cv2.applyColorMap(
        np.uint8(255 * cam),
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    # -----------------------
    # Recover Original Image
    # -----------------------

    img = image.permute(
        1,
        2,
        0
    ).numpy()

    mean = np.array([
        0.485,
        0.456,
        0.406
    ])

    std = np.array([
        0.229,
        0.224,
        0.225
    ])

    img = img * std + mean

    img = np.clip(
        img,
        0,
        1
    )

    overlay = (
        0.6 * img
        +
        0.4 * (heatmap / 255.0)
    )

    overlay = np.clip(
        overlay,
        0,
        1
    )

    # -----------------------
    # Original Image
    # -----------------------

    axes[class_id,0].imshow(
        img
    )

    axes[class_id,0].set_title(
        f"{class_names[class_id]} Original"
    )

    axes[class_id,0].axis(
        "off"
    )

    # -----------------------
    # GradCAM
    # -----------------------

    axes[class_id,1].imshow(
        overlay
    )

    axes[class_id,1].set_title(
        f"{class_names[class_id]} Grad-CAM"
    )

    axes[class_id,1].axis(
        "off"
    )


# -----------------------
# Save Figure
# -----------------------

plt.tight_layout()

plt.savefig(
    "GRADCAM ALL_CLASSES.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    "\nSaved: GRADCAM ALL_CLASSES.png"
)