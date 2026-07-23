import pandas as pd 
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from torchvision import transforms
from dataset import skindataset
from torch.utils.data import (DataLoader, WeightedRandomSampler)
import timm
import torch
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
from hybrid_model import HybridModel
from centre_loss import CentreLoss


#focal loss
class FocalLoss(nn.Module):

    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):

        ce_loss = F.cross_entropy(
            inputs,
            targets,
            reduction="none"
        )

        pt = torch.exp(-ce_loss)

        focal_loss = self.alpha * (
            (1 - pt) ** self.gamma
        ) * ce_loss

        return focal_loss.mean()


df = pd.read_csv("HAM10000_metadata.csv")

#labelling 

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
'''print(df[["dx","label"]].head())'''

#building image path
def get_image_path(image_id):
    path1 = f"HAM10000_images_part_1/{image_id}.jpg"
    path2 = f"HAM10000_images_part_2/{image_id}.jpg"

    if os.path.exists(path1):
        return path1
    return path2

df["image_path"] = df["image_id"].apply(get_image_path)

'''print(df[["image_id","image_path"]].head())'''


train_df, temp_df = train_test_split(
    df,
    test_size=0.3,
    stratify=df["label"],
    random_state=42
)

val_df,test_df = train_test_split(
    temp_df,
    test_size = 0.5,
    stratify=temp_df["label"],
    random_state=42
)

print("train : ", len(train_df))
print("Validation : ", len(val_df))
print("Test : ", len(test_df))

'''
print(train_df["dx"].value_counts(normalize=True))
print(val_df["dx"].value_counts(normalize=True))
print(test_df["dx"].value_counts(normalize=True))'''



'''
print("\nTrain Shape :", train_df.shape)
print("Validation Shape :", val_df.shape)
print("Test Shape :", test_df.shape)

print("\nColumns:")
print(train_df.columns)'''



#transform

aug_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )

])


transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

#dataset object

train_dataset = skindataset(
    train_df,
    transform = aug_transform
)


class_counts = train_df["label"].value_counts().sort_index()

class_weights = 1.0 / class_counts

sample_weights = train_df["label"].map(
    class_weights
)

sample_weights = torch.tensor(
    sample_weights.values,
    dtype=torch.float32
)

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

val_dataset = skindataset(
    val_df,
    transform=transform
)

test_dataset = skindataset(
    test_df,
    transform=transform

)

#creating dataloader batches

train_loader = DataLoader(
    train_dataset,
    batch_size = 16,
    sampler=sampler
)


val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)

#checking batch processing

'''images, labels = next(iter(train_loader))'''

'''print(images.shape)
print(labels.shape)
print(images.dtype)'''


#using model - conv next tiny
model = HybridModel()


#giving GPU access
device = torch.device(
   "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)
print(next(model.parameters()).device)


center_criterion = CentreLoss(
    num_classes=7,
    feat_dim=768
).to(device)



center_optimizer = torch.optim.SGD(
    center_criterion.parameters(),
    lr=0.5
)

'''images = images.to(device)
labels = labels.to(device)'''

#setting up loss function and optimizer
num_epoch  = 25
start_epoch = 0
best_acc = 0 

criterion = FocalLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_epoch

)


'''outputs = model(images)

loss = criterion(outputs, labels)

print("Loss : ", loss.item())


optimizer.zero_grad()

loss.backward()

optimizer.step()

print("One optimization step completed")'''


#one epoch training function
def train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        center_optimizer,
        device,
        epoch
):
    model.train()

    running_loss = 0

    progress_bar = tqdm(
        train_loader,
        desc="Training",
        leave=False
    )

    

    for batch_idx, (images, labels) in enumerate(progress_bar):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        center_optimizer.zero_grad()

        features = model.extract_features(
            images
        )

        outputs = model.classifier(
            features
        )

        focal_loss = criterion(
            outputs,
            labels
        )

        center_loss = center_criterion(
            features,
            labels
        )
        if epoch == 0 and batch_idx == 0:
            print(
                f"Focal:{focal_loss.item():.4f} "
                f"Center:{center_loss.item():.4f}"
            )

        loss = (
            focal_loss
            +
            0.0005 * center_loss
        )

        loss.backward()

        optimizer.step()
        center_optimizer.step()

        running_loss += loss.item()

        progress_bar.set_postfix(
            loss=loss.item()
        )
    
    return running_loss / len(train_loader)

#one epoch validation function

def validate(model, val_loader, criterion, device):

    model.eval()

    running_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            preds = outputs.argmax(dim = 1)

            correct += (preds == labels).sum().item()

            total += labels.size(0)

    val_loss = running_loss / len(val_loader)

    accuracy = 100 * correct / total

    return val_loss, accuracy





if os.path.exists("latest_hybrid_checkpoint.pth"):

    checkpoint = torch.load(
        "latest_hybrid_checkpoint.pth",
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )


    center_criterion.load_state_dict(
        checkpoint["center_state_dict"]
    )

    center_optimizer.load_state_dict(
        checkpoint["center_optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1

    best_acc = checkpoint["best_acc"]

    print(
        f"Resuming from Epoch {start_epoch}"
    )



for epoch in range(start_epoch, num_epoch):


    
    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        center_optimizer,
        device,
        epoch
    )

    val_loss, val_acc = validate(
        model,
        val_loader,
        criterion,
        device
    )

    scheduler.step()
    current_lr = optimizer.param_groups[0]["lr"]
    print(
        
        f"Epoch {epoch+1}/{num_epoch} | "
        f"LR: {current_lr:.8f} | "
        f"Train Loss: {train_loss:.4f} |"
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.2f}%"
    )

    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "center_state_dict":center_criterion.state_dict(),
        "center_optimizer_state_dict":center_optimizer.state_dict(),
        "best_acc": best_acc,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_acc": val_acc
        }, "latest_hybrid_checkpoint.pth")

    if val_acc > best_acc:

        best_acc = val_acc

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "center_state_dict":center_criterion.state_dict(),
            "center_optimizer_state_dict":center_optimizer.state_dict(),
            "best_acc": best_acc,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc
        }, "best_hybrid_convnext.pth")

        print("best model saved!!")

print("\nTraining Complete")
print(f"Best Validation Accuracy: {best_acc:.2f}%")
