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
from caformer_model import CAFormer
from centre_loss import CentreLoss
import numpy as np
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy


#focal loss
'''class FocalLoss(nn.Module):

    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):

        ce_loss = F.cross_entropy(
            inputs,
            targets,
            reduction="none",
            label_smoothing=0.1
        )

        pt = torch.exp(-ce_loss)

        focal_loss = self.alpha * (
            (1 - pt) ** self.gamma
        ) * ce_loss

        return focal_loss.mean()'''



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
    transforms.RandomResizedCrop(
        224,
        scale=(0.8,1.0)
    ),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
        transforms.RandAugment(
        num_ops=2,
        magnitude=9
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    ),

    transforms.RandomErasing(
        p=0.25,
        scale=(0.02,0.2)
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


mixup_fn = Mixup(
    mixup_alpha=0.2,
    cutmix_alpha=1.0,
    cutmix_minmax=None,
    prob=1.0,
    switch_prob=0.5,
    mode='batch',
    label_smoothing=0.1,
    num_classes = 7
)


#checking batch processing

'''images, labels = next(iter(train_loader))'''

'''print(images.shape)
print(labels.shape)
print(images.dtype)'''


#using model - conv next tiny
model = CAFormer(num_classes = 7)


#to check the number of parameters
total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"Total Parameters: {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")


#giving GPU access
device = torch.device(
   "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)
print(next(model.parameters()).device)

#implementing the progressive fine tuning


for param in model.backbone.parameters():
    param.requires_grad = False

print("caformer is frozen")


total_params = sum(p.numel() for p in model.parameters())

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")


center_criterion = CentreLoss(
    num_classes=7,
    feat_dim=512
).to(device)



center_optimizer = torch.optim.SGD(
    center_criterion.parameters(),
    lr=0.5
)

'''images = images.to(device)
labels = labels.to(device)'''

#setting up loss function and optimizer
num_epoch  = 30
start_epoch = 0
best_acc = 0 

criterion = SoftTargetCrossEntropy()

val_criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=0.001,
    weight_decay=1e-4,
    momentum=0.9,
    nesterov=True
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

        if mixup_fn is not None:
            images, labels = mixup_fn(images, labels)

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

        hard_labels = labels.argmax(dim=1)

        center_loss = center_criterion(
            features,
            hard_labels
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





if os.path.exists("latest_caformer_checkpoint_vit.pth"):

    checkpoint = torch.load(
        "latest_caformer_checkpoint_vit.pth",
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

    #unfreeze at 5 epoch

    if epoch == 5:

        print("\nunfreezing the caformer\n")

        for param in model.parameters():
            param.requires_grad = True

        trainable_params = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        print(f"Trainable Parameters : {trainable_params:,}")


        optimizer = torch.optim.SGD(
            [
                {
                    "params": model.backbone.parameters(),
                    "lr": 1e-4
                },
                {
                    "params": model.classifier.parameters(),
                    "lr":1e-3
                }
            ],
            momentum=0.9,
            weight_decay=1e-4,
            nesterov=True
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epoch-epoch
        )
    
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
        val_criterion,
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
        }, "latest_caformer_checkpoint_vit.pth")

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
        }, "best_caformer_convnext_vit.pth")

        print("best model saved!!")

print("\nTraining Complete")
print(f"Best Validation Accuracy: {best_acc:.2f}%")
