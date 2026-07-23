import pandas as pd 
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
 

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
print(df[["dx","label"]].head())

#building image path
def get_image_path(image_id):
    path1 = f"HAM10000_images_part_1/{image_id}.jpg"
    path2 = f"HAM10000_images_part_2/{image_id}.jpg"

    if os.path.exists(path1):
        return path1
    return path2

df["image_path"] = df["image_id"].apply(get_image_path)

print(df[["image_id","image_path"]].head())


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


print(train_df["dx"].value_counts(normalize=True))
print(val_df["dx"].value_counts(normalize=True))
print(test_df["dx"].value_counts(normalize=True))




print("\nTrain Shape :", train_df.shape)
print("Validation Shape :", val_df.shape)
print("Test Shape :", test_df.shape)

print("\nColumns:")
print(train_df.columns)