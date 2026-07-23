import pandas as pd

df = pd.read_csv(
    "ISIC_2019_Training_GroundTruth.csv\ISIC_2019_Training_GroundTruth.csv"
)

class_map = {
    "AK":0,
    "BCC":1,
    "BKL":2,
    "DF":3,
    "MEL":4,
    "NV":5,
    "VASC":6
}

keep_classes = list(class_map.keys())

df = df[
    df[keep_classes].sum(axis=1) == 1
].copy()

def get_label(row):

    for cls in keep_classes:

        if row[cls] == 1:
            return class_map[cls]

df["label"] = df.apply(
    get_label,
    axis=1
)

print(df["label"].value_counts())

df.to_csv(
    "isic_processed.csv",
    index=False
)

print("Saved isic_processed.csv")