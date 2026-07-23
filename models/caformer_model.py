import torch
import torch.nn as nn
import timm


class CAFormer(nn.Module):

    def __init__(self, num_classes = 7):
        super().__init__()

        self.backbone = timm.create_model(
            "caformer_s18",
            pretrained=True,
            num_classes=0
        )

        self.feature_dim = self.backbone.num_features

        self.classifier = nn.Linear(self.feature_dim,num_classes)

    def extract_features(self, x):

         return self.backbone(x)
        
    def forward(self, x):

        features = self.extract_features(x)

        outputs = self.classifier(features)

        return outputs