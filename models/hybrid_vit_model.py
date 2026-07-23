import torch
import torch.nn as nn
import timm

class HybridViTModel(nn.Module):

    def __init__(self, num_classes=7):
        super().__init__()

        #convnext
        self.convnext = timm.create_model(
            "convnext_tiny",
            pretrained=True,
            num_classes=0,
            drop_path_rate = 0.2
        )

        #Vit 
        self.vit = timm.create_model(
            "vit_base_patch16_224.augreg_in21k_ft_in1k",
            pretrained=True,
            num_classes=0,
            drop_path_rate = 0.2
        )


        #fusion

        self.fusion = nn.Sequential(
            nn.Linear(1536,768),
            nn.ReLU(),
            nn.Dropout(0.3)
        )


        #classifier

        self.classifier = nn.Linear(
            768,
            num_classes
        )


    #feature extraction

    def extract_features(self,x):

        conv_feat = self.convnext(x)

        vit_feat = self.vit(x)

        fused = torch.cat(
            [conv_feat,vit_feat],
            dim=1
        )

        fused = self.fusion(fused)

        return fused
    

    def forward(self,x):

        features = self.extract_features(x)

        output = self.classifier(features)

        return output