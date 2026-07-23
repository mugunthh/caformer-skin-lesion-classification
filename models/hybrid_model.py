import torch
import torch.nn as nn
import timm



class HybridModel(nn.Module):
    def __init__(self, num_classes = 7):
        super().__init__()


        #conv next feature extractor
        self.convnext = timm.create_model(
            "convnext_tiny",
            pretrained=True,
            features_only=True
        )

        #transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=768,
            nhead=8,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4
        )


        #final classifer
        self.classifier = nn.Linear(
            768,
            num_classes
        )

        self.feature_maps = None
        self.gradients = None


    #to check class seperatability
    def extract_features(self,x):

        x = self.convnext(x)[-1]

        self.feature_maps = x


        if x.requires_grad:
            x.register_hook(
                self.save_gradient
            )

        x=x.flatten(2).transpose(1,2)

        x = self.transformer(x)

        x = x.mean(dim=1)

        return x

    def forward(self,x):

        x = self.extract_features(x)

        x = self.classifier(x)

        return x
    
    def save_gradient(self,grad):
        self.gradients = grad

    

