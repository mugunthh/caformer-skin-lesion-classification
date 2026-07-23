import torch
import torch.nn as nn

class CentreLoss(nn.Module):
    def __init__(self,num_classes,feat_dim):
        super().__init__()

        self.centers = nn.Parameter(
            torch.randn(
                num_classes,
                feat_dim
            )
        )


    def forward(
            self,
            features,
            labels
    ):
        
        centers_batch = self.centers[
            labels
        ]

        loss = (
            (features - centers_batch)
            .pow(2)
            .sum(dim=1)
            .mean()
        )

        return loss
    
    