import torch
import torch.nn as nn
import torch.nn.functional as F


class Arcface(nn.Module):

    def __init__(
            self,
            in_features,
            out_features,
            s=30.0,
            m=0.30
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.s = s
        self.m = m

        self.weight = nn.Parameter(
            torch.FloatTensor(
                out_features,
                in_features
            )
        )

        nn.init.xavier_uniform_(
            self.weight
        )

    def forward(
            self,
            features,
            labels
    ):
        
        features = F.normalize(
            features
        )

        weights = F.normalize(
            self.weight
        )

        cosine = F.linear(
            features,
            weights
        )

        theta = torch.acos(
            torch.clamp(
                cosine,
                -1+1e-7,
                1-1e-7
            )
        )


        target_logits = torch.cos(
            theta + self.m
        )

        one_hot = torch.zeros_like(
            cosine
        )

        one_hot.scatter_(
            1,
            labels.view(-1,1),
            1
        )

        output = (
            one_hot * target_logits
            + 
            (1-one_hot) * cosine
        )

        output *= self.s

        return output