"""Model definitions for image, tabular, and fusion models."""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from config import FEATURE_DIM


class ImageModel(nn.Module):
    """Image encoder using MobileNetV2 producing a 128-dim embedding."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = mobilenet_v2(weights=weights)

        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classifier with a 128-dim projection
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, FEATURE_DIM),
        )
        self.model = model

    def forward(self, x):
        return self.model(x)


class TabularModel(nn.Module):
    """Simple MLP for tabular features returning 128-dim embedding."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class FusionModel(nn.Module):
    """Fusion model that concatenates image + tabular embeddings and classifies."""

    def __init__(self, num_tabular_features: int, num_classes: int):
        super().__init__()
        self.image_model = ImageModel()
        self.tabular_model = TabularModel(num_tabular_features)
        self.classifier = nn.Sequential(
            nn.Linear(FEATURE_DIM * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, image, tabular):
        img_feat = self.image_model(image)
        tab_feat = self.tabular_model(tabular)
        fused = torch.cat([img_feat, tab_feat], dim=1)
        return self.classifier(fused)

