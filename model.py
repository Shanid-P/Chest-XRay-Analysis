import torch
import torch.nn as nn
from torchvision import models


class ChestXrayDenseNet(nn.Module):
    """
    DenseNet-121 (Huang et al., 2017), pretrained on ImageNet and fine-tuned
    for 3-class chest X-ray classification (covid / normal / pneumonia).

    - Accepts the 1-channel [0,1] images from the dataset loader: the channel is
      repeated to 3 and normalised with ImageNet mean/std, as the pretrained
      weights expect.
    - The original 1000-class classifier is replaced by a 3-class linear layer.
    """

    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        self.backbone.classifier = nn.Linear(self.backbone.classifier.in_features, num_classes)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return self.backbone(x)
