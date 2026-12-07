import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ImageNetResNet18(nn.Module):
    def __init__(self, num_classes=234, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = resnet18(weights=weights)
        self.encoder.fc = nn.Identity()
        self.classifier = nn.Linear(512, num_classes)
        self.register_buffer('image_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def prepare_input(self, features):
        pixels = ((features * 30 + 50) / 100).clamp(0, 1)
        pixels = F.interpolate(pixels, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        pixels = pixels.repeat(1, 3, 1, 1)
        return (pixels - self.image_mean) / self.image_std

    def forward(self, features):
        encoded = self.encoder(self.prepare_input(features))
        return self.classifier(encoded)
