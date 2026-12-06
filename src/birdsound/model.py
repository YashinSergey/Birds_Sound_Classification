from torch import nn


class BirdCNN(nn.Module):
    def __init__(self, num_classes=234):
        super().__init__()
        layers = []
        channels = [1, 16, 32, 64, 128]
        for incoming, outgoing in zip(channels[:-1], channels[1:]):
            layers.extend([
                nn.Conv2d(incoming, outgoing, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(outgoing),
                nn.ReLU(),
            ])
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((4, 1))
        self.classifier = nn.Linear(128 * 4, num_classes)

    def forward(self, inputs):
        features = self.pool(self.features(inputs)).flatten(1)
        return self.classifier(features)
