import torch
import torch.nn as nn
import torchvision.models as models
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config.settings import settings

class SeverityClassifier(nn.Module):
    def __init__(self, num_classes=3): # Low, Medium, High
        super(SeverityClassifier, self).__init__()
        # Use a lightweight efficient model
        self.backbone = models.resnet18(pretrained=True)
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_ftrs, num_classes)
        self.device = settings.DEVICE if torch.cuda.is_available() else "cpu"
        self.to(self.device)

    def forward(self, x):
        return self.backbone(x)

    def predict(self, image_tensor):
        """
        Predicts severity from a cropped image tensor.
        """
        self.eval()
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            if len(image_tensor.shape) == 3:
                image_tensor = image_tensor.unsqueeze(0)
            
            outputs = self(image_tensor)
            _, preds = torch.max(outputs, 1)
            
            severity_map = {0: "Low", 1: "Medium", 2: "High"}
            return severity_map[preds.item()]
