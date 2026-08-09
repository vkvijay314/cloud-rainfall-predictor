"""
Predict Rainfall from a Cloud Image (PyTorch)
===============================================
Load a trained model and predict the rainfall category for a given image.

Usage:
    python predict.py --image path/to/cloud.jpg
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models

# ============================================================
# Configuration
# ============================================================
IMG_SIZE = 224
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class names (must match directory names alphabetically)
CLASS_NAMES = ["High_Rainfall", "Low_Rainfall", "Moderate_Rainfall", "No_Rain", "Not_A_Cloud"]

# Human-readable descriptions for each class
CLASS_DESCRIPTIONS = {
    "No_Rain": "☀️ Clear sky — No rainfall expected",
    "Low_Rainfall": "🌦️ Light clouds — Low rainfall (drizzle)",
    "Moderate_Rainfall": "🌧️ Overcast — Moderate rainfall expected",
    "High_Rainfall": "⛈️ Storm clouds — Heavy rainfall warning!",
    "Not_A_Cloud": "🚫 Not a Cloud — Image lacks sky/cloud features"
}

# Rainfall intensity estimates (mm/hr)
RAINFALL_ESTIMATES = {
    "No_Rain": "0 mm/hr",
    "Low_Rainfall": "0.1 - 2.5 mm/hr",
    "Moderate_Rainfall": "2.5 - 7.5 mm/hr",
    "High_Rainfall": "7.5+ mm/hr",
    "Not_A_Cloud": "N/A"
}


# Import the CNN model class
class CloudCNN(nn.Module):
    """Same architecture as in train_cnn.py"""
    def __init__(self, num_classes=5):
        super(CloudCNN, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2))
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2))
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2))
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.classifier(x)
        return x


def load_model():
    """Load the trained model."""
    model_path = os.path.join(MODEL_DIR, "cnn_model.pth")
    model = CloudCNN(num_classes=5)

    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("   Please train the model first:")
        print("   python train_cnn.py")
        sys.exit(1)

    print(f"📦 Loading model from: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    return model


def preprocess_image(image_path):
    """Load and preprocess an image for prediction."""
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                             [0.5, 0.5, 0.5])
    ])

    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)  # Add batch dimension
    return img_tensor


def predict(image_path):
    """
    Predict rainfall category from a cloud image.

    Returns:
        dict with predicted class, confidence, and all probabilities
    """
    model = load_model()
    img_tensor = preprocess_image(image_path).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()

    predicted_index = np.argmax(probabilities)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = probabilities[predicted_index] * 100

    result = {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "description": CLASS_DESCRIPTIONS[predicted_class],
        "rainfall_estimate": RAINFALL_ESTIMATES[predicted_class],
        "all_probabilities": {
            CLASS_NAMES[i]: float(probabilities[i] * 100)
            for i in range(len(CLASS_NAMES))
        }
    }

    return result


def display_result(result, image_path):
    """Display prediction result in a formatted way."""
    print("\n" + "=" * 55)
    print("  ☁️  RAINFALL PREDICTION RESULT")
    print("=" * 55)
    print(f"  Image: {os.path.basename(image_path)}")
    print(f"  Prediction: {result['predicted_class']}")
    print(f"  Confidence: {result['confidence']:.1f}%")
    print(f"  {result['description']}")
    print(f"  Estimated: {result['rainfall_estimate']}")
    print("-" * 55)
    print("  Class Probabilities:")
    for cls, prob in sorted(result['all_probabilities'].items(),
                             key=lambda x: x[1], reverse=True):
        bar_len = int(prob / 5)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"    {cls:22s} {bar} {prob:5.1f}%")
    print("=" * 55)


def main():
    parser = argparse.ArgumentParser(
        description="Predict rainfall from cloud image"
    )
    parser.add_argument("--image", "-i", type=str, required=True,
                        help="Path to the cloud image")
    args = parser.parse_args()

    result = predict(args.image)
    display_result(result, args.image)


if __name__ == "__main__":
    main()
