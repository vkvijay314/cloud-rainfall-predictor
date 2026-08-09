"""
Evaluate Model Performance (PyTorch)
=====================================
Generates confusion matrix, classification report, and per-class metrics.

Usage:
    python evaluate.py
    python evaluate.py --model mobilenet
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ============================================================
# Configuration
# ============================================================
IMG_SIZE = 224
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VAL_DIR = os.path.join(BASE_DIR, "dataset", "val")
MODEL_DIR = os.path.join(BASE_DIR, "models")

CLASS_NAMES = ["High_Rainfall", "Low_Rainfall", "Moderate_Rainfall", "No_Rain", "Not_A_Cloud"]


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


def evaluate_model(model_type="cnn"):
    """Evaluate the model on validation data."""
    # Load model
    if model_type == "mobilenet":
        model_path = os.path.join(MODEL_DIR, "mobilenet_model.pth")
        model = models.mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(1280, 256),
            nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 5))
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
    else:
        model_path = os.path.join(MODEL_DIR, "cnn_model.pth")
        model = CloudCNN(num_classes=5)
        norm_mean = [0.5, 0.5, 0.5]
        norm_std = [0.5, 0.5, 0.5]

    print(f"📦 Loading model: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()

    # Load validation data
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])

    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=0)

    # Get predictions
    print("\n🔍 Evaluating on validation set...")
    all_preds = []
    all_labels = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    # Overall accuracy
    accuracy = (y_true == y_pred).sum() / len(y_true)
    avg_loss = total_loss / len(y_true)

    print(f"\n📊 Overall Results:")
    print(f"   Loss:     {avg_loss:.4f}")
    print(f"   Accuracy: {accuracy:.4f} ({accuracy * 100:.1f}%)")

    # Classification report
    print(f"\n📋 Classification Report:")
    print("-" * 60)
    report = classification_report(y_true, y_pred,
                                    target_names=CLASS_NAMES,
                                    digits=3)
    print(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, model_type)

    return accuracy


def plot_confusion_matrix(cm, model_type):
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )
    disp.plot(ax=ax, cmap='Blues', values_format='d', xticks_rotation=45)
    ax.set_title(f'Confusion Matrix — {model_type.upper()} Model',
                  fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    save_path = os.path.join(MODEL_DIR, f"confusion_matrix_{model_type}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n   📊 Confusion matrix saved to: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--model", "-m", type=str, default="cnn",
                        choices=["cnn", "mobilenet"],
                        help="Model to evaluate (default: cnn)")
    args = parser.parse_args()
    evaluate_model(args.model)


if __name__ == "__main__":
    main()
