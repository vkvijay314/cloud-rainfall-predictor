"""
Train Custom CNN Model for Rainfall Prediction (PyTorch)
=========================================================
A beginner-friendly CNN architecture with 3 convolutional blocks.
Includes data augmentation to handle small datasets.

Usage:
    python train_cnn.py
"""

import os
import copy
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from collections import Counter

# ============================================================
# Configuration
# ============================================================
IMG_SIZE = 224          # Increased from 128 for better feature extraction
BATCH_SIZE = 16
EPOCHS = 60
LEARNING_RATE = 0.0005  # Slightly lower for more stable training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
VAL_DIR = os.path.join(BASE_DIR, "dataset", "val")
MODEL_DIR = os.path.join(BASE_DIR, "models")

CLASS_NAMES = ["High_Rainfall", "Low_Rainfall", "Moderate_Rainfall", "No_Rain", "Not_A_Cloud"]


def compute_class_weights(dataset):
    """
    Compute class weights inversely proportional to class frequency.

    Why: Our dataset is imbalanced (No_Rain has 488 images vs Low_Rainfall
    with only 120). Without weights, the model becomes biased towards the
    majority class and rarely predicts minority classes like High_Rainfall.

    Formula: weight_i = total_samples / (num_classes * count_i)
    """
    targets = [label for _, label in dataset.samples]
    class_counts = Counter(targets)
    total = len(targets)
    num_classes = len(class_counts)

    weights = []
    print("\n📊 Class distribution & weights:")
    for cls_idx in sorted(class_counts.keys()):
        count = class_counts[cls_idx]
        weight = total / (num_classes * count)
        weights.append(weight)
        cls_name = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else f"Class_{cls_idx}"
        print(f"   {cls_name:25s} {count:4d} images  →  weight: {weight:.3f}")

    return torch.FloatTensor(weights).to(DEVICE)


def load_datasets():
    """Load and preprocess training and validation datasets."""
    print("📂 Loading datasets...")

    # Stronger data augmentation for training (helps with small, imbalanced datasets)
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),  # Resize larger for random crop
        transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),         # Random crop for variety
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(30),                       # Stronger rotation
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),                  # Occasional grayscale
        transforms.ToTensor(),                # Converts to [0, 1] and (C, H, W)
        transforms.Normalize([0.5, 0.5, 0.5], # Normalize to [-1, 1]
                             [0.5, 0.5, 0.5]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),  # Random erasing (cutout)
    ])

    # Only resize + normalize for validation (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                             [0.5, 0.5, 0.5])
    ])

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=0)

    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    print(f"   Classes: {train_dataset.class_to_idx}")
    print(f"   Device: {DEVICE}")

    return train_loader, val_loader, train_dataset


class CloudCNN(nn.Module):
    """
    Improved CNN model with 4 convolutional blocks.

    Architecture:
    - Block 1: Conv2D(32) → BatchNorm → ReLU → Conv2D(32) → BatchNorm → ReLU → MaxPool
    - Block 2: Conv2D(64) → BatchNorm → ReLU → Conv2D(64) → BatchNorm → ReLU → MaxPool
    - Block 3: Conv2D(128) → BatchNorm → ReLU → Conv2D(128) → BatchNorm → ReLU → MaxPool
    - Block 4: Conv2D(256) → BatchNorm → ReLU → AdaptiveAvgPool
    - Flatten → Dense(512) → Dropout(0.5) → Dense(128) → Dropout(0.3) → Dense(5)

    Why each layer:
    - Conv2D: Extracts features (edges, textures, patterns) from images
    - Double Conv per block: Captures more complex patterns at each scale
    - BatchNorm: Stabilizes training, allows higher learning rates
    - MaxPool: Reduces spatial dimensions, keeps important features
    - AdaptiveAvgPool: Makes the model work with any input size
    - Dropout: Prevents overfitting by randomly disabling neurons
    - Dense (Linear): Final classification into 5 categories
    """

    def __init__(self, num_classes=5):
        super(CloudCNN, self).__init__()

        # ---- Block 1: Detect basic features (edges, colors) ----
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # ---- Block 2: Detect intermediate features (textures) ----
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # ---- Block 3: Detect complex features (cloud patterns) ----
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # ---- Block 4: High-level features (storm vs clear patterns) ----
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))  # Adaptive pool → always 4×4 output
        )

        # ---- Classification Head ----
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),                     # 50% dropout to prevent overfitting
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)           # Output logits for each class
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.classifier(x)
        return x


def train_one_epoch(model, loader, criterion, optimizer):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, loader, criterion):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def train_model():
    """Train the CNN model and save results."""
    train_loader, val_loader, train_dataset = load_datasets()

    # Compute class weights for imbalanced dataset
    class_weights = compute_class_weights(train_dataset)

    print("\n🧠 Building improved CNN model...")
    model = CloudCNN(num_classes=5).to(DEVICE)

    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(model)

    # Loss with class weights — this is the KEY fix for class imbalance
    # Higher weight = model is penalized MORE for misclassifying that class
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # Cosine annealing scheduler — smoothly decays LR
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    # Training loop
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "cnn_model.pth")

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    patience_counter = 0
    PATIENCE = 12

    print(f"\n🚀 Starting training for {EPOCHS} epochs...")
    print("-" * 60)

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader,
                                                 criterion, optimizer)
        val_loss, val_acc = validate(model, val_loader, criterion)

        scheduler.step(epoch)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:3d}/{EPOCHS} │ "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} │ "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} │ "
              f"LR: {current_lr:.6f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, model_path)
            print(f"         ✅ Best model saved (val_acc: {val_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= PATIENCE:
            print(f"\n⏹️ Early stopping at epoch {epoch+1} (no improvement for {PATIENCE} epochs)")
            break

    print("-" * 60)
    print(f"\n✅ Training complete!")
    print(f"   Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.1f}%)")
    print(f"   Model saved to: {model_path}")

    # Plot training history
    plot_history(history)

    return model, history


def plot_history(history):
    """Plot training and validation accuracy/loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_acc"]) + 1)

    # Accuracy plot
    ax1.plot(epochs, history["train_acc"], label='Train Accuracy', linewidth=2)
    ax1.plot(epochs, history["val_acc"], label='Val Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)

    # Loss plot
    ax2.plot(epochs, history["train_loss"], label='Train Loss', linewidth=2)
    ax2.plot(epochs, history["val_loss"], label='Val Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, "training_history_cnn.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"   📊 Training plot saved to: {plot_path}")
    plt.close()


if __name__ == "__main__":
    train_model()
