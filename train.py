import copy

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from dataset_loader import ChestXrayDataset
from model import ChestXrayDenseNet

# ----------------------------- settings ------------------------------------ #
PRETRAINED = True
EPOCHS = 15
LR = 1e-4                    # fine-tuning rate (was 1e-3)
WEIGHT_DECAY = 1e-4          # was 0.01 - far too strong for Adam
BATCH_SIZE = 32
ORIENT = "orientation_model.pth"   # set to None to disable orientation correction
# ---------------------------------------------------------------------------- #

class_names = ["covid", "normal", "pneumonia"]

# Datasets (augmentation on the TRAINING set only)
dataset = ChestXrayDataset("./dataset/atrain", orient_weights=ORIENT, augment=True)
datasetVal = ChestXrayDataset("./dataset/bvalidate", orient_weights=ORIENT)
datasetTest = ChestXrayDataset("./dataset/test", orient_weights=ORIENT)

loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
loader_val = DataLoader(datasetVal, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(datasetTest, batch_size=BATCH_SIZE, shuffle=False)

# Model, loss, optimizer, scheduler
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ChestXrayDenseNet(num_classes=3, pretrained=PRETRAINED).to(device)
print("Device:", device, "| Model: DenseNet-121 | Pretrained:", PRETRAINED)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

best_val_accuracy = 0.0
best_model_state = None

# ----------------------------- training ------------------------------------ #
for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels, paths in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    scheduler.step()
    epoch_loss = running_loss / len(loader)
    epoch_accuracy = 100 * correct / total

    # validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for images, labels, paths in loader_val:
            images, labels = images.to(device), labels.to(device)
            _, predicted = torch.max(model(images), 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    val_accuracy = 100 * val_correct / val_total

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_model_state = copy.deepcopy(model.state_dict())
        torch.save(best_model_state, "best_densenet121.pth")

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {epoch_loss:.4f} "
        f"Training Accuracy: {epoch_accuracy:.2f}% | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

# ------------------------------ testing ------------------------------------ #
model.load_state_dict(best_model_state)
model.eval()

test_correct, test_total = 0, 0
all_labels, all_predictions, misclassified = [], [], []

with torch.no_grad():
    for images, labels, paths in test_loader:
        images, labels = images.to(device), labels.to(device)
        _, predicted = torch.max(model(images), 1)

        for i in range(len(labels)):
            if predicted[i] != labels[i]:
                misclassified.append((paths[i], labels[i].item(), predicted[i].item()))

        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

test_accuracy = 100 * test_correct / test_total

pneumonia_as_normal = [p for p, actual, pred in misclassified if actual == 2 and pred == 1]
print("Number of misclassified images:", len(misclassified))
print("Pneumonia predicted as Normal:", len(pneumonia_as_normal))

# show the pneumonia-predicted-as-normal images
num_images = len(pneumonia_as_normal)
if num_images > 0:
    cols = 4
    rows = (num_images + cols - 1) // cols
    plt.figure(figsize=(12, 3 * rows))
    for i, path in enumerate(pneumonia_as_normal):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(Image.open(path), cmap="gray")
        plt.title("Actual: Pneumonia\nPredicted: Normal")
        plt.axis("off")
    plt.tight_layout()
    plt.show()

# evaluation metrics
print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_predictions))
print(f"\nBest Validation Accuracy: {best_val_accuracy:.2f}%")
print(f"Final Test Accuracy: {test_accuracy:.2f}%")
print("\nClassification Report:")
print(classification_report(all_labels, all_predictions, target_names=class_names))
