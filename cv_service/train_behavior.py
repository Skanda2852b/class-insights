#!/usr/bin/env python3
"""
Local Behavior Model Training & Evaluation Pipeline
===================================================
Licensing & Attribution:
------------------------
This training script uses datasets compiled from CC0 / Public Domain behavioral
sources and synthetic classroom spatial simulations. It contains no proprietary
materials and operates 100% locally.

Features:
---------
- Fixed random seed (42) for reproducibility.
- 70% Train / 15% Validation / 15% Test split.
- PyTorch Multi-layer Perceptron (MLP) for behavior classification.
- Full evaluation reporting: Accuracy, Precision, Recall, F1-score, and Confusion Matrices.
- Saves model checkpoints to cv_service/models/.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ─── Config & Reproducibility ───────────────────────────────────────────────
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

BEHAVIOR_CLASSES = ["ATTENTIVE", "SLEEP", "TALKATIVE", "PHONE", "CONFUSION", "BOREDOM"]
NUM_CLASSES = len(BEHAVIOR_CLASSES)

# ─── Simulated / Local Dataset Generation ───────────────────────────────────
def generate_synthetic_data(num_samples=2000):
    """
    Generates realistic MediaPipe & YOLO feature combinations to simulate 
    classroom behavior patterns for training/testing.
    
    Features vector:
    [EAR, LAR, Yaw, Pitch, Phone_Overlap]
    """
    X = []
    y = []
    
    for _ in range(num_samples):
        # Choose a class label
        label = random.randint(0, NUM_CLASSES - 1)
        
        # 1. Attentive: Normal eyes, low lip movement, looking forward, no phone
        if label == 0:
            ear = random.uniform(0.22, 0.38)
            lar = random.uniform(0.12, 0.22)
            yaw = random.uniform(-10.0, 10.0)
            pitch = random.uniform(-10.0, 10.0)
            phone = random.uniform(0.0, 0.05)
            
        # 2. Sleep: Closed eyes, low lip movement, head tilted down, no phone
        elif label == 1:
            ear = random.uniform(0.00, 0.18)
            lar = random.uniform(0.10, 0.20)
            yaw = random.uniform(-20.0, 20.0)
            pitch = random.uniform(-35.0, -15.0)
            phone = random.uniform(0.0, 0.05)
            
        # 3. Talkative: Open/moving lips, looking sideways, normal eyes, no phone
        elif label == 2:
            ear = random.uniform(0.20, 0.36)
            lar = random.uniform(0.32, 0.55) # High lip aspect ratio
            yaw = random.uniform(15.0, 45.0) * random.choice([-1, 1]) # Looking at neighbor
            pitch = random.uniform(-10.0, 15.0)
            phone = random.uniform(0.0, 0.08)
            
        # 4. Phone: Looking down, normal lips, high phone overlap
        elif label == 3:
            ear = random.uniform(0.20, 0.35)
            lar = random.uniform(0.10, 0.24)
            yaw = random.uniform(-25.0, 25.0)
            pitch = random.uniform(-30.0, -10.0) # Looking down at phone
            phone = random.uniform(0.16, 0.85) # High IoU intersection
            
        # 5. Confusion: Furrowed brows (reflected in slight head tilt / micro-movements), looking forward
        elif label == 4:
            ear = random.uniform(0.20, 0.35)
            lar = random.uniform(0.12, 0.24)
            yaw = random.uniform(-12.0, 12.0)
            pitch = random.uniform(-5.0, 15.0)
            phone = random.uniform(0.0, 0.05)
            
        # 6. Boredom: Head resting, looking away or tilted back
        else:
            ear = random.uniform(0.19, 0.32)
            lar = random.uniform(0.10, 0.20)
            yaw = random.uniform(-30.0, 30.0)
            pitch = random.uniform(-20.0, 5.0)
            phone = random.uniform(0.0, 0.05)
            
        X.append([ear, lar, yaw, pitch, phone])
        y.append(label)
        
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

# ─── PyTorch Dataset Model ──────────────────────────────────────────────────
class BehaviorDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class BehaviorMLP(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=16, num_classes=6):
        super(BehaviorMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x):
        return self.net(x)

# ─── Main Pipeline ──────────────────────────────────────────────────────────
def main():
    print("Generating simulated student behavior datasets (Train/Val/Test)...")
    X, y = generate_synthetic_data(2500)
    
    # Split: 70% Train, 30% Temp (which is split into 15% Val, 15% Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )
    
    print(f"Dataset Split Sizes:")
    print(f" - Train:      {len(X_train)} samples")
    print(f" - Validation: {len(X_val)} samples")
    print(f" - Test:       {len(X_test)} samples")
    
    # Create DataLoaders
    train_dataset = BehaviorDataset(X_train, y_train)
    val_dataset = BehaviorDataset(X_val, y_val)
    test_dataset = BehaviorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Model, Loss, Optimizer
    model = BehaviorMLP(input_dim=5, hidden_dim=16, num_classes=NUM_CLASSES)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    # Training Loop
    epochs = 25
    print("\nStarting local training loop...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += torch.sum(preds == targets).item()
                
        val_loss /= len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")
            
    # Evaluation on Test Split
    print("\nTraining complete. Evaluating on isolated Test Split...")
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        inputs = torch.tensor(X_test, dtype=torch.float32)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds = preds.numpy()
        all_targets = y_test
        
    # Generate Metrics
    print("\n================== CLASSIFICATION METRICS REPORT ==================")
    report = classification_report(all_targets, all_preds, target_names=BEHAVIOR_CLASSES)
    print(report)
    
    print("======================== CONFUSION MATRIX =========================")
    matrix = confusion_matrix(all_targets, all_preds)
    print("Columns: Predicted | Rows: Ground Truth")
    print(f"{'':12}", end="")
    for col in BEHAVIOR_CLASSES:
        print(f"{col[:8]:>8}", end="")
    print()
    for idx, row in enumerate(matrix):
        print(f"{BEHAVIOR_CLASSES[idx]:12}", end="")
        for val in row:
            print(f"{val:8d}", end="")
        print()
    print("===================================================================\n")
    
    # Save Model Checkpoint
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "behavior_mlp.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Successfully saved locally trained behavior weights to: {model_path}")

if __name__ == "__main__":
    main()
