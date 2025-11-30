import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# =========================
# CONFIG
# =========================
BASE_DIR = r"F:\thesis\dataset\WhoIsAlyx\who-is-alyx"
NPZ_PATH = os.path.join(BASE_DIR, "wia_eye_gender_seq_200_with_pid_clean.npz")

BATCH_SIZE = 256
EPOCHS = 3   # keep small just to test
LR = 1e-3

device = torch.device("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
print("Using device:", device)

# =========================
# 1. LOAD DATA
# =========================
data = np.load(NPZ_PATH, allow_pickle=True)

X = data["X"]                # [N, T, F]
y = data["y"]                # [N]
pids = data["player_ids"]    # [N]

print("X shape:", X.shape)
print("y shape:", y.shape)

# turn to float32 / int64
X = X.astype(np.float32)
y = y.astype(np.int64)

# simple sequence-level shuffle+split (not player-level, just for quick gpu test)
num_samples = X.shape[0]
indices = np.arange(num_samples)
rng = np.random.default_rng(123)
rng.shuffle(indices)

split = int(num_samples * 0.8)
train_idx = indices[:split]
test_idx  = indices[split:]

X_train, y_train = X[train_idx], y[train_idx]
X_test,  y_test  = X[test_idx],  y[test_idx]

print("Train samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])

# =========================
# 2. DATASET / DATALOADER
# =========================
class EyeDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)  # [N, T, F]
        self.y = torch.from_numpy(y)  # [N]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_ds = EyeDataset(X_train, y_train)
test_ds  = EyeDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

T = X.shape[1]
F = X.shape[2]
num_classes = 2

# =========================
# 3. SIMPLE GRU MODEL
# =========================
class GRUGenderNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x: [B, T, F]
        out, _ = self.gru(x)       # out: [B, T, H]
        h_last = out[:, -1, :]     # take last timestep [B, H]
        logits = self.fc(h_last)   # [B, num_classes]
        return logits

model = GRUGenderNet(input_dim=F, hidden_dim=64, num_classes=num_classes).to(device)
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =========================
# 4. TRAIN LOOP
# =========================
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)   # [B, T, F]
        batch_y = batch_y.to(device)   # [B]

        optimizer.zero_grad()
        logits = model(batch_x)        # [B, 2]
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_x.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == batch_y).sum().item()
        total_seen += batch_x.size(0)

    train_loss = total_loss / total_seen
    train_acc = total_correct / total_seen

    # ---- EVAL ----
    model.eval()
    test_correct = 0
    test_seen = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_x)
            preds = logits.argmax(dim=1)
            test_correct += (preds == batch_y).sum().item()
            test_seen += batch_x.size(0)

    test_acc = test_correct / test_seen

    print(f"Epoch {epoch}: train_loss={train_loss:.4f}, "
          f"train_acc={train_acc:.4f}, test_acc={test_acc:.4f}")
