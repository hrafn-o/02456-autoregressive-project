import torch
from torch.utils.data import DataLoader
from protgen.data import ProteinDataset, IGNORE_INDEX
import math, os
import random, numpy as np
import torch.nn.functional as F
from protgen.models import build_model
from protgen.models.conditional import NULL

device = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


data = ProteinDataset("data/train.csv")
loader = DataLoader(data, batch_size=64, shuffle=True)


def run_epoch(model, loader, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n_tokens = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for x, target, y, _ in loader:
            x, target, y = x.to(device), target.to(device), y.to(device)
            if train:
                drop = torch.rand(len(y), device=device) < P_DROP
                y = torch.where(drop, torch.full_like(y, NULL), y)
            logits = model(x, y)
            loss = F.cross_entropy(logits.transpose(1,2), target, ignore_index=IGNORE_INDEX)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
            mask = target != IGNORE_INDEX
            n = mask.sum().item()
            total_loss += loss.item() * n
            correct += (logits.argmax(-1)[mask] == target[mask]).sum().item()
            n_tokens += n
            
    return total_loss / n_tokens, correct / n_tokens


# model = build_model("mlp")
MODEL = "conditional"
P_DROP = 0.15
CKPT = f"results/models/{MODEL}_seed{SEED}.pt"
model = build_model(MODEL).to(device)
print(f"device: {device}")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

os.makedirs("results/models", exist_ok=True)

val_data = ProteinDataset("data/val.csv")
val_loader = DataLoader(val_data, batch_size=64, shuffle=False)

best_val_loss = math.inf
for epoch in range(20):
    train_loss, train_acc = run_epoch(model, loader, optimizer)
    val_loss, val_acc = run_epoch(model, val_loader)
    print(f"epoch {epoch:2d}  train {train_loss:.3f}  val {val_loss:.3f}  "
          f"ppl {math.exp(val_loss):.2f}  acc {val_acc:.3f}")
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), CKPT)


#Test weights
model.load_state_dict(torch.load(CKPT))

test_data = ProteinDataset("data/test.csv")
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
test_loss, test_acc = run_epoch(model, test_loader)
print(f"test ppl {math.exp(test_loss):.2f}  acc {test_acc:.3f}")






