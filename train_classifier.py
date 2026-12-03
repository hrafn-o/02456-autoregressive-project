import torch
from torch.utils.data import DataLoader
from protgen.data import ProteinDataset, IGNORE_INDEX
import math, os
import random, numpy as np
import torch.nn.functional as F
from protgen.models import build_model
from protgen.data import ProteinDataset, total_tokens
from protgen.models import build_model, FamilyClassifier

PAD_ID = total_tokens.index("<PAD>")

device = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 0
GEN_SEED = 0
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
        for x, _, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)                            # [B, L, 3]
            mask = x != PAD_ID                           
            target = y[:, None].expand_as(mask)         
            loss = F.cross_entropy(logits[mask], target[mask])

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
            n = mask.sum().item()
            total_loss += loss.item() * n
            correct += (logits[mask].argmax(-1) == target[mask]).sum().item()
            n_tokens += n
            
    return total_loss / n_tokens, correct / n_tokens


# model = build_model("mlp")
MODEL = "transformer"
GEN_CKPT = f"results/models/{MODEL}_seed{GEN_SEED}.pt"
CKPT = f"results/models/classifier_{MODEL}_seed{SEED}.pt"


generator = build_model(MODEL)
generator.load_state_dict(torch.load(GEN_CKPT, map_location=device))
model = FamilyClassifier(generator).to(device)

trainable = [p for p in model.parameters() if p.requires_grad]
frozen = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in trainable)
print(f"trainable {sum(p.numel() for p in trainable):,}  frozen {frozen:,}")

optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-2)

os.makedirs("results/models", exist_ok=True)

val_data = ProteinDataset("data/val.csv")
val_loader = DataLoader(val_data, batch_size=64, shuffle=False)

best_val_loss = math.inf
for epoch in range(20):
    train_loss, train_acc = run_epoch(model, loader, optimizer)
    val_loss, val_acc = run_epoch(model, val_loader)
    print(f"epoch {epoch:2d}  train {train_loss:.3f} acc {train_acc:.3f}  "
          f"val {val_loss:.3f} acc {val_acc:.3f}")
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), CKPT)


#Test weights
model.load_state_dict(torch.load(CKPT))

test_data = ProteinDataset("data/test.csv")
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
test_loss, test_acc = run_epoch(model, test_loader)
print(f"test loss {test_loss:.3f}  acc {test_acc:.3f}")






