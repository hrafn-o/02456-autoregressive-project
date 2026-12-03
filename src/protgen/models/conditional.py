import torch
import torch.nn as nn
from protgen.data import total_tokens
from .transformer import D_MODEL, DROPOUT, FF_DIM, MAX_LENGTH, N_HEAD, N_LAYERS

VOCAB_SIZE = len(total_tokens)
NUM_CLASSES = 3     # AcyP, HPr, HU
NULL = NUM_CLASSES               # index 3: "no label given", the unconditional case


class ConditionalTransformer(nn.Module):
    """Causal decoder-only transformer, told which family it is writing.
    """

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.positions = nn.Embedding(MAX_LENGTH, D_MODEL)
        self.labels = nn.Embedding(NUM_CLASSES + 1, D_MODEL)
        self.dropout = nn.Dropout(DROPOUT)

        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEAD, dim_feedforward=FF_DIM, dropout=DROPOUT,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(layer, num_layers=N_LAYERS,
                                              norm=nn.LayerNorm(D_MODEL),
                                              enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(D_MODEL, VOCAB_SIZE))

    def features(self, x, y):                              # x: [B, L] ids, y: [B] labels
        """[B, L] + [B] -> [B, L, D_MODEL]. The feature at t depends only on x[<= t] and y."""
        assert x.shape[1] <= MAX_LENGTH, f"sequence of {x.shape[1]} exceeds {MAX_LENGTH}"
        positions = torch.arange(x.shape[1], device=x.device)
        h = self.dropout(self.embed(x) + self.positions(positions) + self.labels(y)[:, None, :])     # [B, L, D]
        causal = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool,
                                       device=x.device), diagonal=1)
        return self.backbone(h, mask=causal, is_causal=True)

    def forward(self, x, y):
        return self.head(self.features(x, y))              # [B, L, V]