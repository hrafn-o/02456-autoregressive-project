import torch
import torch.nn as nn
from protgen.data import total_tokens

VOCAB_SIZE = len(total_tokens)   # 20 + pad + bos + eos
D_MODEL = 128                    
N_HEAD = 4                       
N_LAYERS = 3                 
FF_DIM = 2 * D_MODEL                   
DROPOUT = 0.1
MAX_LENGTH = 129                 # <BOS> + 127 residues + <EOS>
PAD_ID = total_tokens.index("<PAD>")


class Transformer(nn.Module):
    """Causal decoder-only transformer (Vaswani et al. 2017, the decoder without cross-attention).
    """

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.positions = nn.Embedding(MAX_LENGTH, D_MODEL)
        self.dropout = nn.Dropout(DROPOUT)

        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEAD, dim_feedforward=FF_DIM, dropout=DROPOUT,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(layer, num_layers=N_LAYERS,
                                              norm=nn.LayerNorm(D_MODEL),
                                              enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(D_MODEL, VOCAB_SIZE))

    def features(self, x):                                 # x: [B, L] token ids
        """[B, L] -> [B, L, D_MODEL]. The feature at t depends only on x[<= t]."""
        assert x.shape[1] <= MAX_LENGTH, f"{x.shape[1]} is larger than {MAX_LENGTH}"
        positions = torch.arange(x.shape[1], device=x.device)          # [L]
        h = self.dropout(self.embed(x) + self.positions(positions))    # [B, L, D]
        causal = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), diagonal=1)
        return self.backbone(h, mask=causal, is_causal=True)           # [B, L, D]

    def forward(self, x):
        return self.head(self.features(x))                             # [B, L, V]