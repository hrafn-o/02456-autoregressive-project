import torch.nn as nn
import torch.nn.functional as F
from protgen.data import total_tokens

VOCAB_SIZE = len(total_tokens) # 20 + pad + bos + eos
EMBED_DIM = 16 # emb size per token. We only have 23 tokens so 16 is enough
FEATURE_DIM = 128 # 
MAX_LENGTH = 129 # max length of a valid string, with bos and eos
PAD_ID = total_tokens.index("<PAD>")
BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")

def embedding(dim=EMBED_DIM):
    """[B, L] token ids -> [B, L, dim]. A shared lookup table C, as in Bengio et al."""
    return nn.Embedding(VOCAB_SIZE, dim)

def head(in_features, num_classes=VOCAB_SIZE):
    """Linear layer from features to next-token logits.
    Uses one dropout."""
    return nn.Sequential(nn.Dropout(0.1), nn.Linear(in_features, num_classes))

class MLP(nn.Module):
    """ akin to Bengio et al 2003 """

    def __init__(self, context=3):
        super().__init__()
        self.context = context
        self.embed = embedding()
        self.backbone = nn.Sequential(nn.Linear(context*EMBED_DIM, FEATURE_DIM),nn.Tanh())
        self.head = head(FEATURE_DIM)


    def features(self,x):
        x = F.pad(x, (self.context - 1, 0), value =PAD_ID)
        windows = x.unfold(1,self.context,1)
        e = self.embed(windows).flatten(2)
        return self.backbone(e)
    
    def forward(self,x):
        return self.head(self.features(x))
        
