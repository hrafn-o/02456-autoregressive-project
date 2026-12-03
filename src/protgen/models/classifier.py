import torch.nn as nn

FEATURE_DIM = 128                #  D_MODEL / FEATURE_DIM of backbone
NUM_CLASSES = 3      # AcyP, HPr, HU
DROPOUT = 0.1


class FamilyClassifier(nn.Module):
    """A noisy family predictor: p_phi(y | x_<=i) at every position i of a sequence.
    """

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

        for parameter in self.backbone.parameters(): # freeze the backbone
            parameter.requires_grad = False
  
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(FEATURE_DIM, NUM_CLASSES))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):                      # x: [B, L] token ids
        return self.head(self.backbone.features(x))        # [B, L, NUM_CLASSES]