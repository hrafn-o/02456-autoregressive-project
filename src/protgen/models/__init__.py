from .mlp import MLP
from .transformer import Transformer
from .classifier import FamilyClassifier
from .conditional import ConditionalTransformer


MODELS = {
    'mlp' : MLP,
    'transformer' : Transformer,
    'conditional' : ConditionalTransformer
}

def build_model(name):
    return MODELS[name]()


