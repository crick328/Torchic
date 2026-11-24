import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torchic
from settings import get_settings
from model import LanguageTransformer
from torchic.tools.helpers import tril, ones
from torchic.dtypes import np_bool


torchic.set_default_device("cuda")
torchic.set_default_precision(32)
SETTINGS = get_settings()

import numpy as np
a = ones((10, 10), dtype=np.bool_)
b = ones((10, 10), dtype=bool)
c = np.ones((10, 10), dtype=bool)

print(a.dtype, b.dtype, c.dtype, a.device)
print(a.dtype == b.dtype)
print(a.dtype == c.dtype)

#exit()


model = LanguageTransformer(
    embedding_dim=SETTINGS["embedding_dim"],
    vocab_size=SETTINGS["vocab_size"],
    max_len=SETTINGS["seq_len"],
    n_layers=1,
)


inp = torchic.randint((10, SETTINGS["seq_len"]), low=0, high=SETTINGS["vocab_size"])
# sta maschera va specificata come la vuoi... Oppure aggiusta l'attention
# Anche nel nuovo dataloader c'e' da vedere se la fai bene
#mask = torchic.Tensor(np.triu(np.full((SETTINGS["seq_len"], SETTINGS["seq_len"]), -1e9), k=1))
bool_mask = tril(
        ones(
            (SETTINGS["seq_len"], SETTINGS["seq_len"]),
            # posso lasciare il bool di python; numpy/cupy se lo gestiscono
            # senza problemi
            dtype=bool,
        )
    )
ou = model(inp)
print(ou.shape())
print(model.__repr__())