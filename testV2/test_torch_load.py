import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torchic
import torch
from safetensors.torch import save_model
from torchic.nn import save_load
from torchic.nn.models.sequential import Sequential

torch_model = torch.nn.Sequential(
    torch.nn.Linear(2, 2),
    #torch.nn.MultiheadAttention(2, 2),
    torch.nn.Softmax(0)
)
my_model = Sequential(
    torchic.nn.Linear(2, 2),
    torchic.nn.Softmax(0)
)

# io li chiamo linear0.weights, pytorch 0.weight
# Come chiama gli altri valori? In ogni caso dovrei avere
# tutti i nomi uguali. E' fattibile solo per un Sequential lezzo

print(torch_model.state_dict())
print(my_model.state_dict())



save_model(torch_model, "torch_model.safetensors")
state_dict = save_load.load_safetensors("torch_model.safetensors")
my_model.load_state_dict(state_dict)

print(torch_model.state_dict())
print(my_model.state_dict())