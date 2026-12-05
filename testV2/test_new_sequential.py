import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torchic
from torchic import nn
from torchic.nn.models.sequential import Sequential
import inspect
import json

model = Sequential(
    nn.Linear(2, 2),
    nn.Softmax(0),

)



config = model.get_config()
print(json.dumps(config, indent=4))

# NON funziona perche' _modules non e' un Module!
#print(model.__repr__())
#print(model.state_dict())
#print(model)
exit()



# e' solo un ptr allo stesso oggetto
print(model._init_params[0][0].weights[0], model.modules[0].weights)
model.modules[0].weights[0] = 99.88
print(model._init_params[0][0].weights[0], model.modules[0].weights)