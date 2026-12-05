import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


from torchic import nn, optim
from torchic.nn import save_load
from LLM.model import LanguageTransformer



# NOTE: da testare save/load con cuda
model = LanguageTransformer(
    embedding_dim=80,
    vocab_size=20,
    max_len=5,
    n_layers=2,
    allow_fusion=True
)
model2 = nn.Sequential(
    nn.Linear(2, 2),
    nn.ReLU(),
    nn.Linear(2, 2),
    nn.Softmax(0)
)
optimizer = optim.AdamV5(model.parameters(), lr=120)


save_load.save(optimizer)
loaded_optim = save_load.load(params_for_optim=model.parameters())
assert optimizer.lr == loaded_optim.lr
assert optimizer.m[1].all() == loaded_optim.m[1].all()
assert optimizer.v[4].all() == loaded_optim.v[4].all()


save_load.save(model)
loaded_model = save_load.load()
assert model.embeddings.weights == loaded_model.embeddings.weights
assert model.embeddings.weights.device == loaded_model.embeddings.weights.device


save_load.save(model2)
loaded_model2 = save_load.load()
assert model2[0].weights == loaded_model2[0].weights
assert model2[0].weights.device == loaded_model2[0].weights.device


# ora resta da capire come gestire optim.params
# + gestire ereditarieta' di Optimizers
# + riciclare suo init per params
# + perche' la repr di ActivationFunction non ha nn. davanti alla classe?
#   Parrebbe anche che quel repr non viene chiamato per costruire la repr
#   del modello
# => non c'e coerenza: Act e Linear non mettono nn., ma Module si! Ma allora
#    esiste qualcuno che la usa? Si! Chi eredita da Module senza
#    override, quindi LanguageTransformer e ModuleList
# + ha ragione Gemini: la repr di Optimizer non worka. A sto punto eredita
#   da ForceSlots, come Activations, cosi' puoi salvarti gli init params
#   (sperando che non faccia cagate con i parametri del modello...)

# Mi pare che sta ricreazione da stringa sia un anello debole...
# Per fortuna e' opzionale, ma inizia a scricchiolare troppo ed a richiedere
# boilerplate poco simpatico

# Tutto fatto!