import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torchic
from datasets import load_from_disk
from torchic.data.dataloaders.base_classes import Dataset
from LLM.data.SG_dataloader import CausalLMDataLoader

from tokenizers import Tokenizer # pip install tokenizers
from settings import get_settings

from torchic import nn, optim
from torchic.amp import autocast
from tqdm import tqdm
# eval
from torchic.tools.sequences import LM_greedy_decode
from torchic.tools.eval.text_scores import bleu_score
from torchic.tools.visualization.graphs import draw_graph



MODEL_CHECKPOINT = None
OPTIM_CHECKPOINT = None
ACCUM_BATCH = 2     # devo usarla per rappresentare gli step di warmup
ENABLE_AMP = False
USE_BFLOAT16 = True
STREAMS = 0
N_EVAL_EXAMPLES = 1
EPOCHS = 20
SETTINGS = get_settings()

torchic.set_default_precision(32)
torchic.set_default_device("cuda")
torchic.use_brain_float(USE_BFLOAT16)
torchic.set_num_backward_workers(STREAMS)
torchic.set_seed(SETTINGS["seed"])

accum_batch_tensor = nn.Tensor(ACCUM_BATCH)


# NOTE: il seed ha problemi: qualcosa sfugge al seed perche' i training
# NON sono replicabili
# NOTE:
# - vedere se c'e' non determinismo su MNIST e su Transformer + cpu
# - implementare step count tramite _step


# ==== Gestione di dataset e dataloader ====

tokenizer = Tokenizer.from_file(SETTINGS["tok_path"])

# carico in memoria il ds pre-tokenizzato. E' un DatasetDict (HFArrow format)
# dove ogni riga rappresenta una scena (dizionario) con
# dict_keys(['game', 'scene', 'input_ids'])
dataset = load_from_disk(SETTINGS["dataset_path"])
print(f"Colonne del DatasetDict: {dataset['train'][1].keys()}")


# ha uno split unico dummy/default; ne faccio uno vero
dataset = dataset["train"].train_test_split(
    # NOTE: se lo setto a 0.05 NON STA PIU' IN MEMORIA!
    test_size=0.08,
    seed=SETTINGS["seed"]
)
train = Dataset(dataset['train']).subset(0.1, seed=SETTINGS["seed"])
test = Dataset(dataset['test'])
print(test.__len__())
train_dataloader = CausalLMDataLoader(train, batch_size=SETTINGS["batch_size"], pad_token_id=0)
test_dataloader = CausalLMDataLoader(test, batch_size=SETTINGS["batch_size"], pad_token_id=0)


# ==== Modello, Optim e loss ====

model: nn.LanguageTransformer
optimizer: optim.Optimizer

if MODEL_CHECKPOINT:
    model = torchic.nn.load(MODEL_CHECKPOINT)
    initial_epoch =  torchic.nn.get_epoch(MODEL_CHECKPOINT)
else:
    model = torchic.nn.LanguageTransformer(
        embedding_dim=SETTINGS["embedding_dim"],
        vocab_size=SETTINGS["vocab_size"],
        max_len=SETTINGS["seq_len"],
        n_layers=SETTINGS["n_layers"],
        drop_prob=SETTINGS["drop_prob"],
        head_num=SETTINGS["head_num"],
        dim_feed_forward=SETTINGS["dim_feed_forward"],
        allow_fusion=SETTINGS["allow_fusion"]
    )
    initial_epoch = 0
print(model.number_of_params())

if OPTIM_CHECKPOINT:
    optimizer = nn.load(OPTIM_CHECKPOINT, model.parameters())
else:
    #optimizer = optim.Adam8bit(model.parameters(), lr=SETTINGS["lr"])
    optimizer = optim.AdamV5(model.parameters(), lr=SETTINGS["lr"])


loss_fn = torchic.nn.CrossEntropyLoss(ignore_index=tokenizer.token_to_id("<|pad|>"), label_smoothing=SETTINGS["label_smoothing"])
amp_ctx = autocast if ENABLE_AMP else torchic.enable_grad


# ==== Training loop ====

step = 0


for epoch in range(initial_epoch, EPOCHS):
    model.train()
    batch_iterator = tqdm(train_dataloader, desc=f"Processing epoch: {epoch+1:02d}")
    # BUG: ma Manu, stai azzerando il dynamic lr ad ogni epoca!
    # e lo facevi pure con il translator!
    #step = 0
    total_epoch_loss = 0
    num_batches = 0
        
    for batch in batch_iterator:
        #if step == 0:
            #print(f"Prima frase: {tokenizer.decode(batch['input_ids'].squeeze(0).tolist(), skip_special_tokens=False)[:50]}")
            #exit()
        # BUG: come dice il nome, questo deve dipendere dagli step di Optim!
        #step += 1
        num_batches += 1
        

        # input_ids: [A, B, C, D, E]
        # x:         [A, B, C, D]
        # targets:   [B, C, D, E]
        x = batch["input_ids"][:, :-1]
        x_pad_mask = batch["pad_mask"][:, :-1]
        targets = batch["input_ids"][:, 1:]
        # non ne ho bisogno, c'e' ignore_index
        #targets_pad_mask = batch["pad_mask"][:, 1:]

        preds: torchic.Tensor
        logits = model(x, x_pad_mask)
        # NOTE: da capire meglio
        # non ho .flatten() :(
        # (batch, seq_len, vocab_size) -> (batch * seq_len, vocab_size)
        loss = loss_fn(
            #logits.view(-1, SETTINGS["vocab_size"]),
            logits.view(-1, logits.size(-1)),
            targets.view(-1)
        )

        #batch_iterator.set_postfix({"loss": f"{loss.data : 6.3f}"})

        total_epoch_loss += loss.item()
        batch_iterator.set_postfix({
            "loss": f"{loss.item():.3f}", # "difficolta'" del batch corrente
            "avg": f"{total_epoch_loss / num_batches:.3f}" # media corrente
        })

        #draw_graph(logits, format="svg")
        (loss/accum_batch_tensor).backward()
        
        if num_batches % ACCUM_BATCH == 0 or num_batches == len(batch_iterator):
            step += 1
            if SETTINGS["warmup_steps"] != -1:
                dynamic_lr = SETTINGS["embedding_dim"]**-0.5 * min(step**-0.5, step * SETTINGS["warmup_steps"]**-1.5)
                optimizer.lr = dynamic_lr
            optimizer.step()
            optimizer.zero_grad()

    
    # ==== Eval ====
    count = 0
    val_loss_sum = 0.0
    val_batches = 0

    model.eval()
    with torchic.no_grad():
        for batch in test_dataloader:
            x = batch["input_ids"][:, :-1]          # (batch, seq_len)
            x_pad_mask = batch["pad_mask"][:, :-1]  # (batch, 1, 1, seq_len)
            targets = batch["input_ids"][:, 1:]

            logits = model(x, x_pad_mask)
            loss = loss_fn(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

            val_loss_sum += loss.item()
            val_batches += 1
        
        batch_iterator.write(
            f"avg val loss: {val_loss_sum / val_batches:.3f}"
        )

        # predicted_tokens
        model_out, raw_out = LM_greedy_decode(model, tokenizer, 100)#SETTINGS["seq_len"])

        #print(raw_out.shape())
        # predicted text
        model_out_text = tokenizer.decode(model_out.tolist(), skip_special_tokens=False)
        
        batch_iterator.write('-'*80)
        batch_iterator.write(f"Predicted: {model_out_text}")

        

        #if count == N_EVAL_EXAMPLES:
            #break

    #nn.save(model, f"LanguageModel_{epoch}", epoch)
    #nn.save(optimizer, f"Optimizer_{epoch}", epoch)
