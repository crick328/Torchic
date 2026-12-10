import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torchic
from tokenizers import Tokenizer
from torchic import nn
from torchic.tools.sequences import LM_greedy_decode
from torchic.tools.helpers import cat, max


epoch=5
MAX = 200
tokenizer = Tokenizer.from_file("LLM/tok.json")
model = nn.load(f"LanguageModel_{epoch}")
model.eval()

speaker_id = tokenizer.token_to_id("<|speaker|>")
eot_id = tokenizer.token_to_id("<|eot|>")
max_len = 100

prompt = "<|speaker|>Rintaro\nCeleb-seventheen, we have to send the D-mail!<|eot|>\n<|speaker|>Kurisu\n"
decoder_input = nn.Tensor([tokenizer.encode(prompt).ids])

with torchic.no_grad():
    while True:
        print(decoder_input.shape())
        while decoder_input.shape()[1] <= max_len:
            prob = model(decoder_input)
            # Prendiamo i logits dell'ultimo token
            prob = prob[:, -1, :]  # (B, vocab_size)

            # Greedy decoding
            _value, next_token = max(prob, dim=1)

            # Aggiungo il token generato alla sequenza
            print(prob.shape(), decoder_input.shape(), nn.Tensor([next_token]).shape())
            decoder_input = cat(
                [decoder_input, nn.Tensor([next_token])],
                dim=1
            )
            # Controllo EOT
            if next_token == eot_id:
                break
            if decoder_input.shape()[1] == MAX:
                decoder_input = cat(
                    [decoder_input, nn.Tensor([eot_id])],
                    dim=1
                )
                break

        model_out = decoder_input.squeeze(0)

        #print(model_out.shape())
        # predicted text
        model_out_text = tokenizer.decode(model_out.data.tolist(), skip_special_tokens=False)
        print(model_out_text)

        prompt = "\n<|speaker|>Rintaro\n" + input() + "<|eot|>\n<|speaker|>Kurisu\n"
        decoder_input = cat([model_out, nn.Tensor(tokenizer.encode(prompt).ids)]).unsqueeze(dim=0)
        

