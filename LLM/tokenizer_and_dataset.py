import json
from os.path import join, exists

from tokenizers import Tokenizer # pip install tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers import pre_tokenizers
from tokenizers import decoders

from datasets import load_dataset
from settings import get_settings

# NOTE: se in futuro ci sara' un dataset di validation, il tokenizer
# NON deve usarlo per creare il vocabolario del LLM 


SETTINGS = get_settings()


# usata per dare il testo di training in pasto al tok
def tok_training_corpus_iterator(jsonl_path: str):  
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for scene in f:
            scene_data = json.loads(scene)
            
            scene_text = ""
            for turn in scene_data["turns"]:
                # NON inserisco i token speciali nel corpus
                # di training del tokenizer
                scene_text += f"{turn['speaker']}\n{turn['text']}\n"
            yield scene_text


# usata per tokenizzare il ds tramite .map()
def tokenize_scene_(example):
    '''
    Prendo tutte le battute di una scena (file), aggiungo i token
    speciali, tokenizzo e restituisco
    '''
    scene_text = ""
    for turn in example["turns"]:
        scene_text += f"<|speaker|>{turn['speaker']}\n{turn['text']}<|eot|>\n"
    
    encoded = tokenizer.encode(scene_text, add_special_tokens=False).ids
    # metto la frase tokenizzata in una nuova colonna
    # (cosi' droppo quella con il plain text)
    assert min(encoded) >= 0
    assert max(encoded) <= 65535
    return {"input_ids": encoded}


def tokenize_scene(batch):
    '''
    Funzione chiamata da HFArrow.map() per tokenizzare le frasi del
    dataset e dividerle, in concomitanza di <|eot|>, qualora superassero
    la seq_len data.
    Lo fa buttando la struttura precedente in modo da poter duplicare
    i metadati e aggiungere righe, ognuna delle quali equivarra'
    ad una subscene.

    Args:
        batch (Dict): dictionary where each key is associated to a list of
            values (which were part of the original dicts)
    
    Returns: dictionary where each row is a subscene
    '''
    # creo un dizionario vuoto droppando la colonna turns
    output = {
        col_name: []
        for col_name in batch.keys() if col_name != "turns"
    }
    # aggiungo la colonna nuova
    output["input_ids"] = []

    for row_idx in range(len(batch["turns"])):
        current_subscene = []

        for turn in batch["turns"][row_idx]:
            turn_text = (
                f"<|speaker|>{turn['speaker']}\n"
                f"{turn['text']}<|eot|>\n"
            )

            encoded = tokenizer.encode(turn_text, add_special_tokens=False).ids
            if len(encoded) > SETTINGS["seq_len"]:
                raise ValueError(
                    f"Turno lungo {len(encoded)} tokens VS "
                    f"limite di {SETTINGS['seq_len']}. "
                    f"{batch["scene"][row_idx]}, {turn_text}"
                )

            # se il turno non entra, chiudo la subscene
            if len(current_subscene) + len(encoded) > SETTINGS["seq_len"]:
                # appendo cio' che ho codificato finora
                output["input_ids"].append(current_subscene)

                # duplico i metadati della scena originale
                for col_name in output:
                    # copia-incollo tutto tranne in input_ids
                    if col_name != "input_ids":
                        output[col_name].append(batch[col_name][row_idx])
                current_subscene = []
            current_subscene.extend(encoded)

        # se e' avanzato qualcosa
        if current_subscene:
            output["input_ids"].append(current_subscene)

            for col in output:
                if col != "input_ids":
                    output[col].append(batch[col][row_idx])
    return output


# ==== STEP 1: definizione ed addestramento del tokenizer ====

if not exists(SETTINGS["tok_path"]):
    # non metto nessun unknown token perche' tanto non si verificano
    tokenizer = Tokenizer(BPE(unk_token=None))
    # aggiunge uno spazio artificale ad inizio stringa. Di norma e'
    # una buona pratica per evitare rappresentazioni diverse per la stessa
    # parola ("cazzo" vs " cazzo")
    # Lo disattivo perche' me lo mette tra <|speaker|> e il nome
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    # importante per visualizzare correttamente i tokens, come lo "spazio" Ġ
    tokenizer.decoder = decoders.ByteLevel()

    # visto che non fanno piu' parte del corpus, gli posso aggiungere direttamente
    # in fase di training, cosi' risparmio anche spazio sul disco (che altrimenti
    # verrebbe sprecato per sti tokens)
    special_tokens = ["<|pad|>", "<|speaker|>", "<|eot|>"]
    trainer = BpeTrainer(
        vocab_size=SETTINGS["vocab_size"],
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True
    )

    tokenizer.train_from_iterator(
        tok_training_corpus_iterator(SETTINGS["jsonl_path"]),
        trainer
    )

    tokenizer.save(SETTINGS["tok_path"])
    print(f"Tokenizer salvato con successo")
else:
    tokenizer = Tokenizer.from_file(SETTINGS["tok_path"])
    print("Tokenizer caricato con successo")

from datasets import load_dataset, Sequence, Value, DatasetDict, Features
# senza di questo si rompe il multiprocessing di dataset.map()
'''
if __name__ == '__main__':

    # ==== STEP 2: tokenizzazione del ds e salvataggio ====
    dataset = load_dataset('json', data_files=SETTINGS["jsonl_path"])

    # tokenizzo tutto il dataset
    tokenized_dataset = dataset.map(
        #tokenize_scene,
        tokenize_scenes,
        batched=True,
        batch_size=100,
        remove_columns=["turns"], # droppo la colonna con le frasi in chiaro
        num_proc=4                # multiprocessing
    )

    tokenized_dataset = tokenized_dataset.cast_column(
        "input_ids",
        Sequence(Value("uint16"))
    )

    print(tokenized_dataset)
    print(tokenized_dataset['train'][0]) # Vedrai game, scene e input_ids pronti
    # Salva l'intero dataset Arrow su disco
    tokenized_dataset.save_to_disk(SETTINGS["tok_ds_path"])
    print("Dataset salvato su disco!")
'''
if __name__ == '__main__':

    dataset = load_dataset(
        'json',
        data_files=SETTINGS["jsonl_path"]
    )

    tokenized_dataset = dataset.map(
        tokenize_scene,
        batched=True,
        batch_size=10,
        remove_columns=["turns"],
        num_proc=1
    )

    # Compressione degli ID
    tokenized_dataset = tokenized_dataset.cast_column(
        "input_ids",
        Sequence(Value("uint16"))
    )

    print(tokenized_dataset)
    print(tokenized_dataset["train"][0])
    print(tokenizer.decode(tokenized_dataset["train"][0]['input_ids'], skip_special_tokens=False))

    tokenized_dataset.save_to_disk(
        SETTINGS["dataset_path"]
    )

    print("Dataset salvato su disco!")