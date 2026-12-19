def get_settings():
    return {
        "dataset_path": f"LLM/data/dataset/SG_subscene_2048",
        "tok_path": f"LLM/tok.json",
        "jsonl_path": f'LLM/data/dataset/SG_FUSED_LLM.jsonl',

        "speaker_tok": "<|speaker|>",
        "eot_tok": "<|eot|>",
        "seed": 39,
        "lr": 10**-4,
        "warmup_steps": 150,
        "label_smoothing": 0.1,
        "batch_size": 1,

        "embedding_dim": 512,
        "vocab_size": 2048,
        "seq_len": 2048,
        "n_layers": 3,
        "drop_prob": 0.1,
        "head_num": 4, # raddoppiarla comporta un +50% memoria (ma giustamente 0 parametri aggiunti)
        "dim_feed_forward": 2048,
        "allow_fusion": True
    }