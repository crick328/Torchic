def get_settings():
    return {
        "dataset_path": f"LLM/data/dataset/SG_subscene_2048",
        "tok_path": f"LLM/tok.json",
        "jsonl_path": f'LLM/data/dataset/SG_FUSED_LLM.jsonl',

        "speaker_tok": "<|speaker|>",
        "eot_tok": "<|eot|>",
        "seed": 39,

        "embedding_dim": 512,
        "vocab_size": 2048,
        "seq_len": 2048,
        "n_layers": 6,
    }