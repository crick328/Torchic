import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from torchic.nn.models.transformer import MultiHeadAttention, FeedForwardBlock, Dropout, PositionalEncoding, LayerNormalization
from torchic.nn.layers.linears import Embedding
from torchic.nn.initializers import normal
from torchic.nn.module import Module, ModuleList
from torchic import Tensor
from torchic.tools.helpers import tril, ones
from torchic.dtypes import float16


# a sto punto, dentro Models, farei una cartella Transformer
# con tre file:
# - bilingual.py con classi e varianti solo sue
# - llm.py idem
# - ?.py con le classi che usano entrambi


class DecoderOnlyLayer(Module):
    __slots__ = (
        "self_attention", "ffb",
        "dropout1", "dropout2",
        "norm1", "norm2"
    )

    def __init__(self, embedding_dim: int, head_num: int, dim_feed_forward: int, drop_prob: float,
                 allow_fusion: bool = False) -> None:
        
        self.self_attention = MultiHeadAttention(embedding_dim=embedding_dim, head_num=head_num, allow_fusion=allow_fusion)
        self.dropout1 = Dropout(drop_prob)
        self.norm1 = LayerNormalization(embedding_dim)

        self.ffb = FeedForwardBlock(embedding_dim=embedding_dim, d_ff=dim_feed_forward, dropout=drop_prob)
        self.dropout2 = Dropout(drop_prob)
        self.norm2 = LayerNormalization(embedding_dim)

    def __call__(self, x: Tensor, mask: Tensor = None) -> Tensor:
        # qua lascerei solo il norm_first (pre attention), tanto e' il migliore
        residual_x = x
        x = self.norm1(x)
        x = residual_x + self.dropout1(self.self_attention(q=x, k=x, v=x, mask=mask))
    
        residual_x = x
        x = residual_x + self.dropout2(self.ffb(self.norm2(x)))

        return x



class LanguageTransformer(Module):
    __slots__ = ("embeddings", "embedding_dim_sqrt", "positional_encoding",
                 "layers", "norm", "causal_mask")

    def __init__(
            self, embedding_dim: int, vocab_size:int,
            max_len: int, n_layers: int,
            drop_prob: float=0.1, head_num: int=8,
            dim_feed_forward: int=2048, allow_fusion=True
        ):
        
        self.embeddings = Embedding(vocab_size, embedding_dim, _init_funct=normal)
        self.embedding_dim_sqrt = Tensor(embedding_dim).sqrt()
        self.positional_encoding = PositionalEncoding(embedding_dim, max_len, drop_prob)

        self.layers = ModuleList(
            # droppa la cross e il blocco relativo (e' necessario?)
            DecoderOnlyLayer(embedding_dim, head_num, dim_feed_forward, drop_prob, allow_fusion=allow_fusion)
            for _ in range(n_layers)
        )
        self.norm = LayerNormalization(embedding_dim)

        # questa maschera si occupa di mascherare i token futuri
        # sia in training che in inference: ogni riga (token)
        # dell'attention matrix deve poter vedere solo se stessa
        # e le precedenti fino alle rispettive colonne.
        # True = posizione consentita (triangolo in sx + diagonale)
        # Le due dim aggiuntive sono per broadcast di seq_len
        self.causal_mask = tril(ones((1, 1, max_len, max_len), dtype=bool))


    # i pad servono solo per allineare frasi di lunghezza diverse quando
    # hai una batch size, percio' la pad_mask non serve in inference
    def __call__(self, x: Tensor, pad_mask: Tensor=None):
        B, S = x.shape()
        mask = self.causal_mask[:, :, :S, :S]

        if pad_mask is not None:
            # NO! 'mask' e' una vista, percio' modifica self.causal_mask!
            #mask &= pad_mask.view(B, 1, 1, S)
            mask = mask & pad_mask.view(B, 1, 1, S)

        
        x = self.embeddings(x)
        # embeddings e' safe 2, ma x e' float32...
        #assert x.dtype == float16, x.dtype
        x *= self.embedding_dim_sqrt      # per ora lo lascio
        #assert x.dtype == float16
        x = self.positional_encoding(x)
        #assert x.dtype == float16

        for layer in self.layers.modules:
            #x = layer(x, x, mask, mask)
            x = layer(x, mask)
            #assert x.dtype == float16
        x = self.norm(x)
        #assert x.dtype == float16

        # weight tying: riciclo la matrice di embedding per riproiettare
        # i vettori nello spazio dei tokens
        return x @ self.embeddings.weights.T


# in effetti non ci ho pensato, ma servono anche nuove metriche per valutare
# il modello, tipo la perplexity

# mi sa anche che il seed di Pytorch non viene dato agli init...