from torchic.dtypes import float32
import torchic.autograd.functions as back_op
from torchic.settings import CONFIG

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from torchic.cuda_tensor import Tensor

# serve solo in caso di weight tying o di accumlation steps
amp_cache = {}
USE_CACHE=True  # va inserita nei settings di libreria

# NOTE: si puo' pensare ad un wrapper dedicato per le riduzioni

def wrapper_single_param(func, safeness):
    def cast_if_needed(x: 'Tensor'):
        x = _manage_arg_dtype(x, safeness)
        return func(x)
    return cast_if_needed

def wrapper_double_param(func, safeness):
    def cast_if_needed(self, other):
        self = _manage_arg_dtype(self, safeness)
        other = _manage_arg_dtype(other, safeness)
        return func(self, other)
    return cast_if_needed

def wrapper_act_funct(func, safeness):
    def cast_if_needed(self, x):
        x = _manage_arg_dtype(x, safeness)
        return func(self, x)
    return cast_if_needed

# RAFFAZZONATA
def generic_wrapper(func, safeness):
    def cast_if_needed(self, *args, **kwargs):
        if self.__class__.__name__ == "Tensor":
            self = _manage_arg_dtype(self, safeness)
        if len(args) > 0 and args[0].__class__.__name__ == "Tensor":
            args[0] = _manage_arg_dtype(args[0], safeness)
        return func(self, *args, **kwargs)
    return cast_if_needed


def _manage_arg_dtype(arg: 'Tensor', safeness: int) -> 'Tensor':
    '''
    If `arg` is a `Tensor` on cuda, it gets casted based on the `safeness`
    level of the function that is about to enter.
    If `safeness` equals:
    - (-1): cast to `float32`;
    - (0): maintain dtype;
    - (1, 2): cast to `CONFIG["mixed_precision"]["dtype"]`, which 
        usually is `float16`/`bflot16`. If amp cache is enabled,
        it can be saved for future forwards, but gets cleaned
        when `Optimizer.zero_grad()` is called.
    '''
    if not arg.device == "cuda":
        return arg
    
    match safeness:
        case -1:
            # funzione in blacklist: devo accertarmi che sia in fp32
            casted = arg.to(float32)
        
        # per il momento non faccio nulla con le funzioni neutre
        case 0: pass

        case 1|2:
            # devo lavorare in fp16

            # non ha senso salvare in cache tensori intermedi
            # che sono da buttare al prossimo forward, percio'
            # mi assicuro che siano leaf
            if USE_CACHE and arg.is_leaf and arg.requires_grad:
                tensor_id = id(arg)

                if tensor_id not in amp_cache.keys():
                    # cache miss
                    #print(f"MISS: {tensor_id}")
                    # mantengo i parametri originali in fp32 e faccio il calcolo
                    # con una copia in fp16
                    casted = arg.clone().to(CONFIG["mixed_precision"]["dtype"])
                    amp_cache[tensor_id] = casted
                else:
                    # cache hit
                    #print("HIT")

                    # riassegno la backward (altrimenti i gradienti
                    # rimarrebbero nei tensori fp16, verrebbero accumulati
                    # in fp16 e dovrei copiarli uno ad uno nei master prima
                    # di chiamare .step()) e restituisco il tensore in cache
                    casted = amp_cache[tensor_id]
                    casted.register_backward_if_needed(back_op.ToCopyBackward, arg, arg.device, arg.dtype)
                    
            else:
                # converto direttamente (non inplace, ha backward)
                # cosi' non mantengo il tipo originale (int, float, ecc),
                # ma comunque dovrei vedere solo float perche' solo
                # quelli possono richiedere un gradiente
                casted = arg.to(CONFIG["mixed_precision"]["dtype"])
        
        case _:
            raise RuntimeError(
                f"I received a safeness level of {safeness}, which "
                "isn't inside of the accepted range [-1, 2]."
            )
    return casted