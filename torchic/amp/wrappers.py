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

def wrapper_loss_funct(func, safeness):
    def cast_if_needed(self, x, y):
        x = _manage_arg_dtype(x, safeness)
        y = _manage_arg_dtype(y, safeness)
        return func(self, x, y)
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
    # non gestisco tensori su CPU e nemmeno interi. Quest'accortezza e' stata
    # introdotta per CrossEntropyLoss.__call__(), in quanto "target" deve
    # essere un intero e quindi non va castato. In generale, mi
    # pare una buona practice quella di ignorare gli interi. Tanto non
    # possono richiedere il gradiente e al massimo vengono gestiti
    # dalla type promotion
    if not arg.device == "cuda" or arg.dtype.kind == 'i' or arg.dtype.kind == 'u':
        return arg
    
    match safeness:
        case -1:
            # funzione in blacklist: devo accertarmi che sia in fp32
            casted = arg.to(float32)
        
        # per il momento non faccio nulla con le funzioni neutre
        #case 0: pass

        case 0|1|2:
            # devo lavorare in fp16
            tensor_id = id(arg)
            if tensor_id in amp_cache.keys():
                casted = amp_cache[tensor_id]
                # riassegno la backward in modo che i gradienti fluiscano
                # organicamente nei master e vengano accumulati li' in float32
                casted.register_backward_if_needed(back_op.ToCopyBackward, arg, arg.device, arg.dtype)
            else:
                # astype() crea un nuovo tensore, percio' non e'
                # necessario usare .clone()
                casted = arg.to(CONFIG["mixed_precision"]["dtype"])

                # non ha senso salvare in cache tensori intermedi che cambiano
                # ad ogni forward, percio' mi assicuro che siano leaf
                if USE_CACHE and arg.is_leaf and arg.requires_grad:
                    amp_cache[tensor_id] = casted
        case _:
            raise RuntimeError(
                f"I received a safeness level of {safeness}, which "
                "isn't inside of the accepted range [-1, 2]."
            )
    return casted