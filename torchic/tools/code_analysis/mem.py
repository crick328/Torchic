from torchic import nn
from torchic.nn.models.sequential import Sequential
from torchic.autograd.functions import BackwardFunction
from torchic.autograd.backprop import ArrayType
from torchic.cuda_tensor import Tensor
import numpy as np
from torchic.settings import CUPY_AVAILABLE
if CUPY_AVAILABLE:
    import cupy as cp
import sys


# anziche' usare i Python Ids, vado direttamente a recuperare
# l'indirizzo di memoria. Tuttavia, non devo contare due volte le
# views, quindi passo da un semplice .ptr a sta roba per risalire
# all'indirizzo main e contarlo una sola volta e per bene (con
# il suo dato di memoria)
def storage_info(array: Tensor | ArrayType) -> tuple[tuple[str, int], int]:
    '''
    Returns the pointer and the amount of memory used by the given
    ndarray or Tensor. Pointers are paired with a string that
    specifies the device in order to avoid addresses collisions
    (it might happens that two tensors have the same adx but are on
    different devices).
    '''
    if hasattr(array, "_data"):
        array = array._data

    # CuPy
    if hasattr(array, "data") and hasattr(array.data, "mem"):
        mem = array.data.mem
        return ("cuda", int(mem.ptr)), int(mem.size)

    # NumPy
    if isinstance(array, np.ndarray):
        base = array
        while isinstance(base.base, np.ndarray):
            base = base.base

        ptr = int(base.__array_interface__["data"][0])
        return ("cpu", ptr), int(base.nbytes)

    raise TypeError(f"Unsupported array type: {type(array)}")

def graph_memory_usage(root_tensor: Tensor) -> int:
    substack = [root_tensor]
    seen_ptrs = set()
    ref_counts = {}
    nbytes = 0

    while len(substack) > 0:
        tensor = substack.pop()
        key, size = storage_info(tensor)

        # prendo i bytes del tensore
        if key not in seen_ptrs:
            seen_ptrs.add(key)
            nbytes += size
        
        # stessa logica di backward
        if not tensor.is_leaf:
            grad_fn = tensor.grad_fn

            # misuro i bytes del ctx
            for saved in grad_fn.ctx:
                # se non e' un tensore
                # questo non filtra i tipi numpy, che compaiono
                # come ctx di ToCopyBackward
                #print(saved)
                if (
                    not hasattr(saved, "nbytes")
                    or isinstance(saved, type)
                    or np.issubdtype(saved.dtype, np.floating)
                ):
                    continue

                key, size = storage_info(saved)
                if key not in seen_ptrs:
                    seen_ptrs.add(key)
                    nbytes += size

            if grad_fn.ref_count > 1:
                # per non sporcare i valori di backward, ne faccio una
                # copia e lavoro su quella
                if grad_fn.id not in ref_counts.keys():
                    ref_counts[grad_fn.id] = grad_fn.ref_count

                # verifico la condizione originale sulla mia copia
                if ref_counts[grad_fn.id] > 1:
                    ref_counts[grad_fn.id] -= 1
                    continue 

            for parent in grad_fn.parents():
                if parent is not None:
                    substack.append(parent)
    return nbytes

def optimizer_memory_usage(optim, ignore_params: bool=True):
    pass


# Mi sa che e' codice obsoleto
# NOTE: Non serve supportare le misure delle BackwardFunction perche'
# i leaf tensor (cioe' quelli che passano qui) non hanno grad_fn
def get_nbytes(obj: Tensor | nn.Module | nn.ModuleList | Sequential, _visited: set=None) -> int:
    if not _visited:
        _visited = set()
        
    # non conto due volte gli oggetti se sono puntati da piu' refernces
    if id(obj) in _visited:
        # short-circuit
        return 0
    
    _visited.add(id(obj))

    if isinstance(obj, (np.ndarray, cp.ndarray)):
        return obj.nbytes
    
    # overhead base e size __slots__
    size = sys.getsizeof(obj)

    if isinstance(obj, (tuple, list, set)):
        print("LISTA")
        size += sum(get_nbytes(value, _visited) for value in obj)
    elif isinstance(obj, dict):
        # considero sia chiavi che valori nei dizionari
        size += sum(get_nbytes(key, _visited) + get_nbytes(value, _visited) for key, value in obj.items())
    #elif isinstance(obj, Sequential):
        #size += sum(get_nbytes(module, _visited) for module in obj)
    else:
        # allora si tratta di un Tensor, un Module (o qualcosa che eredita da lui)
        # o una BackwardFunction. Tutti e tre hanno sempre gli slots
        for attr_name in obj.__slots__:
            attr = getattr(obj, attr_name)
            print(f"{attr_name}, {type(attr)}")

            if isinstance(attr, nn.ModuleList):
                #size += sum(get_nbytes(module, _visited) for module in attr)
                size += get_nbytes(attr.modules)
            elif isinstance(attr, (Tensor, nn.Module)):
                size += get_nbytes(attr, _visited)
    return size