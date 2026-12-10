from safetensors import safe_open
from safetensors import numpy as safetensors_np
from collections.abc import Generator
from torchic import nn, optim
import json

# NOTE: non funziona come PyTorch. Li puoi dare un solo dict del tipo:
# checkpoint = {
#   "epoch": 10,
#   "model_state_dict": model.state_dict(),
#   "optimizer_state_dict": optim.state_dict()
# }
# e lui serializza tutto, MA... E' possibile perche' lo fa su
# piu' livelli. Il mio dict invece deve essere piatto.
# Potrei tornare a fare "model.p1" e "optim.p1", ma anche no...
# In compenso, la mia logica crea da sola gli oggetti, mentre
# in PyTorch prima te li devi ricreare tu e dopo ricarichi
# lo stato interno facendo load_state_dict(model, filename).
# In certi casi sarebbe piu' comodo avere un file unico, ma e'
# altrettanto vero il contrario (banalmente vuoi tenerti solo
# il modello per l'inference), percio' al momento va benissimo cosi'.
# 
# Sarebbe piu' interessante l'idea di non appoggiarsi piu' alla 
# repr e mettere tutto dentro lo state_dict, ma a quel punto 
# Sequential non funzionerebbe piu' e dovrei comunque tenere in
# vita altre funzioni che ora fanno la stessa cosa ma con la repr
# (fatto)
#
# https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html


# ==== Safetensors functions ====

def load_safetensors(filename, load_metadata=False) -> dict[str]:
    '''
    Function used to read the serialized state dict
    from .safetensors files.
    '''
    if not filename.endswith(".safetensors"):
            raise ValueError(
                "Expected a filename ending with .safetensors, "
                f"received '{filename}' instead."
            )
    
    result = {"metadata":{}} if load_metadata else {}

    with safe_open(filename, framework="np") as f:
        for key in f.keys():
            result[key] = f.get_tensor(key)

        if load_metadata:
            for k, v in f.metadata().items():
                result["metadata"][k] = v
    return result

def preview_safetensor(filename: str) -> None:
    '''
    Given a safetensor file, safely shows its content.
    Args:
        filename (str): filename of model, extension included.

    Example::

        >>> preview_safetensor("model.safetensors")
        Tensors         Shape           Precision
        linear0.bias    (10,)           float32
        linear0.weights (10, 10)        float32
        linear2.bias    (20,)           float32
        linear2.weights (10, 20)        float32
    '''
    print("{: <15} {: <15} {: <15}".format("Tensors", "Shape", "Precision"))

    with safe_open(filename, framework="np") as f:
        for key in f.keys():
            print("{: <15} {: <15} {: <15}".format(str(key), str(f.get_tensor(key).shape), str(f.get_tensor(key).dtype)))


# ==== Save functions ====

def save(obj: nn.Module | optim.Optimizer, filename: str="checkpoint", epoch: int=None, additional_info: dict=None) -> None:
    '''
    Serializes the `.state_dict()` (which has to be **flat** and **has to contain
    only `np.ndarray`s**) into raw bytes in a `.safetensors` file format
    (with `safetensors.numpy.save_file()`).
    The `.get_config()` is stored as metadata, which has to be a string.
    The created file contains all the necessary data to reload
    the given object (model or optimizer).

    Args:
        - obj (nn.Module | optim.Optimizer): model or optim to save
        - filename (str): name of the files. it will be
          saved as `{filename}.safetensors`
        - epoch (int): number of epochs done by the object. Will be saved as
          metadata
        - additional_info (dict): bonus data that will be saved in metadata.
          It can only be a flattened `{str: str}` dictionary, so you may
          need to call `json.dumps(additional_info)`
    '''
    metadata = {"config": json.dumps(obj.get_config())}
    if epoch:
        metadata["epoch"] = str(epoch)
    if additional_info:
        # faccio un "extend" del dict dato sui metadati
        metadata |= additional_info

    safetensors_np.save_file(
        obj.state_dict(),
        f"{filename}.safetensors", 
        metadata=metadata
    )


# ===== Load Functions =====

# secondo me questo deve stare qua. Il get_config() fa parte di Module,
# ma e' una funzione che chiede una rappresentazione dell'oggetto, un po'
# come Module. Avrebbe poco senso renderlo un metodo della classe stessa,
# anche perche' e' universale per qualsiasi tipo di config
def from_config(config: dict, params_for_optim: Generator=None) -> nn.Module|nn.ActivationFunction|optim.Optimizer:
    '''
    Creates an instance of the object represented in the given config file
    "config" is a dict having
    - str of class name
    - list of args, which can be dict or simple types
    - dict of kwargs, which values can be dicts
    Some simple objects, such as ActivationFunctions, may not have
    a "args" key in their config
    '''
    obj_class = None
    for submodule in (nn, optim):
        if hasattr(submodule, config['class']):
            obj_class = getattr(submodule, config['class'])
    
    if not obj_class:
        raise ValueError(
            f"{config['class']} not found in torchic.nn"
            " (hai dimenticato di importarlo dentro l'init di nn)"
        )

    args = []
    kwargs = {}
    if issubclass(obj_class, optim.Optimizer):
        if params_for_optim is None:
            raise RuntimeError(
                "Se vuoi ricaricare un optimizer usando load(), devi" \
                "anche passare il .parameters()"
            )
        args.append(params_for_optim)

    if "args" in config.keys() and config["args"]:
        for arg in config["args"]:
            # se e' a sua volta un oggetto
            if isinstance(arg, dict):
                # lo istanzio
                arg = from_config(arg)
            args.append(arg)

    if "kwargs" in config.keys() and config["kwargs"]:
        for key, value in config["kwargs"].items():
            if isinstance(value, dict):
                value = from_config(value)
            kwargs[key] = value
    
    return obj_class(*args, **kwargs)


def load(filename: str="checkpoint", params_for_optim: Generator=None) -> nn.Module|optim.Optimizer:
    '''
    Load an object from a .safetensors' file using the config
    contained in the metadata (serialized json, visible directly
    opening the file by hand) and loading the statedict.
    Lazy load allows to read it without loading all the tensors
    contained in the file.

    Args:
        - filename (str): 
        - params_for_optim (Generator): parameters returned with .parameters(). Should
          be passed if the object to be loaded is an Optimizer in order to
          connect it to the model

    NOTE: the object will be loaded on the default device
    '''

    state_dict = load_safetensors(f"{filename}.safetensors")
    with safe_open(f"{filename}.safetensors", framework="np") as f:
        config = json.loads(f.metadata()["config"])

    obj = from_config(config, params_for_optim)
    obj.load_state_dict(state_dict)
    return obj

# ad cazzum
def get_epoch(filename: str="checkpoint") -> int:
    with safe_open(f"{filename}.safetensors", framework="np") as f:
        metadata = json.loads(f.metadata())

    if "epoch" in metadata.keys():
        return metadata["epoch"]
    return 0