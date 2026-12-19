from torchic.settings import CUPY_AVAILABLE, get_default_device
from torchic.amp.wrappers import wrapper_single_param, wrapper_double_param, wrapper_act_funct, wrapper_loss_funct, generic_wrapper
from torchic.amp.amp_stability import blacklist, whitelist, to_lower_precision
import operator
import inspect
import sys

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from torchic.cuda_tensor import Tensor

# Automatic Mixed Precision (AMP)
# autocast to float16 with cupy in order to use Tensor Cores

# Llama 3.1 e' stato trainato con float32 per tutta la backward...


# per standard, le classi context manager vanno scritte minuscole
class autocast:
    '''
    EEEE
    '''
    def __init__(self):
        self.original_functions = {}

    def __enter__(self):
        if not CUPY_AVAILABLE:
            raise RuntimeError(
                "Unable to use autocast without CUDA because fp16"
                "operations on CPU are not convenient in Numpy"
            )

        if get_default_device() != "cuda":
            raise RuntimeError(
                "You have to use device='cuda' in order to use AMP"
            )

        # qui faccio partire il wrap delle funzioni. Senza di questo non
        # va nulla a prescindere dalle classificazioni fatte dalle altre parti.
        self._set_autocast_wrappers(blacklist, -1)
        # per ora in whitelist ho anche funzioni con score=0 (incerto)
        self._set_autocast_wrappers(whitelist, 1)
        self._set_autocast_wrappers(to_lower_precision, 2)

    def __exit__(self, exc_type, exc_val, exc_tb):
        # ripristino i metodi originali
        for module in self.original_functions.keys():
            for name, func in self.original_functions[module].items():
                setattr(module, name, func)

    # mi sa che questo approccio genera troppo CPU overhead...
    # Dovrei evitare di modificare le funzioni originali e "semplicemente"
    # reinderizzare la chiamata (anche semplicemente ad una copia della
    # funzione ma wrappata) che pero' persiste in memoria
    def _set_autocast_wrappers(self, category: set[str], safeness: int):
        '''
        Args:
            - category (set): collections 
        La safeness viene passata direttamente ai caster dei singoli wrappers
        '''
        # ricevo una lista di stringhe "path.function_name". Raggiungo
        # il loro contenitore (classe o submodulo), prendo la funzione,
        # la salvo e la sostituisco con la versione wrappata

        for submodule_path, funct_qualname in category:
            # prendo il module
            submodule = sys.modules[submodule_path] 

            if "." in funct_qualname:
                # e' un metodo di una classe, quindi devo prenderne il nome
                class_name, funct_name = funct_qualname.rsplit(".", maxsplit=1)
            
                # navigo il module per arrivare alla classe
                # e' equivalente al ciclo di getattr, ma in C
                #     operator.attrgetter(parent_path)(modulo)
                container = operator.attrgetter(class_name)(submodule)
            else:
                # e' una funzione di un modulo, non appartiene a nessun oggetto
                # NOTE: anche qua da capire
                container = submodule
                funct_name = funct_qualname

            funct = getattr(container, funct_name)

            # salvo la funzione originale in modo da poterla
            # ripristinare una volta uscito dal context
            if container not in self.original_functions.keys():
                self.original_functions[container] = {}
            self.original_functions[container][funct_name] = funct

            # se una funzione e' in graylist non la wrappo nemmeno

            # problema: parametro self. Certe volte non va contato (serve
            # solo per passare la classe, come nelle ActFunct), altre volte
            # e' invece un tensore che fa parte dell'operazione (come
            # accade in Tensor.__add__(self, other) per es.).
            # La discriminante che me lo fa capire e' se il metodo
            # e' la call di classe o un'altra funzione
            num_params = len(inspect.signature(funct).parameters)
            if funct_name.endswith("__call__"):
                # e' la call di una classe, quindi ActivationFunction,
                # Linear (al momento non presenti) o una LossFunction
                match num_params-1:
                    case 1:
                        wrapper = wrapper_act_funct(funct, safeness)
                    case 2:
                        wrapper = wrapper_loss_funct(funct, safeness)
            else:
                match num_params:
                    case 1:
                        wrapper = wrapper_single_param(funct, safeness)
                    case 2:
                        wrapper = wrapper_double_param(funct, safeness)
                    case _:
                        wrapper = generic_wrapper(funct, safeness)

            setattr(container, funct_name, wrapper)
            # da qui hai il modulo e la str dell'attributo per fare
            # getattr, fare il backup, wrappi e sovrascrivi. Metti
            # questi dati in una cache della classe magari, dipende da
            # quanto pesa