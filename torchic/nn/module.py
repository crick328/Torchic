from torchic.cuda_tensor import Tensor
from collections.abc import Generator
import warnings
import inspect



# Metaclass che forza l'uso di __slots__ e li estende automaticamente
# Definisce come istanziano le classi che ereditano da lei
class ForceSlots(type):
    '''
    `__slots__` are a powerful way to reduce an object's memory footprint and improve
    attributes access time. The downside is that their inheritance is weird.
    Child class inherits the slots, but they maintain their `__dict__` if
    you don't declare again the `__slots__` (which they are inherited, but
    "hidden" and not immediate to access).
    For example, if I define `class Linear(Module)` without re-declaring the slots,
    Linear would have a `__dict__` and I would lose all the advantages.
    
    This class fixes it.
    It forces the `__slots__` on the child by intercepting the creation of the
    instance and putting an empy tuple as slot, 
    '''
    # Aggiunge '_init_params' agli __slots__ esistenti, se presenti, senno' li crea
    def __new__(cls, name, bases, classdict):
        # prendo gli slots della classe che sto istanziando e aggiungo _init_params
        # NOTE: potenzialmente farei che questo rimane vuoto e poi Module
        # aggiunge _init_params
        #classdict['__slots__'] = ('_init_params',) + classdict.get('__slots__', ())
        #classdict['__slots__'] = classdict.get('__slots__', ())
        # non fa nulla se la chiave esiste gia', senno' crea e assegna tupla
        classdict.setdefault('__slots__', ())
        return super().__new__(cls, name, bases, classdict)


class Module(metaclass=ForceSlots):
    '''
    Base class of every `nn` component that has trainable `Tensor`s.
    This class is used to identify the type of object which the code
    interacts with and is useful for accessibility.
    The attributes of a `Module` can be anything, even another `Module`. 
    
    ForceSlots automatically creates an empty __slots__ on self and
    parent classes. It's a reminder to use __slots__ and not __dict__.
    '''
    # non sara' visibile nei child con un semplice print degli slots,
    # ma sara' presente
    __slots__ = ("_init_params",)

    def _get_all_slots(self) -> list[str]:
        '''
        Internal debug function used to print all the slots declared
        in self and all the ones inherited.
        '''
        slots = []
        for cls in self.__class__.__mro__:
            cls_slots = cls.__dict__.get('__slots__', ())

            #if isinstance(cls_slots, str):
                #cls_slots = (cls_slots,)
            slots.extend(cls_slots)
        return slots

    def parameters(self, trainable_only: bool=True, with_names: bool=False, tensor_only: bool=True, _layer_name: str="") -> Generator[Tensor] | Generator[str, Tensor]:
        '''
        Yields all trainable `Tensor`s by default. It iterates through all
        Modules recursively
        
        Args:
            trainable_only (bool): yield all tensor params if is False
            with_names (bool): it will return a tuple of (name, param) instead of just param.
            tensor_only (bool): if False, adds non-tensors attributes
            _layer_name (str): internal param used to correctly build the names' dependencies
        '''

        for name, param in self:
            # cosi' evito nomi che iniziano con il . tipo
            # ".layer0.weights" -> "layer0.weights"
            full_name = f"{_layer_name}.{name}" if _layer_name else name

            # Se il parametro è un tensor
            if isinstance(param, Tensor):
                if not trainable_only or param.requires_grad:
                    # NOTE: le parentesi della tupla sono fondamentali per non avere
                    # comportamenti errati!
                    yield param if not with_names else (full_name, param)
                    #yield param if not with_names else (f"{_layer_name}.{name}", param)

            # se il parametro e' un layer
            elif isinstance(param, Module):
                yield from param.parameters(
                    trainable_only, with_names, tensor_only,
                    _layer_name=full_name)
                #yield from param.parameters(trainable_only, with_names, tensor_only, _layer_name=f"{_layer_name}.{name}")

            # aggiungo anche i parametri diretti che non sono tensori
            # NOTE: se un attributo dovesse essere un dizionario/lista/tupla di
            # moduli o tensori, quei parametri NON vengono presi se
            # tensor_only e' False!
            elif not tensor_only:
                yield param if not with_names else (full_name, param)
                #yield param if not with_names else (f"{_layer_name}.{name}", param)

    def state_dict(self, layer_name: str="") -> dict:
        '''
        Returns the state of the trainable params.
        
        Example::

            >>> print(model.state_dict())
            {'linear0.weights': array([[ 0.09000251,  0.03145568, -0.7834164 ],
                            [-0.4419116 , -0.02768573, -1.3669962 ],
                            [ 0.36691672, -0.23904948, -0.5104246 ],
                            [ 0.1395965 ,  0.5443452 , -0.47324494]], dtype=float32),
            'linear0.bias': array([-0.8548351 , -0.39590812,  0.35631013], dtype=float32),
            'linear2.weights': array([[ 0.4408978 , -0.26182708],
                            [ 0.7175888 , -0.998319  ],
                            [ 0.79341125, -0.5995235 ]], dtype=float32),
            'linear2.bias': array([1.2450343 , 0.93363947], dtype=float32),
            'linear4.weights': array([[0.8089074 ], [0.26144603]], dtype=float32),
            'linear4.bias': array([0.04495028], dtype=float32)}
        '''

        state = {}
        for name, param in self.parameters(
            trainable_only=True, with_names=True,
            tensor_only=True, _layer_name=layer_name
        ):
            # aggiungo la coppia key-value al dizionario di stato
            state[name] = param.detach().clone().to("cpu")._data
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        '''
        Given a state dict, loads the state on self. Partially
        supports PyTorch's state dicts (becuase naming convetions
        are not exactly the same).

        Iterates through model's parameters with `.parameters()`
        having `with_names=True` so that they can be used as a key
        to read the respective data in the state dict.

        It is different from optim.Optimizer.load_state_dict(), which
        doesn't have a .parameters() and needs to reload all the
        attributes, while this one operates only on Tensors.
        
        As long as the **params' name and shape** on both the state
        dict and the model are the same, this function can work properly.
        '''

        # for PyTorch compatibilty
        # NOTE: In futuro, si puo' estendere: mi dai un dizionario di mapping
        # {PyTorch_name -> Torchic_name} ed io posso caricare tutto esattamente
        # in questo modo, usando il dict al posto di .replace()
        for key in state_dict.keys():
            if key.endswith("weight"):
                warnings.warn(
                    "Detected a .safetensors generated from a PyTorch model. " \
                    "Adapting weight -> weights."
                )
                state_dict = {
                    k.replace("weight", "weights"): v
                    for k, v in state_dict.items()
                }
                break
        
        only_dict1 = self.state_dict().keys() - state_dict.keys()
        only_dict2 = state_dict.keys() - self.state_dict().keys()
        assert only_dict1 == set(), f"Chiavi esclusive del modello in memoria: {only_dict1}"
        assert only_dict2 == set(), f"Chiavi esclusive dello state dict: {only_dict2}"

        for name, param in self.parameters(with_names=True):
            try:
                assert param._data.size == state_dict[name].size, f"model.{name}.size ({param._data.size}) != loaded {state_dict[name].size}"
                assert param._data.shape == state_dict[name].shape, f"model.{name}.shape ({param._data.shape}) != loaded {state_dict[name].shape}"
                assert param._data.dtype == state_dict[name].dtype, f"model.{name}.dtype ({param._data.dtype}) != loaded {state_dict[name].dtype}"

                # creo un tensore temporaneo per portare il np.ndarray sul device
                loaded = Tensor(state_dict[name], device=param.device, dtype=param.dtype)
                param.data = loaded.data
            except KeyError as e:
                print(
                    f"Parametro {name} non trovato all'interno dello state dict "
                    "letto da file. Forse era None nel modello originale."
                )
                continue
    
    def number_of_params(self, trainable_only: bool=True) -> int:
        n = 0
        for param in self.parameters(trainable_only):
            n += param.size()
        return n

    def to(self, *args) -> None:
        for param in self.parameters(trainable_only=False):
            param.to(*args, inplace=True)

    def train(self) -> None:
        self._set_training_mode(True)

    def eval(self) -> None:
        self._set_training_mode(False)

    # per attivare/disattivare layers come il dropout
    def _set_training_mode(self, flag: bool):
        # itero sugli attributi (slots) di self
        for name, elem in self:
            # se trovo un attributo che si chiama "training"
            # => non funzia se mi dimentico il nome giusto, mmh...
            if name == "training":
                setattr(self, name, flag)
            
            elif isinstance(elem, Module):
                elem._set_training_mode(flag)

    def get_config(self) -> dict:
        '''
        Returns a dict with:
        - "class": self.__class__.__name__
        - "args": list of basic types and/or (possibly nested) dicts
        - "kwargs": dict having values of basic types and/or
           (possibly nested) dicts
        
        It allows to rebuild the object using from_config().

        Example::

            >>> model = nn.Sequential(
                    nn.Linear(20, 10),
                    nn.ReLU(),
                    nn.Linear(10, 5),
                    nn.Softmax(0)
                )
            >>> config = model2.get_config()
            >>> json.dumps(config, indent=4))
            {
                "class": "Sequential",
                "args": [
                    {
                        "class": "Linear",
                        "args": [20, 10],
                        "kwargs": null
                    },
                    {
                        "class": "ReLU"
                    },
                    {
                        "class": "Linear",
                        "args": [10, 5],
                        "kwargs": null
                    },
                    {
                        "class": "Softmax",
                        "kwargs": {"dim": 0}
                    }
                ]
            }

        NOTE: if the object is simple, "args" or "kwargs" keys may be
        omitted, as seen with the ReLU in the example.
        This possibility is supported.
        '''
        args, kwargs = self._init_params

        if args:
            # per poter fare modifiche in-place
            args = list(args)

            for i, value in enumerate(args):
                # controllo la metaclasse
                if isinstance(value.__class__, ForceSlots):
                    args[i] = value.get_config()

        if kwargs:
            for key, value in kwargs.items():
                if isinstance(value.__class__, ForceSlots):
                    kwargs[key] = value.get_config()

        return {
            "class": self.__class__.__name__,
            "args": args,
            "kwargs": kwargs
        }


    # ==== __MAGIC__ FUNCTIONS ====

    def __new__(cls, *args, **kwargs):
        # salvo (solo) i parametri di init passati dall'utente
        # in pratica intercetta la creazione dell'oggetto
        # per salvare gli args
        instance = super().__new__(cls)
        '''if not args:
            args = None
        if not kwargs:
            kwargs = None
        instance._init_params = (args, kwargs)'''
        instance._init_params = (
            args or None,
            kwargs or None
        )
        return instance

    def __repr__(self):
        # Non esce ModuleList,ma il wrapper
        # divido tra args e kwargs
        args, kwargs = self._init_params
        # oggetto Signature contenente tutti i parametri degli init
        # con relativi valori di default (se ci sono)
        init_signature = inspect.signature(self.__init__)

        # Ricostruzione della rappresentazione
        param_strs = []

        if "args" in init_signature.parameters:
            assert len(init_signature.parameters.values()) == 1
            # ho ricevuto SOLO argomenti posizionali e
            # l'init non ha firma
            for arg in args:
                param_strs.append(f"{arg!r}")
        else:
            for i, (arg_name, default_value) in enumerate(init_signature.parameters.items()):
                # NOTE: !r nelle f-string e' un modo per chiedere la repr della
                # variabile nelle graffe

                # se e' un argomento posizionale
                if args and i < len(args):
                    param_strs.append(f"{arg_name}={args[i]!r}")

                # se e' un argomento passato con keyword
                elif kwargs and arg_name in kwargs:
                    param_strs.append(f"{arg_name}={kwargs[arg_name]!r}")
                    
                # allora e' un parametro che ha preso il valore di default
                else:
                    param_strs.append(f"{arg_name}={default_value.default!r}")
        
        formatted_params = ", ".join(param_strs)
        return f"nn.{self.__class__.__name__}({formatted_params})"

    def __call__(self, *args, **kwargs):
        raise NotImplementedError

    def __iter__(self):
        """Itera attraverso gli attributi definiti in __slots__."""
        
        if isinstance(self.__slots__, str):
            # ha un solo attributo, __slots__ e' una stringa
            yield self.__slots__, self.__getattribute__(self.__slots__)
        else:
            for attr_name in self.__slots__:
                yield attr_name, self.__getattribute__(attr_name)

    def __str__(self):
        '''
        Print d'esempio (uguale a PyTorch):

        Example::

            >>> print(model)
            Sequential(
                    (0): Linear(n_input=784, n_output=500, bias=True),
                    (1): ReLU(),
                    (2): Linear(n_input=500, n_output=250, bias=True),
                    (3): ReLU(),
                    (4): Linear(n_input=250, n_output=100, bias=True),
                    (5): ReLU(),
                    (6): Linear(n_input=100, n_output=10, bias=True),
                    (7): Softmax(dim=0),
            )
        '''
        # non posso chiamare __str__ ricorsivamente perche'
        # non posso modificare la firma per passare elem e depth

        output = f"{self.__class__.__name__}(\n"
        for name, layer in self:
            output += f"  ({name}): " + Module._build_fstring(layer, 2)
        return output + ")"
    
    @staticmethod
    def _build_fstring(elem, depth: int):
        # incolonno bene
        tab = "  "
        tabs = tab * depth

        if isinstance(elem, ModuleList):
            output = f"{elem.__class__.__name__}(\n"

            # se ModuleList contiene layer tutti uguali
            if len(set(repr(module) for name, module in elem)) == 1:
                output += (
                    f"{tabs}(0-{len(elem) - 1}): {len(elem)} x "
                    + Module._build_fstring(elem[0], depth + 1)
                    )
            else:
                for i, module in enumerate(elem):
                    output += (
                        f"{tabs}({i}): "
                        + Module._build_fstring(module, depth + 1)
                        )
            return output + f"{tab * (depth - 1)})\n"
        
        elif isinstance(elem, Module):
            # se il Module non ha altri Module come attributi
            if all(not isinstance(param, Module) for _, param in elem):
                return f"{repr(elem)}\n"
            else:
                output = f"{elem.__class__.__name__}(\n"

                for name, param in elem:
                    if isinstance(param, Module):
                        output += (
                            f"{tabs}({name}): "
                            + Module._build_fstring(param, depth + 1)
                            )
                return output + f"{tab * (depth - 1)})\n"
        else:
            # e' una act funct
            return f"{elem.__class__.__name__}()\n"



class ModuleList(Module):
    __slots__ = ("modules",)

    def __init__(self, *args: list[Module] | tuple[Module]) -> None:
        self.modules = list(*args)

    def __iter__(self):
        for i in range(0, len(self.modules)):
            yield f"{i}", self.modules[i]

    def get_config(self) -> dict:
        config = {"class": self.__class__.__name__}
        config["args"] = []

        for module in self.modules:
            config["args"].append(module.get_config())
        return config

    def __call__(self, x) -> Tensor:
        # al momento non supporta i multi-input
        for module in self.modules:
            x = module(x)
        return x
    
    def __len__(self) -> int:
        return len(self.modules)
    
    def __getitem__(self, index: int|slice) -> Module:
        return self.modules[index]