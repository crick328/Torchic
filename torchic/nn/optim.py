from torchic.cuda_tensor import Tensor
from torchic.tools.helpers import zeros_like, ones
from collections.abc import Generator
from torchic.amp import wrappers
import inspect
# se importi come from torchic import uint8 ti da' import circolare giustamente
from torchic.dtypes import float32, int8, uint8 
from torchic.settings import CUPY_AVAILABLE
if CUPY_AVAILABLE:
    import cupy as cp


# Ma... Non la sto usando! Che cazz... Allora implementala, vedi cosa
# stampa Adam e poi vedi se vale la pena gestire la repr (ma puoi anche non
# farlo a breve, sticazzi)
# Ma perche' volevo pulire amp_cache? A quanto pare pensavo di farlo,
# invece no. Eppure funziona tutto...? O no?
# non mi convince, potrebbe solo condividere zero_grad
class Optimizer:
    def step(self, *args, **kwargs):
        raise NotImplementedError

    def zero_grad(self, set_to_none=True) -> None:
        #if CUPY_AVAILABLE:
            #cp.cuda.runtime.deviceSynchronize()
        wrappers.amp_cache = {}
        
        for param in self.parameters:
            param._grad = None if set_to_none else param._device.zeros(param._grad.shape, param.data.dtype)

    # NOTE: preoccupati SOLO di rendere leggibile ed ordinato il save_load
    # (magari partendo da un nuovo file)

    # al momento non viene usata, d'altronde gli optimizer NON
    # usano __repr__() per essere ricreati in memoria durante il load...
    # Perche'? Tanto questa stringa e' gia' posta per non stampare params...
    # Si, pero' ci sono dentro anche m, v e compagnia...
    # Semplicemente, se devi prendere in input un array, o peggio una lista
    # di array, sei obbligato a caricare come ora. I modelli non prendono
    # mai array in input alla creazione (per ora) e per loro e' necessaria
    # la repr perche', come arg, Sequential pu' prendere direttamente layers,
    # che a loro volta richiedono params...
    # Non sono gli Optimizers ad avere l'approccio speciale, ma Sequential
    # E poi capiamoci, e' piu' comodo il caricamento dei modelli perche'
    # c'e' separazione dei ruoli: al stringa ricrea, lo state_dict carica
    # i pesi
    def __repr__(self):
        # aspe... ma tu non dovresti iterare sugli slots, ma sugli args
        # della firma dell'init! Eh, ma non saprei quali sono i param
        # originali... Dovrei prendere i nomi dalla signature
        # e leggere i valori dall'oggetto
        param_info = ''
        
        for attr_name in self.__slots__:
            # non salvo i parametri, ma memorizzo tutti gli altri attributi
            if not attr_name.startswith("param"):
                param_info += f"{attr_name}={self.__getattribute__(attr_name)}, "

        return f"{self.__class__.__name__}({param_info[:-2]})"

    def state_dict(self):
        '''
        Returns the state of the object as a (serializable) dictionary which
        contains key-value pairs representing the attributes of the optimizer.

        Keys are formatted as:
        - "`category`.`attr_name`" for simple attributes (e.g., `str`, `int`, or `float`);
        - "`category`.`attr_name`<`i`>" for complex
        attributes (`list` of `Tensor`s). `i` is an integer which represent the
        original position of the data in the list.

        `category` can be `"arg"`, which means that it is a value that
        can be passed as argument when creating an istance, or `"state"`,
        meaning that it's an internal variable of the optimizer. 

        Returns
        -------
        dict
            A dictionary where:
            - Keys are strings in the format described above.
            - Values are scalars (e.g., `str`, `int`, `float`) or `np.ndarray`.

        Examples
        --------
        >>> adam.state_dict()
        {
            'arg.lr': 0.001,
            'arg.beta1': 0.9,
            'arg.beta2': 0.999,
            'arg.eps': 1e-08,
            'state.iteration': 1,
            'state.m<0>': array(..., , dtype=float32),
            'state.m<1>': array(..., , dtype=float32),
            ...
            'state.m<87>': array(..., , dtype=float32),
            'state.v<0>': array(..., , dtype=float32),
            'state.v<1>': array(..., , dtype=float32),
            ...
            'state.v<87>': array(..., , dtype=float32)
        }
        '''
        state_dict = {}
        init_args = inspect.signature(self.__init__).parameters.keys()

        for attr in self.__slots__:
            # i parmetri del modello gli riprendero' dalla rete in memoria,
            # quindi non gli salvo
            if attr == "params":
                continue

            value = self.__getattribute__(attr)
            # se e' un parametro dell'__init__
            if attr in init_args:
                state_dict[f"arg.{attr}"] = value
            else:
                # se l'attributo e' una lista e contiene solo tensori
                if type(value) == list and all(item.__class__ == Tensor for item in value):
                    # per ogni elemento della lista
                    for i in range(0, len(value)):
                        # porto in sicurezza il tensore su cpu e lo memorizzo
                        state_dict[f"state.{attr}<{i}>"] = value[i].detach().clone().to('cpu').data
                else:
                    # e' un attributo interno che non e' una lista di tensors
                    state_dict[f"state.{attr}"] = value
        return state_dict



class SGD:
    __slots__ = ("parameters", "lr")

    def __init__(self, trainable_params: Generator[Tensor], lr=1e-3, momentum=0):
        # NOTA: questo funziona perché i miei oggetti sono incapsulati
        # all'interno di un oggetto mutabile (lista)
        # necessario se yieldo
        self.parameters = list(trainable_params)
        self.lr = Tensor(lr).data
        
    def zero_grad(self, set_to_none=True):
        for param in self.parameters:
            #param._grad = None if set_to_none else param._device.zeros(param._grad.shape, param.data.dtype)
            param._grad = None if set_to_none else param._device.zeros_like(param._grad)

    def step(self): 
        for param in self.parameters:
            param.data -= self.lr*param._grad
    # NOTA: dentro questa classe credo che sei libero di usare i return!


# Adaptive Moment Estimation
class AdamV3:
    __slots__ = ("params", "lr", "beta1", "beta2", "eps", "iteration", "m", "v")
    # se vuoi capire come funziona devi prima vederti RMSPropr e Momentum

    # credo sia meglio tenere i suoi params su tensor per evitare problemi con cupy
    # (non sembra fare differenze per semplici scalari... Boh, prob e' o piccolo)
    def __init__(self, params: Generator[Tensor], lr: float=0.001, beta1: float=0.9, beta2: float=0.999, eps: float=1e-8, _iteration: int=None, _m: list=None, _v: list=None) -> None:
        '''
        Parameters:
            lr: stepsize
            beta1, beta2: exponential decay rates for the momentum estimates
        '''
        # lista di [param, m, v] e invece m e v sono vettori con stessa shape
        # forse sarebbe meglio creare tre array separati ed iterarli con zip...
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        # n_esimo aggiornamento (t)
        # NOTE: OCCHIO che i Tensor che ricevono un np.array diventano tensori
        # su cpu a prescindere dai global settings! (ED E' GIUSTO COSI')
        self.iteration = 1 if _iteration is None else _iteration
        self.m = [Tensor(p._device.zeros(p.data.shape)) for p in self.params] if _m is None else _m
        self.v = [Tensor(p._device.zeros(p.data.shape)) for p in self.params] if _v is None else _v

    
    def zero_grad(self, set_to_none=True):
        for param in self.params:
            param._grad = None if set_to_none else param._device.zeros(param._grad.shape, param.data.dtype)


    def step(self):
        # precalcolo i termini fuori dal loop anziche' ad ogni iteraz.
        sub_beta1 = 1 - self.beta1
        sub_beta2 = 1 - self.beta2

        # NOTE: meglio fare device.power()?
        beta1_t = 1 - self.beta1**self.iteration
        beta2_t = 1 - self.beta2**self.iteration

        for param, m, v in zip(self.params, self.m, self.v):
            # update biased first moment estimate (m)
            m.data *= self.beta1
            m.data += sub_beta1 * param._grad

            # update biased second moment estimate (v)
            v.data *= self.beta2
            v.data += sub_beta2 * param._device.square(param._grad)

            # compute bias-corrected first and second moments
            m_hat = m.data / beta1_t
            v_hat = v.data / beta2_t

            #param.data -= self.lr * (m.data / beta1_t) / (v._device.sqrt(v.data / beta2_t) + self.eps)
            param.data -= self.lr * m_hat / (v._device.sqrt(v_hat) + self.eps)
        self.iteration += 1

    # metodo chiamato per save(). Non uso repr() come per il modello
    # perche' in input ha bisogno dei parametri del nuovo modello
    def state_dict(self):
        '''
        Returns the state of the object as a (serializable) dictionary which
        contains key-value pairs representing the attributes of the optimizer.

        Keys are formatted as:
        - "`category`.`attr_name`" for simple attributes (e.g., `str`, `int`, or `float`);
        - "`category`.`attr_name`<`i`>" for complex
        attributes (`list` of `Tensor`s). `i` is an integer which represent the
        original position of the data in the list.

        `category` can be `"arg"`, which means that it is a value that
        can be passed as argument when creating an istance, or `"state"`,
        meaning that it's an internal variable of the optimizer. 

        Returns
        -------
        dict
            A dictionary where:
            - Keys are strings in the format described above.
            - Values are scalars (e.g., `str`, `int`, `float`) or `np.ndarray`.

        Examples
        --------
        >>> adam.state_dict()
        {
            'arg.lr': 0.001,
            'arg.beta1': 0.9,
            'arg.beta2': 0.999,
            'arg.eps': 1e-08,
            'state.iteration': 1,
            'state.m<0>': array(..., , dtype=float32),
            'state.m<1>': array(..., , dtype=float32),
            ...
            'state.m<87>': array(..., , dtype=float32),
            'state.v<0>': array(..., , dtype=float32),
            'state.v<1>': array(..., , dtype=float32),
            ...
            'state.v<87>': array(..., , dtype=float32)
        }
        '''
        state_dict = {}
        init_args = inspect.signature(self.__init__).parameters.keys()

        for attr in self.__slots__:
            # i parmetri del modello gli riprendero' dalla rete in memoria
            if attr == "params":
                continue

            value = self.__getattribute__(attr)
            # se e' un parametro dell'__init__
            if attr in init_args:
                state_dict[f"arg.{attr}"] = value
            else:
                # se l'attributo e' una lista e contiene solo tensori
                if type(value) == list and all(item.__class__ == Tensor for item in value):
                    # per ogni elemento della lista
                    for i in range(0, len(value)):
                        # porto in sicurezza il tensore su cpu e lo memorizzo
                        state_dict[f"state.{attr}<{i}>"] = value[i].detach().clone().to('cpu').data
                else:
                    # e' un attributo interno che non e' una lista di tensors
                    state_dict[f"state.{attr}"] = value
        return state_dict
    

import numpy as np

# Adaptive Moment Estimation
class AdamV4:
    __slots__ = ("params", "lr", "beta1", "beta2", "eps", "iteration", "m", "v")
    # se vuoi capire come funziona devi prima vederti RMSPropr e Momentum

    # credo sia meglio tenere i suoi params su tensor per evitare problemi con cupy
    # (non sembra fare differenze per semplici scalari... Boh, prob e' o piccolo)
    def __init__(self, params: Generator[Tensor], lr: float=0.001, beta1: float=0.9, beta2: float=0.999, eps: float=1e-8, _iteration: int=None, _m: list=None, _v: list=None) -> None:
        '''
        Parameters:
            lr: stepsize
            beta1, beta2: exponential decay rates for the momentum estimates
        '''
        # lista di [param, m, v] e invece m e v sono vettori con stessa shape
        # forse sarebbe meglio creare tre array separati ed iterarli con zip...
        self.params = list(params)
        self.lr = Tensor(lr).data
        self.beta1 = Tensor(beta1).data#, dtype=float16).data
        self.beta2 = Tensor(beta2).data#, dtype=float16).data
        self.eps = Tensor(eps).data

        # n_esimo aggiornamento (t)
        # NOTE: OCCHIO che i Tensor che ricevono un np.array diventano tensori
        # su cpu a prescindere dai global settings! (ED E' GIUSTO COSI')
        self.iteration = 1 if _iteration is None else _iteration
        self.m = [zeros_like(p).data for p in self.params] if _m is None else _m
        self.v = [zeros_like(p).data for p in self.params] if _v is None else _v

    
    def zero_grad(self, set_to_none=True):
        for param in self.params:
            param._grad = None if set_to_none else param._device.zeros(param._grad.shape, param.data.dtype)


    def step(self):
        # precalcolo i termini fuori dal loop anziche' ad ogni iteraz.
        sub_beta1 = 1 - self.beta1
        sub_beta2 = 1 - self.beta2

        # NOTE: meglio fare device.power()?
        beta1_t = 1 - self.beta1.__pow__(self.iteration)
        beta2_t = 1 - self.beta2.__pow__(self.iteration)

        for param, m, v in zip(self.params, self.m, self.v):
            # update biased first moment estimate (m)
            m *= self.beta1
            m += sub_beta1 * param._grad

            # update biased second moment estimate (v)
            v *= self.beta2
            v += sub_beta2 * param._device.square(param._grad)

            # compute bias-corrected first and second moments
            m_hat = m / beta1_t
            v_hat = v / beta2_t

            assert m_hat.dtype == float32
            assert v_hat.dtype == float32
            assert self.eps.dtype == float32

            #param.data -= self.lr * (m.data / beta1_t) / (v._device.sqrt(v.data / beta2_t) + self.eps)
            param.data -= self.lr * m_hat / (v_hat**0.5 + self.eps) #+1e-4)
        self.iteration += 1

    # metodo chiamato per save(). Non uso repr() come per il modello
    # perche' in input ha bisogno dei parametri del nuovo modello
    def state_dict(self):
        '''
        Returns the state of the object as a (serializable) dictionary which
        contains key-value pairs representing the attributes of the optimizer.

        Keys are formatted as:
        - "`category`.`attr_name`" for simple attributes (e.g., `str`, `int`, or `float`);
        - "`category`.`attr_name`<`i`>" for complex
        attributes (`list` of `Tensor`s). `i` is an integer which represent the
        original position of the data in the list.

        `category` can be `"arg"`, which means that it is a value that
        can be passed as argument when creating an istance, or `"state"`,
        meaning that it's an internal variable of the optimizer. 

        Returns
        -------
        dict
            A dictionary where:
            - Keys are strings in the format described above.
            - Values are scalars (e.g., `str`, `int`, `float`) or `np.ndarray`.

        Examples
        --------
        >>> adam.state_dict()
        {
            'arg.lr': 0.001,
            'arg.beta1': 0.9,
            'arg.beta2': 0.999,
            'arg.eps': 1e-08,
            'state.iteration': 1,
            'state.m<0>': array(..., , dtype=float32),
            'state.m<1>': array(..., , dtype=float32),
            ...
            'state.m<87>': array(..., , dtype=float32),
            'state.v<0>': array(..., , dtype=float32),
            'state.v<1>': array(..., , dtype=float32),
            ...
            'state.v<87>': array(..., , dtype=float32)
        }
        '''
        state_dict = {}
        init_args = inspect.signature(self.__init__).parameters.keys()

        for attr in self.__slots__:
            # i parmetri del modello gli riprendero' dalla rete in memoria
            if attr == "params":
                continue

            value = self.__getattribute__(attr)
            # se e' un parametro dell'__init__
            if attr in init_args:
                state_dict[f"arg.{attr}"] = value
            else:
                # se l'attributo e' una lista e contiene solo tensori
                if type(value) == list and all(item.__class__ == Tensor for item in value):
                    # per ogni elemento della lista
                    for i in range(0, len(value)):
                        # porto in sicurezza il tensore su cpu e lo memorizzo
                        state_dict[f"state.{attr}<{i}>"] = value[i].detach().clone().to('cpu').data
                else:
                    # e' un attributo interno che non e' una lista di tensors
                    state_dict[f"state.{attr}"] = value
        return state_dict



# Adaptive Moment Estimation
class AdamV5(Optimizer):
    __slots__ = ("params", "lr", "beta1", "beta2", "eps", "iteration", "m", "v")
    # se vuoi capire bene come funziona devi prima vederti RMSPropr e Momentum

    def __init__(self, params: Generator[Tensor], lr: float=0.001, beta1: float=0.9, beta2: float=0.999, eps: float=1e-8, _iteration: int=None, _m: list=None, _v: list=None) -> None:
        '''
        Parameters:
            lr: stepsize
            beta1, beta2: exponential decay rates for the momentum estimates
        '''
        self.params = list(params)
        # non ho bisogno di fare Tensor(lr).data perche' gli scalari
        # vengono passati come arg del kernel
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        # n_esimo aggiornamento (t)
        # NOTE: OCCHIO che i Tensor che ricevono un np.array diventano tensori
        # su cpu a prescindere dai global settings! (ED E' GIUSTO COSI')
        self.iteration = 1 if _iteration is None else _iteration
        self.m = [zeros_like(p) for p in self.params] if _m is None else _m
        self.v = [zeros_like(p) for p in self.params] if _v is None else _v

    
    def zero_grad(self, set_to_none=True):
        for param in self.params:
            param._grad = None if set_to_none else param._device.zeros(param._grad.shape, param.data.dtype)

    # funzioni introdotte per Adam8bit, cosi' posso ereditare
    def _load_moments(self, i):
        return self.m[i].data, self.v[i].data

    def _store_moments(self, i, m, v):
        self.m[i].data = m
        self.v[i].data = v

    def step(self):
        # precalcolo i termini fuori dal loop anziche' ad ogni iteraz.
        sub_beta1 = 1 - self.beta1
        sub_beta2 = 1 - self.beta2

        # NOTE: meglio fare device.power()?
        beta1_t = 1 - self.beta1.__pow__(self.iteration)
        beta2_t = 1 - self.beta2.__pow__(self.iteration)

        for i, param in enumerate(self.params):
            # prendo m e v di ciascun tensore del modello
            # (non singoli pesi)
            m, v = self._load_moments(i)

            # update biased first moment estimate (m)
            m *= self.beta1
            m += sub_beta1 * param._grad

            # update biased second moment estimate (v)
            v *= self.beta2
            v += sub_beta2 * param._device.square(param._grad)

            # compute bias-corrected first and second moments
            m_hat = m / beta1_t
            v_hat = v / beta2_t

            #assert m_hat.dtype == float32
            #assert v_hat.dtype == float32
            #assert self.eps.dtype == float32

            param.data -= self.lr * m_hat / (v_hat**0.5 + self.eps)

            # Store updated optimizer states
            self._store_moments(i, m, v)
        self.iteration += 1


    # NOTE: questo state_dict conviene spostarlo in Optimizer,
    # tanto e' codice universale. In questo modo accentri la logica
    # e puoi spiegare bene che ruolo ha nel load/save (che andrebbe
    # messo in ordine).
    # Di anche che Module e Sequential usano lo stesso codice perf
    # state_dict, qua invece no perche' hai args, stati interni e 
    # devi ignorare .params(). Non so se si puo' migliorare
    # facendo uso di repr() per creare il default

    # metodo chiamato per save(). Per salvare gli optimizers
    # non uso repr (che invece solitamente uso per crearel'oggetto
    # e poi sovrascrivere i dati con quelli presenti in state_dict)
    # perche' mi serve avere gia' il model.params() del modello
    # quando faccio l'istanza. Per questo motivo, per gli optims
    # salvo solo lo state dict e il nome della loro classe



class Adam8bit(AdamV5):
    '''
    Versione che dedica solo 8 bit per le rappresentazioni dei coefficienti
    `m` e `v`. Cio' e' possibile grazie a dei parametri di scala, memorizzati
    in `float32`, che ridimensionano i valori in un range rappresentabile
    su 8 bit.
    
    Il processo di scala e de-scala e' chiamato quantizzazione e consiste
    nel dividere per i coefficienti e arrotondare:

        q  = round(x/s)
        x' = q*s
    
    Dove x e' un sottoblocco (`block_size`) del tensore m[i] (o v[i]).
    I coefficienti di scala `m_scales` e `v_scales`, pur essendo in float32,
    sono molto pochi per via della quantizzazione a blocchi
    (len(scales[i]) << len(m[i])), al punto da essere o piccolo e portare
    ad un risparmio di memoria dell'optimizer del 75%.

    Questi coefficienti si possono calcolare in vario modo. Ho optato per un semplice
    s = abs(max( m[block] )) /127 
    per `m`, quindi una semplice normalizzazione, e
    s = max( v[block] ) /255
    che e' la stessa cosa, ma per il suo range rappresentativo, cioe'
    [-127, 127] e [0, 255].
    In entrambi i casi, segue l'operazione di quantizzazione
    round(x[block] / s)
    seguita da un clip per far rientrare eventuali valori che andrebbero in overflow
    '''
    
    __slots__ = ("params", "lr", "beta1", "beta2", "eps", "iteration", "m", "v",
                 "m_scales", "v_scales", "block_size")

    
    def __init__(
            self, params: Generator[Tensor], lr: float=0.001, beta1: float=0.9,
            beta2: float=0.999, eps: float=1e-8, _iteration: int=None,
            _m: list=None, _v: list=None, block_size: int=4096,
            _m_scales: list = None, _v_scales: list = None) -> None:
        '''
        Parameters:
            lr: stepsize
            beta1, beta2: exponential decay rates for the momentum estimates
        '''
        # forse non mi conviene chiamare il vecchio init...
        super().__init__(params, lr, beta1, beta2, eps, _iteration, _m, _v)
        # casto subito m e v rispettivamente in int8 e uint8
        # m e v hanno la stessa lunghezza
        for i in range(0, len(self.m)):
            # m puo' assumere valori negativi -> signed
            self.m[i] = self.m[i].astype(int8)
            # v e' al quadrato -> solo positivi, unsigned
            self.v[i] = self.v[i].astype(uint8)

        self.block_size = block_size
        self.m_scales = [ones(
                ( (p.data.size + block_size - 1) // block_size, ),
                dtype=float32).data for p in self.params
            ] if _m_scales is None else _m_scales

        self.v_scales = [ones(
                ( (p.data.size + block_size - 1) // block_size, ),
                dtype=float32).data for p in self.params
            ] if _v_scales is None else _v_scales

    # sovrascrivo i metodi di Adam
    def _load_moments(self, i):
        device = self.params[i]._device

        m = self.dequantize_blockwise(
            self.m[i],
            self.m_scales[i],
            device,
            self.block_size
        )
        v = self.dequantize_blockwise(
            self.v[i],
            self.v_scales[i],
            device,
            self.block_size
        )
        # second moment are stored as sqrt(v) for better quantization stability
        v *= v
        return m, v

    def _store_moments(self, i, m, v):
        device = self.params[i]._device

        self.m[i], self.m_scales[i] = self.quantize_blockwise(
            m, device, self.block_size, signed=True
        )

        # prima di quantizzarla, me le metto sotto radice in modo
        # che la quantizzazione abbia possa essere gestita meglio.
        # Salvero' quindi sqrt(v)
        v_sqrt = device.sqrt(v)
        self.v[i], self.v_scales[i] = self.quantize_blockwise(
            v_sqrt, device, self.block_size, signed=False
        )


    # potrei valutare di renderlo accessibile con self per recuperare
    # la block size
    @staticmethod
    def quantize_blockwise(x, device, block_size: int, signed: bool=True):
        """
        Quantize a float32 array block-wise.

        signed=True:
            Symmetric INT8 quantization [-127, 127]
            with scale s = abs(max(m[block]))/127
            and q = clip(round(x/s))

        signed=False:
            Unsigned linear quantization [0, 255].
            Intended for non-negative arrays, but uses
            the same logic:
            - s = max(v[block]/255)
            - q = clip(round(v[block]/s))
        """
        flat = x.astype(float32, copy=False).reshape(-1)

        # forse per assurdo concviene tenerlo... se flat sta
        # su gpu, fare flat.size significa leggere il dato e
        # e trasferirlo su CPU ogni volta... O no? CONTROLLA
        # Pare che non richieda sync perche' e'
        # una proprieta' dell'array nota dal momento che si crea
        n = flat.size
        n_blocks = (n + block_size - 1) // block_size
        padded_size = n_blocks * block_size

        # Pad to a multiple of block_size
        if padded_size != n:
            flat = device.pad(flat, (0, padded_size - n))
        # blocks non va sovrascritto perche' deve conservare i segni
        blocks = flat.reshape(n_blocks, block_size)

        # Quantization range
        if signed:
            q_dtype = int8
            q_min, q_max = -127, 127
            absmax = device.max(device.abs(blocks), axis=1)
        else:
            q_dtype = uint8
            q_min, q_max = 0, 255
            absmax = device.max(blocks, axis=1)

        # One scale per block
        scales = device.maximum(
            absmax / q_max,
            device.finfo(float32).tiny
        )

        # Quantize all blocks simultaneously
        q = device.rint(blocks / scales[:, None]) # questo diventa 0 se v[block]/s < 0.5!
        q = device.clip(q, q_min, q_max).astype(q_dtype)

        # Remove padding and restore original shape
        q = q.reshape(-1)[:n].reshape(x.shape)

        return q, scales.astype(float32, copy=False)

    @staticmethod
    def dequantize_blockwise(q: np.ndarray, scales, device, block_size: int):
        '''
        Reconstruct a float32 array from block-wise quantized data as
        x' = quantized_x[block] * scale[n_block]

        Args:
            - q (np.ndarray | cp.ndarray): .data di m o v.
        '''
        flat = q.reshape(-1)
        # se lo tolgo non ho piu' il valore che mi serve
        n_elems = flat.size
        n_blocks = len(scales)
        padded_size = n_blocks * block_size

        # Pad to a multiple of block_size
        if padded_size != n_elems:
            flat = device.pad(flat, (0, padded_size - n_elems))
        blocks = flat.reshape(n_blocks, block_size)

        # Reconstruct all blocks simultaneously
        blocks = blocks.astype(float32)
        x = blocks * scales[:, None]

        # Remove padding and restore original shape
        # n_elems non e' piu' uguale se faccio ora flat.size
        return x.reshape(-1)[:n_elems].reshape(q.shape)



#https://towardsdatascience.com/adam-latest-trends-in-deep-learning-optimization-6be9a291375c