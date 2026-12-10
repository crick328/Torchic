from numpy import int8, int16, int32, int64
from numpy import float16, float32, float64
from numpy import complex64
from numpy import uint8, uint16, uint32, uint64
from numpy import bool_ as np_bool
from torchic.settings import CONFIG, bfloat16


DTYPE_MAP_V2 = {
    # float
    'f': {
        16: float16,
        32: float32,
        64: float64,
    },
    # int
    'i': {
        8: int8,
        16: int16,
        32: int32,
        64: int64,
    },
    # unsigned int
    'u': {
        8: uint8,
        16: uint16,
        32: uint32,
        64: uint64,
    },
    # bool
    'b': {
        16: int8,
        32: int8,
        64: int8,
    },
    # complex
    'c': {
        64: complex64
        #128: np.complex128,
    },
    # (in theory is never accessed here, but better to have it mapped)
    # Void dtype -> custom -> brain floats
    'V': {
        16: bfloat16
    }
}