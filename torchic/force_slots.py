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
    instance and putting an empy tuple as slot.
    Note: even if not defined in the child's __slots__, it can still use attributes
    defined in the parent's __slots__.
    For example, Optimizer.lr -> SGD can declare .lr even if SGD.__slots__ are empty
    '''
    def __new__(cls, name, bases, classdict):
        # non fa nulla se la chiave esiste gia', senno' crea e assegna tupla
        classdict.setdefault('__slots__', ())
        return super().__new__(cls, name, bases, classdict)