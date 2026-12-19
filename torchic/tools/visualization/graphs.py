from torchic.nn.layers.linears import Linear
from torchic.nn.module import Module
from torchic.nn.activations import ActivationFunction
from torchic.cuda_tensor import Tensor
import warnings
from torchic.tools.helpers import rand, ones
from torchic.settings import VISUAL_AVAILABLE

if VISUAL_AVAILABLE:
    from graphviz import Digraph


# ogni nodo e' un tensore. Se op e' settata, e' un tensore leaf.
# Se backward e' True, e' un tensore frutto di una backward
class Node:
    def __init__(self, grad_fn, output_info=None, grad_info=None, is_leaf=False, requires_grad=False, max_ref_count=None, next_functions=None) -> None:
        self.grad_fn = grad_fn
        self.fwd_out = output_info
        self.bwd_in = grad_info
        self.is_leaf = is_leaf
        self.requires_grad = requires_grad
        self.max_ref_count = max_ref_count
        self.next_functions = next_functions

    # usato per reperire il nodo dal set
    def __eq__(self, other):
        if isinstance(other, Node):
            return (self.grad_fn == other.grad_fn and
                    self.fwd_out == other.fwd_out and
                    self.bwd_in == other.bwd_in and
                    self.is_leaf == other.is_leaf and
                    self.requires_grad == other.requires_grad and
                    self.max_ref_count == other.max_ref_count and
                    self.next_functions == other.next_functions
                    )
        return False

    def __hash__(self):
        return hash(
            (self.grad_fn, self.fwd_out, self.bwd_in, 
             self.is_leaf, self.requires_grad, self.max_ref_count,
             self.next_functions
            )
        )


def get_info(data) -> str: 
    data_shape = data.shape if data.shape != () else "scalar"
    data_dtype = data.dtype if hasattr(data, "dtype") else type(data)

    return f"{data_shape}, {data_dtype}"


def dummy_backward(root_tensor):
    substack = [(root_tensor, ones(root_tensor.shape())._data)]
    nodes = set()
    edges = set()
    counter = 0
    seen_tensors_ids = {}

    def get_or_create_node(tensor, grad, _counter):
        if id(tensor) not in seen_tensors_ids:
            # NOTE: potrebbe dare problemi in __eq__
            output_info = get_info(tensor._data)

            if grad is not None:
                grad_info = get_info(grad)
                if grad.dtype != tensor.dtype:
                    grad_info = grad_info + f" → {tensor.dtype}"
            else:
                grad_info = None

            if tensor.is_leaf:
                # creo un nodo di accumulazione
                grad_fn_name = f"AccumulateGrad{_counter}"
                max_ref_count = None
                next_functions = None

                _counter += 1
            else:
                grad_fn_name = f"{tensor.grad_fn}"
                max_ref_count = tensor.grad_fn.ref_count
                next_functions = _format_next_functs(tensor)

            node = Node(
                    grad_fn=grad_fn_name,
                    output_info=output_info,
                    grad_info=grad_info,
                    is_leaf=tensor.is_leaf,
                    requires_grad=tensor.requires_grad,
                    max_ref_count=max_ref_count,
                    next_functions=next_functions
                )
            
            seen_tensors_ids[id(tensor)] = node
        else:
            # devo prendere l'istanza esatta dal set o il grafo
            # si distrugge
            node = seen_tensors_ids[id(tensor)]

            for seen_node in nodes:
                if node is seen_node:
                    node = seen_node
                    break
        
        return node, _counter

    while len(substack) > 0:
        tensor, grad = substack.pop()
        node, counter = get_or_create_node(tensor, grad, counter)

        # se e' un nodo nuovo
        if node not in nodes:
            nodes.add(node)
        
        # stessa logica di backward
        if not tensor.is_leaf:
            grad_fn = tensor.grad_fn

            if grad_fn.ref_count > 1:
                grad_fn.ref_count -= 1
                continue 

            for parent, parent_grad in zip(grad_fn.parents(), grad_fn(grad)):
                if parent is not None:
                    parent_node, counter = get_or_create_node(parent, parent_grad, counter)
  
                    # creo la connessione tra i nodi
                    edges.add((node, parent_node))
                    nodes.add(parent_node)

                    # stesso append della backward
                    if parent_grad is not None:
                        # come in backward,
                        #  mi assicuro che grad e tensor abbiano lo stesso dtype
                        if parent_grad.dtype != parent.dtype:
                            parent_grad = parent_grad.astype(parent.dtype, copy=False)
                        substack.append((parent, parent_grad))
            tensor._grad_fn=None

    return nodes, edges



# https://graphviz.org/doc/info/colors.html
def draw_graph(root_tensor: Tensor, format='png', rankdir='TB', complete_format=True, layout='dot', small=True, dpi=600.0):
    '''
    Legenda:
    - azzurro: tensore che possiede backward
    - verde: tensor che richiede grad
    - rosso: tensor che non richiede grad
    Leaf e non leaf si vede dalla struttura del grafo.
    '''
    if not VISUAL_AVAILABLE:
        warnings.warn(
            "Visual tools (matplotlib) are not available. "
            "Please install the necessary packages to use this module."
        )
        return

    # se il modello ha fatto un forward, plotta anche il grafo di backward
    assert rankdir in ['LR', 'TB']
    assert layout in ['dot', 'neato', 'fdp', 'sfdp', 'twopi', 'circo']

    dot = Digraph(format=format, engine=layout, graph_attr={
        'rankdir': rankdir,
        'size': '250,250!' if small else None,
        'dpi': str(dpi),
        'splines': 'true',
        #'nodesep': '0.2', # incrementa la separazione tra i nodi
        #'ranksep': '0.2', # incrementa la separazione tra i ranghi
        'concentrate': 'true',
        'pack': 'true',
        'packmode': 'clust',
        'margin': '0.1'   # riduzione del margine
    })
    #nodes, edges = set(), set()

    if root_tensor.grad_fn is not None:
        nodes, bw_edges = dummy_backward(root_tensor)
    else:
        raise RuntimeError(
            "Unable to trace the backward graph, the given root "
            "tensor does not have a backward function."
        )
    

    for node in nodes:
        dot.node(
            name=str(id(node)),
            label=_create_label([f"{key}: {value}" for key, value in node.__dict__.items()]) if complete_format else f"{node.grad_fn} {node.bwd_in}",
            shape="record", #"box" if not node.backward else "record",
            #fillcolor="olivedrab3" if not node.is_leaf else "violetred2" if not node.backward else "steelblue2",
            #fillcolor="olivedrab3" if not node.is_leaf else "steelblue2",
            fillcolor="steelblue2" if node.next_functions else "olivedrab3" if node.requires_grad else "violetred2",
            # colore del bordo
            #color="green" if not node.is_leaf else "firebrick4" if not node.backward else "blue",
            #color="green" if not node.is_leaf else "blue",
            color="blue" if node.next_functions else "green" if node.requires_grad else "firebrick4",
            style="filled" if node.is_leaf else "filled, rounded",
            dir="back"
            )
    
    # qua semplicemente crei i legami e capisci chi unire in base agli ID
    #for node1, node2 in edges:
        #dot.edge(
                #tail_grad_fn=str(id(node1)),
                #head_grad_fn=str(id(node2))
            #)
    for node1, node2 in bw_edges:
        dot.edge(
                tail_name=str(id(node1)),
                head_name=str(id(node2)),
                #dir="back"
                style="dashed",
                color="darkgray"
            )
    
    #dot.view()
    # Mantiene le proporzioni e riduce la scala automatica
    #dot.graph_attr['size'] = None#'350,350!'
    dot.render('images/complete.gv', format=format, view=True, renderer="cairo")
    return dot


def _format_next_functs(tensor: Tensor):
    f_string = "[ <BR/>"

    for elem in tensor.grad_fn.parents():
        # se ha un solo parent (potrei anche mettere un break)
        if elem is None:
            continue
        f_string += f"{elem.grad_fn}<BR/>"
    return f"{f_string} ]"

def _create_label(data: list[str]):
    output = f'<<TABLE ALIGN="LEFT" BORDER="0" CELLBORDER="0" CELLSPACING="0"><TR><TD ALIGN="LEFT">{data[0]}</TD></TR><TR><TD><TABLE BORDER="1" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4" BGCOLOR="white" COLOR="gray">'

    # se non ha next_functions, non metterle nemmeno
    #if data[-1] == "next_functions: None":
        #data = data[:-1]

    for line in data[1:]:
        output = output + f"<TR><TD ALIGN='LEFT'>{line}</TD></TR>"
    return output + "</TABLE></TD></TR></TABLE>>"