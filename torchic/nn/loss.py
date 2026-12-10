from torchic.cuda_tensor import Tensor
from torchic.nn.activations import Softmax, LogSoftmax
import torchic.autograd.functions as back_op
from torchic.dtypes import int32, int64
from torchic.autograd.grad_context import no_grad
from torchic.amp.amp_stability import autocast_operation

# check derivata


# posso fare in modo che self._xp sia definito in base al tensor che riceve?
# Potrei assegnarlo ad ogni call, ma sarebbe molto inefficiente ed overkill.
# Potrei metterlo come arg, ma sarebbe fragile e controintuitivo


class LossFunction:
    pass


class MSELoss:
    __slots__ = ("_reduction")

    def __init__(self, reduction: str="mean") -> None:
        self._check_reduction_value(reduction)
        self._reduction = reduction

    @property
    def reduction(self) -> str:
        return self._reduction
    
    @reduction.setter
    def reduction(self, value: str) -> None:
        self._check_reduction_value(value)
        self._reduction = value

    def _check_reduction_value(self, value):
        if value not in ("none", "sum", "mean"):
            raise ValueError(
                "Reduction can be 'none', 'sum' or 'mean', received "
                f"{value} instead."
            )

    def __call__(self, x: Tensor, target: Tensor) -> Tensor:
        '''
        Squared Error
        Input:
        - x: output of the network (predicted)
        - target: Tensor.data object containing the desired output values
        '''
        loss = Tensor(x._device.power(x._data - target._data, 2))

        loss.register_backward_if_needed(back_op.SELossBackward, x, target._data)
        
        # per compatibilita' con PyTorch
        match self.reduction:
            case "mean":
                loss = loss.mean()
            case "sum":
                loss = loss.sum()
            case "none":
                pass
            case _:
                raise RuntimeError(
                    "Why did you changed the ._reduction attribute? :)"
                )
        return loss


class NegativeLogLikehoodLoss:
    '''
    Implementazione alternativa (naive) di (categorical) `torchic.nn.CrossEntropyLoss`.
    Questa variante assume che `x_pred` siano  una serie di probabilita'
    che si sommano ad uno (softmax & co.).
    Possono presentarsi dei rounding errors se si usa la softmax e la derivata e'
    piu' lenta rispetto a quella riscritta ad hoc della cross entropy.
    Si usi questa loss se si desidera scegliere il tipo di softmax da usare e se
    si vuole che faccia parte dei layer del modello, altrimenti optare per la cross entropy. 
    '''
    def __call__(self, x: Tensor, target: Tensor, eps: int=1e-10) -> Tensor:
        '''
        pred_p: output tensor of model containing all out values
        eps: small offset value to avoid log(0)

        returns: scalar tensor
        '''
        loss = -Tensor(x._data * target._device.log(target._data + eps)).sum()#.mean()

        def _NLLLoss_backward(cr_grad):
            x._run_backward(
                # d/dx(y*log(x + eps)) = y * d/dx(log(x + eps)) = y * 1/(x + eps)
                self_grad=-target._data/(x._data + eps) * cr_grad
            )

        loss.register_backward_if_needed(back_op.NLLLossBackward, x, target, eps)
        return loss


class CrossEntropyLoss:
    __slots__ = ("log_soft", "softmax", "reduction",
                 "ignore_index", "eps")

    '''
    Combinazione ottimizzata di `torch.nn.LogSoftmax` e `torch.nn.NegativeLogLikehoodLoss`.
    Viene eseguita la (log) softmax sul tensore `x` e poi viene calcolata la loss. Per
    questo motivo, la funzione vuole i raw values dell'ultimo layer (logits) del modello
    (quindi senza softmax & co. come activation function finale).
    '''
    def __init__(self, reduction: str="mean", ignore_index: int=-100, label_smoothing: int=0.0) -> None:
        '''
        Args:
            reduction (str, optional): the reduction to apply on the final loss.
                Can be `none`, `sum` or `mean` (default value).
            ignore_index (int, optional): Specifies a target value (which should
                represent a class) that is ignored and does not contribute to the
                input gradient.
                Target has to be an array of integer containing the class labels,
                NOT one hot encoded.
                Default is `-100` (which means not applied).
            label_smoothing (float, optional): redistributes the target probabilities
                to lower the correct class value and increase the other classes.
                The epsilon removed from the correct class is evenly distributed
                to the others.
                It reduces the model confidence, (hopefully) allowing for
                better generalization and less overfitting.
                value can be `[0.0, 1.0]`. Default is `0.0`.
        '''
        self.log_soft = LogSoftmax(-1)
        self.reduction = reduction
        self.ignore_index = ignore_index
        self.eps = label_smoothing

    #@autocast_operation
    def __call__(self, x: Tensor, target: Tensor) -> Tensor:
        '''
        This version accepts only a `target` which is an integer
        `Tensor` of labels. One hot encoding is no longed supported
        because it complicates the backward logic (and also the forward)
        for nothing: they occupy a lot of memory and you can't even
        use the `ignore_index` param.
        If you need OHE support, use the legacy version with `.funzione()`
        '''
        # questa NON puo' generare backprop, altrimenti creo un'altra
        # reference alla backward di x, creando quindi un ref_count
        # di 2 che non verra' MAI esaurito! In piu' perdi memoria.
        # Potrei fare copia-incolla delle due righe della softmax, ma
        # non mi piace per niente come idea. La logica deve essere
        # centralizzata
        #print(x.dtype)
        with no_grad():
            #print(self.log_soft.__call__)
            log_probs = self.log_soft(x)._data
            #print(log_probs.dtype)

        # se l'utente vuole azzerare il gradiente associato ad una classe
        if self.ignore_index != -100:
            # gli indici (labels delle classi) devono essere interi
            if target.dtype.kind != 'i' and target.dtype.kind != 'u':
                raise RuntimeError(
                    f"'ignore_index' supports only integer target dtype, "
                    f"received {target.dtype} dtype instead "
                    "(Note that you have to specify the dtype when creating "
                    "the target tensor or else will be casted to the default "
                    "dtype of the library)."
                )
            
            mask = Tensor(target._data != self.ignore_index, device=target.device, dtype=int32)
            # sostituisco gli indici da ignorare con 0 per evitare 
            # IndexErrors o errori silenti (dovuti all'autogestione di np/cp)
            # durante l'indexing su log_prob_x
            # occhio: qua puo' partire type promotion se passi dei target
            # float per svista
            safe_target = target._data * mask._data
        else:
            mask=None
            safe_target = target._data
        
        # prendo le log-probs del modello associate alla classe corretta
        batch_indices = x._device.arange(len(target._data))
        nll_loss = -log_probs[batch_indices, safe_target]

        # termine di smoothing (media su tutte le classi)
        if self.eps > 0.0:
            #smooth_loss = -log_probs.mean(dim=-1)
            smooth_loss = -x._device.mean(log_probs, axis=-1)
            loss = Tensor(nll_loss*(1 - self.eps) + self.eps*smooth_loss)
        else:
            loss = Tensor(nll_loss)

        if mask is not None:
            loss *= mask


        loss.register_backward_if_needed(
            back_op.CrossEntropyLossBackward,
            x, log_probs, safe_target,
            mask._data if mask is not None else None, self.eps
        )

        # le riduzioni sono calcolate solo sulle posizioni non mascherate,
        # come e' giusto che sia
        match self.reduction:
            case "none":
                pass
            case "sum":
                loss = loss.sum()
            case "mean":
                if self.ignore_index != -100:
                    loss = loss.sum() / mask.sum()
                else:
                    loss = loss.mean()
            case _:
                raise ValueError(
                    f"Received {self.reduction} as reduction value, but only "
                    "'none', 'sum' or 'mean' is valid."
                    )

        return loss