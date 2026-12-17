from comfy_kitchen.tensor import QuantizedTensor, QuantizedLayout, BaseLayoutParams
import dataclasses
import torch
import typing
import comfy.quant_ops
from .register import register_layout_class, register_layout_op
from .IQENVFP4 import IQENVFP4

class IQEQKVNVFP4(QuantizedLayout):
    QUANTIZES_INPUT = False

    @dataclasses.dataclass(frozen=True)
    class Params(BaseLayoutParams):
        # scale: torch.Tensor # from BaseLayoutParams, store in [q, k, v]
        q_block_scale: torch.Tensor
        k_block_scale: torch.Tensor
        v_block_scale: torch.Tensor
        act_scale: typing.Literal["unit", "recalculate"] = "recalculate"
        hi_first: bool = True # nibble

        @classmethod
        def get_static_tensor_fields(cls):
            return [
                "scale",
                "q_block_scale",
                "k_block_scale",
                "v_block_scale",
            ]

        def _tensor_fields(self) -> list[str]:
            return self.get_static_tensor_fields()

    @classmethod
    def shape_from_scales(cls, weight: torch.Tensor, scales: typing.Dict[str, torch.Tensor]):
        return weight.shape[0], weight.shape[1] * 2
    
    @classmethod
    def get_act_scale(cls, params: Params):
        if params.act_scale == 'unit':
            return 1.0
        return None
    
    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> typing.Dict[str, typing.Any]:
        return {
            "requantize_source": qtensor
        }
    
    @classmethod
    def quantize(
        cls,
        tensor: torch.Tensor,
        **kwargs,
    ) -> typing.Tuple[torch.Tensor, Params]:
        requantize_source: typing.Optional[QuantizedTensor] = kwargs.get("requantize_source", None)
        if requantize_source is not None:
            return requantize_source._qdata, requantize_source.params
        raise RuntimeError(f"{cls.__name__} doesn't support quantize")
    
    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        chunk = qdata.shape[0] // 3
        q = IQENVFP4.dequantize(qdata[0:chunk], IQENVFP4.Params(
            scale=params.scale[0],
            orig_dtype=params.orig_dtype,
            orig_shape=(chunk, qdata.shape[1] * 2),
            block_scale=params.q_block_scale,
            hi_first=params.hi_first,
        ))
        k = IQENVFP4.dequantize(qdata[chunk:chunk+chunk], IQENVFP4.Params(
            scale=params.scale[1],
            orig_dtype=params.orig_dtype,
            orig_shape=(chunk, qdata.shape[1] * 2),
            block_scale=params.k_block_scale,
            hi_first=params.hi_first,
        ))
        v = IQENVFP4.dequantize(qdata[chunk+chunk:], IQENVFP4.Params(
            scale=params.scale[2],
            orig_dtype=params.orig_dtype,
            orig_shape=(chunk, qdata.shape[1] * 2),
            block_scale=params.v_block_scale,
            hi_first=params.hi_first,
        ))
        return torch.cat((q, k, v), dim=0)
        
    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        return {
            "": qdata,
            "_scale": params.scale,
            "_q_block_scale": params.q_block_scale,
            "_k_block_scale": params.k_block_scale,
            "_v_block_scale": params.v_block_scale,
        }

@register_layout_op(torch.ops.aten.linear.default, IQEQKVNVFP4)
def _handle_IQEQKVNVFP4_linear(qt, args, kwargs):
    input_tensor, weight = args[0], args[1]
    bias = args[2] if len(args) > 2 else None

    assert isinstance(input_tensor, torch.Tensor)
    assert isinstance(weight, QuantizedTensor)
    assert weight.layout_cls is IQEQKVNVFP4
    params: IQEQKVNVFP4.Params = weight.params

    orig_shape = input_tensor.shape
    X = input_tensor.reshape(-1, orig_shape[-1])
    qinput = QuantizedTensor.from_float(X, IQENVFP4.__name__, is_activation=True, scale=IQEQKVNVFP4.get_act_scale(params), hi_first=params.hi_first)
    qinput_param: IQEQKVNVFP4.Params = qinput.params
    weight_param: IQEQKVNVFP4.Params = weight.params

    chunk = weight._qdata.shape[0] // 3
    col = weight._qdata.shape[1]
    wshape = (weight_param.orig_shape[0] // 3, weight_param.orig_shape[1])

    qret = IQENVFP4.fast_nvfp4_linear(
        qinput._qdata,
        qinput_param.block_scale,
        qinput_param.scale,
        qinput_param.orig_shape,
        weight._qdata[0:chunk, :],
        weight_param.q_block_scale,
        weight_param.scale[0],
        wshape,
    )
    kret = IQENVFP4.fast_nvfp4_linear(
        qinput._qdata,
        qinput_param.block_scale,
        qinput_param.scale,
        qinput_param.orig_shape,
        weight._qdata[chunk:chunk+chunk, :],
        weight_param.k_block_scale,
        weight_param.scale[1],
        wshape,
    )
    vret = IQENVFP4.fast_nvfp4_linear(
        qinput._qdata,
        qinput_param.block_scale,
        qinput_param.scale,
        qinput_param.orig_shape,
        weight._qdata[chunk+chunk:, :],
        weight_param.v_block_scale,
        weight_param.scale[2],
        wshape,
    )
    ret = torch.cat((qret, kret, vret), dim=1)
    ret = ret[:X.shape[0]].reshape(*orig_shape[:-1], params.orig_shape[0])
    if bias is not None:
        ret.add_(bias)
    return ret

def register_to_comfy_kitchen(name: str = "IQEQKVNVFP4"):
    register_layout_class(name, IQEQKVNVFP4)

    comfy.quant_ops.QUANT_ALGOS[name] = {
        "storage_t": torch.int8,
        "parameters": set(IQEQKVNVFP4.Params.get_static_tensor_fields()),
        "comfy_tensor_layout": IQEQKVNVFP4.__name__,
        "quantize_input": False,
    }
