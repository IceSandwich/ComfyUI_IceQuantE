from comfy_kitchen.tensor import TensorCoreNVFP4Layout, QuantizedTensor, QuantizedLayout, BaseLayoutParams
from dataclasses import dataclass
import torch
import typing
import comfy.quant_ops
from .register import register_layout_class, register_layout_op
from torch.nn import functional as F
import comfy_kitchen
from comfy_kitchen.float_utils import F4_E2M1_MAX, F8_E4M3_MAX
from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE

# GLOBAL_USE_FAST_NVFP4MM = True

class IQENVFP4(QuantizedLayout):
    QUANTIZES_INPUT = False

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        block_scale: torch.Tensor
        input_scale: typing.Optional[torch.Tensor] = None
        act_scale: typing.Literal["unit", "input_scale", "recalculate"] = "recalculate"
        hi_first: bool = True # nibble
        is_2dblock_scale: bool = False # block_scale in 16x16 blocks instead of 1x16 blocks

        @classmethod
        def get_static_tensor_fields(cls):
            return ["scale", "block_scale", "input_scale"]

        def _tensor_fields(self) -> list[str]:
            ret = ["scale", "block_scale"]
            if self.input_scale is not None:
                ret.append("input_scale")
            return ret

    @classmethod
    def shape_from_scales(cls, weight: torch.Tensor, scales: typing.Dict[str, torch.Tensor]):
        return weight.shape[0], weight.shape[1] * 2
    
    @classmethod
    def get_act_scale(cls, params: Params):
        if params.act_scale == 'unit':
            return 1.0
        if params.act_scale == "input_scale":
            return params.input_scale
        return None
    
    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> typing.Dict[str, typing.Any]:
        return {
            "requantize_source": qtensor
        }
    
    @classmethod
    def quantize(cls, tensor: torch.Tensor, scale: torch.Tensor | float | str | None = None, **kwargs) -> tuple[torch.Tensor, Params]:
        requantize_source: typing.Optional[QuantizedTensor] = kwargs.get("requantize_source", None)
        if requantize_source is not None:
            return requantize_source._qdata, requantize_source.params
        
        if kwargs.get("is_weight", False) == True or kwargs.get("is_activation", False) == True:
            if tensor.dim() != 2:
                raise ValueError(f"NVFP4 requires 2D tensor, got {tensor.dim()}D")
            assert kwargs.get("is_2dblock_scale", False) == False, f"currently {cls.__name__} only support is_2dblock_scale==False"

            orig_dtype = tensor.dtype
            orig_shape = tuple(tensor.shape)

            if scale is None or scale == "recalculate":
                scale = torch.amax(tensor.abs()) / (F8_E4M3_MAX * F4_E2M1_MAX)

            if not isinstance(scale, torch.Tensor):
                scale = torch.tensor(scale)
            scale = scale.to(device=tensor.device, dtype=torch.float32)

            padded_shape = TensorCoreNVFP4Layout.get_padded_shape(orig_shape)
            needs_padding = padded_shape != orig_shape

            hi_first = kwargs.get("hi_first", False)
            qdata, block_scale = comfy_kitchen.quantize_nvfp4(tensor, scale, pad_16x=needs_padding, hi_first=hi_first)

            params = cls.Params(
                scale=scale,
                orig_dtype=orig_dtype,
                orig_shape=orig_shape,
                block_scale=block_scale,
                input_scale=kwargs.get("input_scale", None),
                act_scale=kwargs.get("act_scale", "recalculate"),
                hi_first=hi_first,
                is_2dblock_scale=False,
            )
            return qdata, params
        
        raise RuntimeError(f"{cls.__name__} doesn't support quantize in runtime")
    
    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        dtype_code = DTYPE_TO_CODE[params.orig_dtype]
        return torch.ops.comfy_kitchen.dequantize_nvfp4(qdata, params.scale, params.block_scale, dtype_code, hi_first=params.hi_first)

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        ret = {
            "": qdata,
            "_block_scale": params.block_scale,
            "_scale": params.scale
        }
        if params.input_scale is not None:
            ret["_input_scale"] = params.input_scale
        return ret
    
    @classmethod
    def fast_nvfp4_linear(cls, 
                          a_qdata: torch.Tensor, 
                          a_block_scale: torch.Tensor, 
                          a_global_scale: torch.Tensor, 
                          a_orig_shape: typing.Tuple[int, int], 
                          b_qdata:torch.Tensor, 
                          b_block_scale: torch.Tensor, 
                          b_global_scale: torch.Tensor, 
                          b_orig_shape: typing.Tuple[int, int]
                          ):
        def qpad(q: torch.Tensor, expect_row: int):
            if q.shape[0] != expect_row:
                pad_down = expect_row - q.shape[0]
                return F.pad(q, [0, 0, 0, pad_down], mode="constant", value=0)
            else:
                return q
        if a_block_scale.dim() == 2:
            a_qdata = qpad(a_qdata, a_block_scale.shape[0])
        if b_block_scale.dim() == 2:
            b_qdata = qpad(b_qdata, b_block_scale.shape[0])
        # if b_param.block_scale.dim() == 2:
        #     b_qdata = qpad(b._qdata, b_param.block_scale.shape[0])
        # else:
        #     b_qdata = b._qdata

        # a_qdata = a._qdata
        # b_qdata = b._qdata # assume weight has been paded

        ret = F.scaled_mm(
            a_qdata.view(torch.float4_e2m1fn_x2),
            b_qdata.view(torch.float4_e2m1fn_x2).t(),
            [a_block_scale.reshape(a_qdata.shape[0], a_qdata.shape[1] * 2 // 16), a_global_scale],
            [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            [b_block_scale.reshape(b_qdata.shape[0], b_qdata.shape[1] * 2 // 16), b_global_scale],
            [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        )
        ret = ret[:a_orig_shape[0], :b_orig_shape[0]]
        return ret

@register_layout_op(torch.ops.aten.linear.default, IQENVFP4)
def _handle_IQENVFP4_linear(qt, args, kwargs):
    input_tensor, weight = args[0], args[1]
    bias = args[2] if len(args) > 2 else None

    assert isinstance(input_tensor, torch.Tensor)
    assert isinstance(weight, QuantizedTensor)
    assert weight.layout_cls is IQENVFP4
    params: IQENVFP4.Params = weight.params

    orig_shape = input_tensor.shape
    X = input_tensor.reshape(-1, orig_shape[-1])
    qinput = QuantizedTensor.from_float(X, IQENVFP4.__name__, is_activation=True, scale=IQENVFP4.get_act_scale(params), hi_first=params.hi_first)
    qinput_param: IQENVFP4.Params = qinput.params
    weight_param: IQENVFP4.Params = weight.params

    ret = IQENVFP4.fast_nvfp4_linear(
        qinput._qdata,
        qinput_param.block_scale,
        qinput_param.scale,
        qinput_param.orig_shape,
        weight._qdata,
        weight_param.block_scale,
        weight_param.scale,
        weight_param.orig_shape,
    )
    ret = ret[:X.shape[0]].reshape(*orig_shape[:-1], params.orig_shape[0])
    if bias is not None:
        ret.add_(bias)
    return ret

def register_to_comfy_kitchen(name: str = "IQENVFP4"):
    register_layout_class(name, IQENVFP4)

    comfy.quant_ops.QUANT_ALGOS[name] = {
        "storage_t": torch.int8,
        "parameters": set(IQENVFP4.Params.get_static_tensor_fields()),
        "optional_parameters": {"input_scale"},
        "comfy_tensor_layout": IQENVFP4.__name__,
        "quantize_input": False,
    }

