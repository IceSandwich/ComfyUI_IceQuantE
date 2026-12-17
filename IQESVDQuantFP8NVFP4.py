from comfy_kitchen.tensor import QuantizedTensor, QuantizedLayout, BaseLayoutParams, TensorCoreFP8Layout, TensorCoreNVFP4Layout
from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard, _rotate_activation, _rotate_weight
from dataclasses import dataclass
import torch
import typing
import comfy.quant_ops
from .register import register_layout_class, register_layout_op

FULL_PRECDTYPES = [torch.bfloat16, torch.float32]

class IQESVDQuantFP8NVFP4(QuantizedLayout):
    """
    Y = X * proj_down(FP8/BF16/FP32) * proj_up + Q(X)*Q(R)
    Q is NVFP4, use qweight(int8), residual_bscale(per-block scale), scale(per-tensor scale) for Q(R)
    """
    MIN_SM_VERSION = (12, 0)
    QUANTIZES_INPUT = False

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        proj_up: torch.Tensor
        proj_down: torch.Tensor
        # scale: torch.Tensor => residual_tscale # per-tensor scale
        residual_bscale: torch.Tensor # per-block scale
        proj_up_scale: typing.Optional[torch.Tensor] = None
        proj_down_scale: typing.Optional[torch.Tensor] = None
        convrot_act_groupsize: int = 64
        convrot_act: bool = False
        requant_2ndactivation: bool = False

        def _tensor_fields(self) -> list[str]:
            ret = ["proj_down", "proj_up", "residual_bscale", "scale"]
            if self.proj_down_scale is not None:
                ret.append("proj_down_scale")
            if self.proj_up_scale is not None:
                ret.append("proj_up_scale")
            return ret

        def _validate_tensor_fields(self):
            if self.proj_down.dtype not in FULL_PRECDTYPES:
                assert self.proj_down_scale is not None, f"proj_down in quantized format but has not scale"
            if self.proj_up.dtype not in FULL_PRECDTYPES:
                assert self.proj_up_scale is not None, f"proj_up in quantized format but has not scale"
            assert self.requant_2ndactivation == False, f"currently only support requant_2ndactivation == False"
        
    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> typing.Dict[str, typing.Any]:
        return {
            "requantize_source": qtensor
        }
    
    @classmethod
    def shape_from_scales(cls, scales: typing.Dict[str, torch.Tensor]):
        return (scales["proj_up"].shape[0], scales["proj_down"].shape[0])
    
    @classmethod
    def prepare_weight_recipes(cls, qdata: torch.Tensor, params: Params):
        if params.proj_down_scale is None:
            down = params.proj_down
        else:
            fp8_down_params = TensorCoreFP8Layout.Params(
                scale=params.proj_down_scale,
                orig_dtype=torch.bfloat16,
                orig_shape=params.proj_down.shape,
            )
            down = QuantizedTensor(params.proj_down, "TensorCoreFP8Layout", fp8_down_params)

        if params.proj_up_scale is None:
            up = params.proj_up
        else:
            fp8_up_params = TensorCoreFP8Layout.Params(
                scale=params.proj_up_scale,
                orig_dtype=torch.bfloat16,
                orig_shape=params.proj_up.shape,
            )
            up = QuantizedTensor(params.proj_up, "TensorCoreFP8Layout", fp8_up_params)

        nvfp4_params = TensorCoreNVFP4Layout.Params(
            scale=params.scale,
            orig_dtype=torch.bfloat16,
            orig_shape=params.orig_shape,
            block_scale=params.residual_bscale,
        )
        nvfp4 = QuantizedTensor(qdata, "TensorCoreNVFP4Layout", nvfp4_params)
        
        return down, up, nvfp4

    @classmethod
    def quantize_weight(
        cls,
        tensor: torch.Tensor,
        **kwargs,
    ) -> typing.Tuple[torch.Tensor, Params]:
        w_smooth = tensor.to(dtype=torch.float32)
        convrot = kwargs.get("convrot", False)
        convrot_groupsize = kwargs.get("convrot_groupsize", 64)

        N, K = w_smooth.shape
        rank: int = kwargs.get("rank", 64)
        U, S, Vh = torch.linalg.svd(w_smooth, full_matrices=False)
        actual_rank = min(rank, S.shape[0])
        U_r = U[:, :actual_rank]  # (N, R)
        S_r = S[:actual_rank]  # (R,)
        Vh_r = Vh[:actual_rank, :]  # (R, K)

        sqrt_S = torch.sqrt(S_r)
        # up和down的语义跟Lora的语义是相反的, up是NxR, down是RxK, up @ down = NxK
        proj_down = U_r * sqrt_S.unsqueeze(0)  # (N, R)
        proj_up = Vh_r.t() * sqrt_S.unsqueeze(0)  # (K, R)
        assert proj_down.shape[0] == N, f"wrong proj_down shape: {proj_down.shape}"
        assert proj_up.shape[0] == K, f"wrong proj_up shape: {proj_up.shape}"

        if actual_rank < rank:
            proj_down = torch.nn.functional.pad(proj_down, (0, rank - actual_rank))
            proj_up = torch.nn.functional.pad(proj_up, (0, rank - actual_rank))

        proj_down = proj_down.to(dtype=torch.bfloat16)
        proj_up = proj_up.t().to(dtype=torch.bfloat16) # (R, K)

        proj_down_qt = QuantizedTensor.from_float(proj_down, "TensorCoreFP8Layout")
        proj_down_low = proj_down_qt._qdata
        proj_down_scale = proj_down_qt.params.scale

        if convrot:
            h = _build_hadamard(convrot_groupsize, device=tensor.device, dtype=tensor.dtype)
            proj_up = _rotate_weight(proj_up, h, convrot_groupsize).to(dtype=torch.float32)

        proj_up_qt = QuantizedTensor.from_float(proj_up.contiguous(), "TensorCoreFP8Layout")
        proj_up_low = proj_up_qt._qdata
        proj_up_scale = proj_up_qt.params.scale

        w_low_rank = proj_down_qt.dequantize().to(torch.float32) @ proj_up_qt.dequantize().to(torch.float32)
        w_res = w_smooth - w_low_rank  # (N, K)
        assert w_res.shape[0] == N and w_res.shape[1] == K, f"wrong w_res shape: {w_res.shape}"

        # if convrot:
        #     h = _build_hadamard(convrot_groupsize, device=tensor.device, dtype=tensor.dtype)
        #     w_res = _rotate_weight(w_res, h, convrot_groupsize).to(dtype=torch.float32)
        res_qt = QuantizedTensor.from_float(w_res, "TensorCoreNVFP4Layout")
        weight = res_qt._qdata
        res_bscale = res_qt.params.block_scale
        res_tscale = res_qt.params.scale

        return weight, cls.Params(
            scale=res_tscale,
            orig_dtype=tensor.dtype,
            orig_shape=tensor.shape,
            proj_up=proj_up_low,
            proj_up_scale=proj_up_scale,
            proj_down=proj_down_low,
            proj_down_scale=proj_down_scale,
            residual_bscale=res_bscale,
            convrot_act=convrot,
            convrot_act_groupsize=convrot_groupsize,
        )
    
    @classmethod
    def quantize(
        cls,
        tensor: torch.Tensor,
        **kwargs,
    ) -> typing.Tuple[torch.Tensor, Params]:
        requantize_source: typing.Optional[QuantizedTensor] = kwargs.get("requantize_source", None)
        if requantize_source is not None:
            return requantize_source._qdata, requantize_source.params
        if kwargs.get("is_weight", False):
            return cls.quantize_weight(tensor, **kwargs)
        raise RuntimeError(f"{cls.__name__} doesn't support quantize")
    
    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        fp8_down, fp8_up, nvfp4 = cls.prepare_weight_recipes(qdata, params)

        if params.proj_down_scale is not None:
            fp8_down = fp8_down.dequantize().to(torch.float32)
        if params.proj_up_scale is not None:
            fp8_up = fp8_up.dequantize().to(torch.float32)

        ret = torch.matmul(fp8_down, fp8_up)
        ret = ret + nvfp4.dequantize()
        return ret.to(params.orig_dtype)
    
    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> typing.Dict[str, torch.Tensor]:
        """Return key suffix → tensor mapping for serialization."""
        ret = {
            "": qdata,
            "_scale": params.scale,
            "_proj_down": params.proj_down,
            "_proj_up": params.proj_up,
            "_residual_bscale": params.residual_bscale,
        }
        if params.proj_up_scale is not None:
            ret["_proj_up_scale"] = params.proj_up_scale
        if params.proj_down_scale is not None:
            ret["_proj_down_scale"] = params.proj_down_scale
        return ret

@register_layout_op(torch.ops.aten.linear.default, IQESVDQuantFP8NVFP4)
def _handle_IQESVDQuantFP8NVFP4_linear(qt, args, kwargs):
    input_tensor, weight = args[0], args[1]
    bias = args[2] if len(args) > 2 else None

    assert isinstance(input_tensor, torch.Tensor), f"wrong input_tensor type: {type(input_tensor)}"
    assert isinstance(weight, QuantizedTensor), f"wrong weight type: {type(weight)}"
    assert weight.layout_cls is IQESVDQuantFP8NVFP4, f"weight should be IQESVDQuantFP8NVFP4"

    x = input_tensor
    params: IQESVDQuantFP8NVFP4.Params = weight.params
    qdata = weight._qdata

    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()

    nvfp4_input = QuantizedTensor.from_float(x2d, "TensorCoreNVFP4Layout")

    if params.convrot_act:
        h = _build_hadamard(params.convrot_act_groupsize, device=x2d.device, dtype=x2d.dtype)
        x2d = _rotate_activation(x2d, h, params.convrot_act_groupsize).contiguous()
    if params.proj_down_scale is not None:
        input = QuantizedTensor.from_float(x2d, "TensorCoreFP8Layout")
    else:
        input = x2d

    fp8_down, fp8_up, nvfp4 = IQESVDQuantFP8NVFP4.prepare_weight_recipes(qdata, params)
    res = torch.nn.functional.linear(nvfp4_input, nvfp4, bias)
    res = res[:x2d.shape[0]].reshape(*orig_shape[:-1], params.orig_shape[0])

    branch1 = torch.nn.functional.linear(input, fp8_up).to(dtype=torch.bfloat16)
    if params.proj_up_scale is not None:
        if params.requant_2ndactivation:
            # FIXME: should use convrot for proj_down ? need rotate branch1 if yes.
            branch1 = QuantizedTensor.from_float(branch1, "TensorCoreFP8Layout")
            ret = torch.nn.functional.linear(branch1, fp8_down, None)
        else:
            ret = torch.nn.functional.linear(branch1, fp8_down.dequantize().to(dtype=torch.bfloat16))
    else:
        ret = torch.nn.functional.linear(branch1, fp8_down)

    ret = ret[:x2d.shape[0]].reshape(*orig_shape[:-1], params.orig_shape[0])
    ret = ret + res
    return ret

def register_to_comfy_kitchen(name: str = "IQESVDQuantFP8NVFP4"):
    register_layout_class(name, IQESVDQuantFP8NVFP4)

    comfy.quant_ops.QUANT_ALGOS[name] = {
        "storage_t": torch.int8,
        "parameters": {"proj_down", "proj_down_scale", "proj_up", "proj_up_scale", "scale", "residual_bscale"},
        "optional_parameters": {"proj_up_scale", "proj_down_scale"},
        "comfy_tensor_layout": IQESVDQuantFP8NVFP4.__name__,
        "quantize_input": False,
    }
