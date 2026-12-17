from comfy_kitchen.tensor import TensorCoreNVFP4Layout, TensorWiseINT8Layout, QuantizedTensor, QuantizedLayout, BaseLayoutParams
from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard, _rotate_activation, _rotate_weight
from dataclasses import dataclass
import torch
import typing
import comfy.quant_ops
from .register import register_layout_class, register_layout_op
from .IQENVFP4 import IQENVFP4

class IQESmoothResqNVFP4(QuantizedLayout):
    """
    X_m = X / smooth_factor, W_m = W * smooth_factor
    X_h = X_m @ V_r, X_r = X_m - X_h @ V_r^T
    Y=Q(X_h @ H_64 | X_r)Q(W_h @ H_64 | W_r)^T, Q is NVFP4
    """

    MIN_SM_VERSION = (12, 0)
    QUANTIZES_INPUT = False

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        block_scale: torch.Tensor
        resq_vr: torch.Tensor
        resq_vr_scale: torch.Tensor
        smooth_factor_inv: torch.Tensor
        resq_vr_cache: typing.Optional[torch.Tensor] = None
        convrot: bool = False

        @classmethod
        def get_static_tensor_fields(cls) -> typing.List[str]:
            ret = ["block_scale", "resq_vr", "resq_vr_scale", "scale", "smooth_factor_inv"]
            return ret

        def _tensor_fields(self) -> list[str]:
            ret = self.get_static_tensor_fields()
            if self.resq_vr_cache is not None:
                ret.append("resq_vr_cache")
            return ret

        def _validate_tensor_fields(self):
            return

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> typing.Dict[str, torch.Tensor]:
        ret: typing.Dict[str, torch.Tensor] = {}
        for tn in params._tensor_fields():
            ret[f"_{tn}"] = getattr(params, tn)
        ret[""] = qdata
        return ret

    @classmethod
    def shape_from_scales(cls, weight: torch.Tensor, scales: typing.Dict[str, torch.Tensor]):
        col, resq_rank = scales["resq_vr"].shape
        row = weight.shape[0]
        return row, col

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> typing.Dict[str, typing.Any]:
        return {
            "requantize_source": qtensor
        }
    
    @classmethod
    def get_vr(cls, params: Params) -> torch.Tensor:
        if params.resq_vr_cache is not None: return params.resq_vr_cache
        return QuantizedTensor(params.resq_vr, TensorWiseINT8Layout.__name__, TensorWiseINT8Layout.Params(
            scale=params.resq_vr_scale, 
            orig_dtype=torch.bfloat16, 
            orig_shape=params.resq_vr.shape
        )).dequantize()

    @classmethod
    def postprocess_scales(cls, scales: typing.Dict[str, torch.Tensor]):
        resq_vr = scales["resq_vr"]
        resq_vr_scale = scales["resq_vr_scale"]
        ret = QuantizedTensor(resq_vr, TensorWiseINT8Layout.__name__, TensorWiseINT8Layout.Params(
            scale=resq_vr_scale, 
            orig_dtype=torch.bfloat16, 
            orig_shape=resq_vr.shape
        )).dequantize()
        scales["resq_vr_cache"] = ret
    
    @classmethod
    def get_vr_from_calib_act(cls, calib_act: torch.Tensor, rank: int = 64):
        X = calib_act.float()

        # 计算激活协方差矩阵的特征向量，提取方差最大的 rank=64 个正交基 Vr
        cov = (X.T @ X) / X.shape[0]
        _, eigvecs = torch.linalg.eigh(cov)
        Vr = eigvecs[:, -rank:].contiguous()  # [7168, 64]
        return Vr
    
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
            del kwargs["is_weight"]
            return cls.quantize_weight(tensor, **kwargs)
        raise RuntimeError(f"{cls.__name__} doesn't support quantize")
    
    # @classmethod
    # def quantize_weight_select_best(
    #     cls,
    #     tensor: torch.Tensor
    # ):
    #     ref = tensor
    #     values = [ ]
    #     diff_g = 1e300
    #     idx = -1
    #     for i, v in enumerate(values):
    #         diff = (v - ref).abs().max().item()
    #         assert diff < 0.5
    #         if diff < diff_g:
    #             idx = i
    #             diff_g = diff
    #     return idx, diff_g

    @classmethod
    def quantize_weight(
        cls,
        tensor: torch.Tensor,
        resq_vr: torch.Tensor,
        smooth_factor: torch.Tensor,
        convrot: bool = False,
        strict_orth_resq_vr: bool = True,
    ) -> typing.Tuple[torch.Tensor, Params]:
        if smooth_factor.dim() == 2 and smooth_factor.size(1) == 1:
            smooth_factor = smooth_factor.squeeze(dim=1)
        Vr = resq_vr.to(device=tensor.device)
        I = torch.eye(Vr.shape[1], device=Vr.device, dtype=Vr.dtype)
        Vr_to_1 = (Vr.T @ Vr - I).abs().max().item()
        if Vr_to_1 > 0.1 and not strict_orth_resq_vr:
            raise RuntimeError(f"resq_vr should be orthogonal but got {Vr_to_1}")
        if strict_orth_resq_vr:
            U, _, Vt = torch.linalg.svd(Vr.float(), full_matrices=False)
            Vr = (U @ Vt).to(dtype=Vr.dtype)

        Vr_qt = QuantizedTensor.from_float(Vr, TensorWiseINT8Layout.__name__, is_weight=True, per_channel=True)
        smooth_factor_inv = torch.div(1, smooth_factor)
        assert torch.isfinite(smooth_factor_inv).all().item(), "smooth_factor should not have 0 value"

        W_smooth = tensor * smooth_factor
        W_high = W_smooth @ Vr
        W_sub = W_smooth - W_high @ Vr.T
        if convrot:
            h = _build_hadamard(Vr.shape[1], W_high.device, W_high.dtype)
            W_high = _rotate_weight(W_high, h, Vr.shape[1])
        W_block = torch.cat((W_high, W_sub), dim=-1)

        W_qt = QuantizedTensor.from_float(W_block, "TensorCoreNVFP4Layout")
        W_qt_params: TensorCoreNVFP4Layout.Params = W_qt.params

        return W_qt._qdata, cls.Params(
            scale=W_qt_params.scale,
            orig_dtype=tensor.dtype,
            orig_shape=tensor.shape,
            block_scale=W_qt_params.block_scale,
            resq_vr=Vr_qt._qdata,
            resq_vr_scale=Vr_qt.params.scale,
            smooth_factor_inv=smooth_factor_inv,
            convrot=convrot,
        )
    
    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        col, resq_rank = params.resq_vr.shape
        row = qdata.shape[0]
        Vr = cls.get_vr(params)

        W_block = TensorCoreNVFP4Layout.dequantize(qdata, TensorCoreNVFP4Layout.Params(
            scale=params.scale,
            orig_dtype=params.orig_dtype,
            orig_shape=(row, col + resq_rank),
            block_scale=params.block_scale,
        ))
        W_high, W_sub = W_block.split([resq_rank, W_block.size(-1)-resq_rank], dim=1)
        if params.convrot:
            h = _build_hadamard(W_high.shape[1], W_high.device, dtype=torch.float32)
            W_high = _rotate_weight(W_high.float(), h, W_high.shape[1]).to(dtype=W_high.dtype)
        Wt = W_sub + W_high @ Vr.T
        assert Wt.shape == params.orig_shape, f"got unexpected shape: {Wt.shape} != {params.orig_shape}"
        return Wt * params.smooth_factor_inv
    
@register_layout_op(torch.ops.aten.linear.default, IQESmoothResqNVFP4)
def _handle_IQESmoothResqNVFP4_linear(qt, args, kwargs):
    input_tensor, weight = args[0], args[1]
    bias = args[2] if len(args) > 2 else None

    assert isinstance(input_tensor, torch.Tensor), f"wrong input_tensor type: {type(input_tensor)}"
    assert isinstance(weight, QuantizedTensor), f"wrong weight type: {type(weight)}"
    assert weight.layout_cls is IQESmoothResqNVFP4, f"weight should be IQESmoothResqNVFP4"

    params: IQESmoothResqNVFP4.Params = weight.params
    Vr = IQESmoothResqNVFP4.get_vr(params)

    orig_shape = input_tensor.shape
    X = input_tensor.reshape(-1, orig_shape[-1])
    # X_smooth = X * params.smooth_factor_inv
    # X_high = X_smooth @ Vr
    # X_sub = X_smooth - X_high @ Vr.T
    # 复用 X_smooth 的显存作为 X_sub，避免 X_high @ Vr.T 的临时张量
    X_sub = X * params.smooth_factor_inv
    X_high = X_sub @ Vr
    X_sub.addmm_(X_high, Vr.T, alpha=-1)
    if params.convrot:
        h = _build_hadamard(Vr.shape[1], device=X_high.device, dtype=X_high.dtype)
        X_high = _rotate_activation(X_high, h, Vr.shape[1])
    X_block = torch.cat((X_high, X_sub), dim=-1)
    
    X_qt = QuantizedTensor.from_float(X_block, "TensorCoreNVFP4Layout")
    W_qt = QuantizedTensor(weight._qdata, "TensorCoreNVFP4Layout", TensorCoreNVFP4Layout.Params(
        scale=params.scale,
        orig_dtype=params.orig_dtype,
        orig_shape=(params.orig_shape[0], params.orig_shape[1] + Vr.shape[1]),
        block_scale=params.block_scale,
    ))
    X_qt_param: TensorCoreNVFP4Layout.Params = X_qt.params
    W_qt_param: TensorCoreNVFP4Layout.Params = W_qt.params

    ret = IQENVFP4.fast_nvfp4_linear(
        X_qt._qdata,
        X_qt_param.block_scale,
        X_qt_param.scale,
        X_qt_param.orig_shape,
        W_qt._qdata,
        W_qt_param.block_scale,
        W_qt_param.scale,
        W_qt_param.orig_shape,
    )
    ret = ret[:X.shape[0]].reshape(*orig_shape[:-1], params.orig_shape[0])
    if bias is not None:
        ret.add_(bias)
    return ret

def register_to_comfy_kitchen(name: str = "IQESmoothResqNVFP4"):
    register_layout_class(name, IQESmoothResqNVFP4)

    comfy.quant_ops.QUANT_ALGOS[name] = {
        "storage_t": torch.int8,
        "parameters": set(IQESmoothResqNVFP4.Params.get_static_tensor_fields()),
        "comfy_tensor_layout": IQESmoothResqNVFP4.__name__,
        "quantize_input": False,
    }
