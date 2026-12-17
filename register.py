import comfy.model_management
import comfy.ops
import typing
import json
import torch
import logging
from comfy_kitchen.tensor import register_layout_class as ck_register_layout_class
from comfy_kitchen.tensor import register_layout_op as register_layout_op
from comfy_kitchen.tensor import QuantizedTensor, get_layout_class
import comfy.quant_ops
import comfy.memory_management

StateDictType = typing.Dict[str, torch.Tensor]
StateKeys = typing.List[str]
# self: nn.Module, layer_conf: typing.Dict[str, typing.Any], state_dict: StateDictType, prefix: str, missing_keys: StateKeys, device: str, dtype: torch.dtype
LoadFromStateDictCallbackType = typing.Callable[[torch.nn.Module, typing.Dict[str, typing.Any], StateDictType, str, StateKeys, str, torch.dtype], typing.Optional[StateKeys]]
_load_funcs: typing.Dict[str, LoadFromStateDictCallbackType] = {}
_skip_requant: typing.List[str] = []

OwnQuantClass: typing.List[str] = []

class PatchedCastBiasWeightContext(comfy.ops.CastBiasWeightContext):
	def __init__(self, *args, **kwargs):
		self.slf = args[0] if len(args) else None

		if self.slf is not None and isinstance(self.slf.weight, QuantizedTensor) and self.slf.weight.layout_cls.__name__ in _skip_requant:
			kwargs["want_requant"] = False
			if True:
				device = args[1].device if len(args) >= 2 else kwargs.get("device")
				offloadable = False and kwargs.get("offloadable")
				if offloadable and (device != self.slf.weight.device or (self.slf.bias is not None and device != self.slf.bias.device)):
					offload_stream = comfy.model_management.get_offload_stream(device)
				else:
					offload_stream = None
					
				bias = None
				weight = None

				from comfy.cli_args import args as comfy_args
				if offload_stream is not None and not comfy_args.cuda_malloc:
					cast_buffer_size = comfy.memory_management.vram_aligned_size([ self.slf.weight, self.slf.bias ])
					cast_buffer = comfy.model_management.get_cast_buffer(offload_stream, device, cast_buffer_size, self.slf)
					#The streams can be uneven in buffer capability and reject us. Retry to get the other stream
					if cast_buffer is None:
						offload_stream = comfy.model_management.get_offload_stream(device)
						cast_buffer = comfy.model_management.get_cast_buffer(offload_stream, device, cast_buffer_size, self.slf)
					params = comfy.memory_management.interpret_gathered_like([ self.slf.weight, self.slf.bias ], cast_buffer)
					weight = params[0]
					bias = params[1]
				
				non_blocking = comfy.model_management.device_supports_non_blocking(device)
				weight_has_function = len(self.slf.weight_function) > 0
				bias_has_function = len(self.slf.bias_function) > 0

				weight = comfy.model_management.cast_to(self.slf.weight, None, device, non_blocking=non_blocking, copy=weight_has_function, stream=offload_stream, r=weight)

				if self.slf.bias is not None:
					bias = comfy.model_management.cast_to(self.slf.bias, None, device, non_blocking=non_blocking, copy=bias_has_function, stream=offload_stream, r=bias)

				# comfy.model_management.sync_stream(device, offload_stream)

				assert self.slf.bias is None
				# if self.bias is not None:
				# 	bias = bias.to(dtype=bias_dtype)
				# 	for f in s.bias_function:
				# 		bias = f(bias)

				dtype = kwargs.get("dtype")
				if weight_has_function or weight.dtype != dtype:
					weight = weight.to(dtype=dtype)
					if isinstance(weight, QuantizedTensor):
						weight = weight.dequantize()
					for f in self.slf.weight_function:
						weight = f(weight)

				self.state = (weight, bias, None) if offloadable else (weight, bias)
				return

		self.state = (None, None) if self.slf is None else comfy.ops.cast_bias_weight(*args, **kwargs)

_orig_mixed_precision_ops = comfy.ops.mixed_precision_ops
def general_loader(module: torch.nn.Module, layer_config: typing.Dict[str, typing.Any], state_dict: StateDictType, prefix: str, missing_keys: StateKeys, device: str, dtype: torch.dtype) -> typing.Optional[StateKeys]:
	manually_loaded_keys: typing.List[str] = []
	def pop_tensor(name: str, dtype: typing.Optional[torch.dtype] = None):
		for key in [f"{prefix}{name}", f"{prefix}_{name}"]:
			v = state_dict.pop(key, None)
			if v is not None:
				v = v.to(device=device)
				if dtype is not None:
					v = v.view(dtype=dtype)
				manually_loaded_keys.append(key)
				return v
		return None
	
	weight = pop_tensor("weight")
	assert weight is not None, f"Require weight for layer {prefix}"
	
	scales: typing.Dict[str, torch.Tensor] = {}
	quant_config = comfy.quant_ops.QUANT_ALGOS[layer_config["format"]]
	optional_parameters = quant_config.get("optional_parameters", set())
	for tn in quant_config["parameters"]:
		tensor = pop_tensor("weight_" + tn)
		if tensor is None:
			assert tn in optional_parameters, f"Require {tn} for layer {prefix}"
		else:
			scales[tn] = tensor
	assert len(scales) > 0, f"expect has scales for layer {prefix}"

	layout_class_name = quant_config["comfy_tensor_layout"]
	layout_class = get_layout_class(layout_class_name)
	if hasattr(layout_class, "postprocess_scales"):
		layout_class.postprocess_scales(scales)
	param_extra = { k: v for k, v in layer_config.items() if k != 'format' }
	params = layout_class.Params(
		orig_dtype=layer_config.get("orig_dtype", torch.bfloat16),
		orig_shape=layout_class.shape_from_scales(weight, scales),
		**scales,
		**param_extra,
	)
	module.weight = torch.nn.Parameter(
		QuantizedTensor(weight.to(device=device), layout_class_name, params),
		requires_grad=False,
	)
	return manually_loaded_keys

def patched_mixed_precision_ops(quant_config={}, compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[]):
	mixed_precision_ops = _orig_mixed_precision_ops(quant_config, compute_dtype, full_precision_mm, disabled)
	class PatchedMixedPrecisionOpsLinear(mixed_precision_ops.Linear):
		def _load_from_state_dict(self, *args):
			state_dict = args[0]
			prefix = args[1]
			missing_keys = args[4]
			comfy_quant_name = f"{prefix}comfy_quant"
			if comfy_quant_name in state_dict:
				layer_conf = json.loads(state_dict[comfy_quant_name].numpy().tobytes())
				quant_format = layer_conf.get("format", None)
				layout_type = get_layout_class(comfy.quant_ops.QUANT_ALGOS[quant_format]["comfy_tensor_layout"])
				load_func: typing.Optional[LoadFromStateDictCallbackType] = None
				if quant_format not in _load_funcs and hasattr(layout_type, "shape_from_scales"):
					load_func = general_loader
				elif quant_format in _load_funcs:
					load_func = _load_funcs[quant_format]
				if load_func is not None:
					state_dict.pop(comfy_quant_name)
					self.quant_format = quant_format
					self.layout_type = comfy.quant_ops.QUANT_ALGOS[quant_format]["comfy_tensor_layout"]
					manually_loaded_keys = load_func(
						self,
						layer_conf,
						args[0],
						args[1],
						args[4],
						self.factory_kwargs["device"],
						self.factory_kwargs["dtype"],
					)
					if manually_loaded_keys:
						torch.nn.Module._load_from_state_dict(self, *args)
						for key in manually_loaded_keys:
							if key in missing_keys:
								missing_keys.remove(key)
						return
				if quant_format in OwnQuantClass and load_func is None:
					raise RuntimeError(f"Detect no load_func for custom format {quant_format}")

			super()._load_from_state_dict(*args)
	
		def forward_comfy_cast_weights(self, input, compute_dtype=None, want_requant=False, weight_only_quant=False):
			return super().forward_comfy_cast_weights(input, compute_dtype, want_requant, weight_only_quant)

	mixed_precision_ops.Linear = PatchedMixedPrecisionOpsLinear
	return mixed_precision_ops

def apply_register():
	comfy.ops.mixed_precision_ops = patched_mixed_precision_ops
	comfy.ops.CastBiasWeightContext = PatchedCastBiasWeightContext
	logging.info("[ComfyUI-IceQuantE] Patched mixed_precision_ops, CastBiasWeightContext")

def add_load_from_state_dict_func(quant_format: str, callback: LoadFromStateDictCallbackType):
	global _load_funcs
	_load_funcs[quant_format] = callback

def add_skip_requant_class(cls):
	_skip_requant.append(cls.__name__)

def register_layout_class(name: str, cls):
	global OwnQuantClass
	ck_register_layout_class(name, cls)
	OwnQuantClass.append(name)
	logging.info(f"[ComfyUI-IceQuantE] Add {cls.__name__} as {name}")
