from pathlib import Path
from .register import apply_register
from .IQENVFP4 import register_to_comfy_kitchen as register_IQENVFP4_to_comfy_kitchen
from .IQEQKVNVFP4 import register_to_comfy_kitchen as register_IQEQKVNVFP4_to_comfy_kitchen
from .IQESVDQuantFP8NVFP4 import register_to_comfy_kitchen as register_IQESVDQuantFP8NVFP4_to_comfy_kitchen
from .IQESmoothResqNVFP4 import register_to_comfy_kitchen as register_IQESmoothResqNVFP4_to_comfy_kitchen

NODE_CLASS_MAPPINGS = {

}

NODE_DISPLAY_NAME_MAPPINGS = {

}

is_applied = False
def register_to_comfy_kitchen():
    global is_applied
    if is_applied: return
    is_applied = True
    
    apply_register()
    register_IQENVFP4_to_comfy_kitchen()
    register_IQEQKVNVFP4_to_comfy_kitchen()
    register_IQESVDQuantFP8NVFP4_to_comfy_kitchen()
    register_IQESmoothResqNVFP4_to_comfy_kitchen()

if Path(__file__).parent.parent.name == "custom_nodes": # auto register in ComfyUI
    register_to_comfy_kitchen()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
