import os
import re
import shutil

from safetensors.torch import load_file, save_file

SRC = "/tmp/pycharm_project_820/out_lora_company_v1"
DST = "/tmp/pycharm_project_820/out_lora_company_v1_text"

os.makedirs(DST, exist_ok=True)

src_file = os.path.join(SRC, "adapter_model.safetensors")
dst_file = os.path.join(DST, "adapter_model.safetensors")

tensors = load_file(src_file)

# Drop anything from the vision stack or mm projector
VISION_PATTERNS = (
    r"\bvision_tower\b",
    r"\bvision_model\b",
    r"\bvision_\b",
    r"\bmm_projector\b",
    r"\bmulti_modal\b",
)


def is_vision(key: str) -> bool:
    return any(re.search(p, key) for p in VISION_PATTERNS)


kept = {k: v for k, v in tensors.items() if not is_vision(k)}

print(f"Kept {len(kept)} / {len(tensors)} tensors (removed vision-related ones)")
save_file(kept, dst_file)

shutil.copy(os.path.join(SRC, "adapter_config.json"), os.path.join(DST, "adapter_config.json"))

print("Wrote:", dst_file)
