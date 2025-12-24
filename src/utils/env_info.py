import sys
import torch
import platform
import json

def get_env_info():
    info = {
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "os": platform.system(),
        "os_release": platform.release(),
        "processor": platform.processor()
    }
    if info["cuda_available"]:
        info["cuda_version"] = torch.version.cuda
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info

def save_env_info(path: str):
    info = get_env_info()
    with open(path, 'w') as f:
        json.dump(info, f, indent=4)
