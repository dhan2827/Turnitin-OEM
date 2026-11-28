"""Run a tiny tensor and module forward pass on the local CUDA device."""

import json
import sys

import torch


def smoke():
    metadata = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                "cuda_available": torch.cuda.is_available()}
    if not metadata["cuda_available"]:
        print(json.dumps(metadata))
        raise ValueError("CUDA is unavailable in the training environment")
    if torch.__version__ != "2.8.0+cu126" or torch.version.cuda != "12.6":
        raise ValueError("Training environment has an unexpected Torch CUDA build")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    with torch.inference_mode():
        tensor = torch.ones((2, 2), device=device)
        result = tensor @ tensor
        layer = torch.nn.Linear(2, 2, bias=False, device=device).eval()
        layer.weight.copy_(tensor)
        output = layer(tensor)
        torch.cuda.synchronize(device)
        if not torch.equal(result, output) or not torch.all(result == 2).item():
            raise ValueError("Unexpected CUDA tensor or forward-pass result")
    print(json.dumps({**metadata, "gpu": properties.name, "capability": [properties.major, properties.minor],
                      "vram_total_mib": total // 2**20, "vram_free_mib_before_test": free // 2**20,
                      "fp32_forward": "pass"}))


if __name__ == "__main__":
    try:
        smoke()
    except (RuntimeError, ValueError) as error:
        print(f"GPU smoke failed: {error}", file=sys.stderr)
        sys.exit(1)
