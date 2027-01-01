"""Extract only the inference tensors from the verified training checkpoint."""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

SOURCE = "16f65e67558de1e016afec864b3ac9e34514fe65b36e3bf2a6eeed42387ff501"
SIGNATURE = "4e855aaafc69d00c821ccc448b2e217f9f3c87f7741398bdd6b5406831f70141"


def export(source, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Expected GLR-SCAS-final-v1, step 30000")
    q = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if q["step"] != 30000 or q["plan"]["arch"] != "GLR-SCAS-final-v1":
        raise ValueError("Unexpected checkpoint")
    tensors = {}
    digest = hashlib.sha256()
    for group in ("model", "projection", "bridge"):
        for key, tensor in q[group].items():
            tensors[f"{group}.{key}"] = tensor.contiguous()
            digest.update(tensor.contiguous().numpy().tobytes())
    if digest.hexdigest() != SIGNATURE or q["signature"] != SIGNATURE:
        raise ValueError("Parameter signature mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output), metadata={"signature": SIGNATURE, "step": "30000"})
    print(output.name, output.stat().st_size, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
