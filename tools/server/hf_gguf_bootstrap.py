#!/usr/bin/env python3
"""Install missing converter dependencies inside the isolated 0o environment."""

import importlib.util
import subprocess
import sys


def have(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def pip_install(*packages, index_url=None):
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
    ]
    if index_url:
        command.extend(("--index-url", index_url))
    command.extend(packages)
    subprocess.run(command, check=True)


if not have("torch"):
    print("hf-gguf: installing the CPU PyTorch wheel (one-time setup)", flush=True)
    pip_install("torch>=2.6", index_url="https://download.pytorch.org/whl/cpu")

packages = []
if not have("numpy"):
    packages.append("numpy>=1.26,<3")
if not have("huggingface_hub"):
    packages.append("huggingface_hub>=0.26")
if not have("transformers"):
    packages.append("transformers==4.57.6")
if not have("safetensors"):
    packages.append("safetensors>=0.4")
if not have("sentencepiece"):
    packages.append("sentencepiece>=0.1.98,<0.3")
if not have("google.protobuf"):
    packages.append("protobuf>=4.21,<5")

if packages:
    print("hf-gguf: installing missing Python conversion dependencies (one-time setup)", flush=True)
    pip_install(*packages)

missing = [
    name
    for name in ("torch", "numpy", "huggingface_hub", "transformers", "safetensors")
    if not have(name)
]
if missing:
    raise RuntimeError("converter dependencies are still missing: " + ", ".join(missing))
