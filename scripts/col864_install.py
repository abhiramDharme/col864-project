"""Install CUDA reasoning/RLVR stack on a fresh Colab A100 VM."""
import subprocess
import sys

cmd = [
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    "vllm",
    "sympy",
    "matplotlib",
    "trl",
    "datasets",
    "accelerate",
]
print("INSTALL_START", flush=True)
subprocess.run(cmd, check=True)
print("INSTALL_OK", flush=True)
