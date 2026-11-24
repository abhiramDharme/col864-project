"""Fast dependency check executed on Colab VM before installing."""
try:
    import datasets  # noqa: F401
    import sympy  # noqa: F401
    import torch  # noqa: F401
    import transformers  # noqa: F401
    import trl  # noqa: F401
    import vllm  # noqa: F401

    assert torch.cuda.is_available(), "CUDA not available"
    print("DEPS_OK", torch.cuda.get_device_name(0), flush=True)
except Exception as exc:
    print("DEPS_MISSING", repr(exc), flush=True)
