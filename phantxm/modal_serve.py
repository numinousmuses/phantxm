"""Dedicated Modal H100 blind encrypted server for live thin-client inference.

Deploy with:
    modal deploy phantxm/modal_serve.py

Stop after use:
    modal app stop phantxm-serve
"""

from __future__ import annotations

import modal

from phantxm.modal_app import _setup_cuda_env, image, vol

app = modal.App("phantxm-serve")


@app.function(
    image=image,
    gpu="H100",
    timeout=600,
    scaledown_window=60,
    max_containers=1,
    volumes={"/vol": vol},
)
@modal.asgi_app()
def serve_qwen4b():
    """Live blind H100 encrypted server for Qwen 3.5 4B (scales to zero in 60s)."""
    _setup_cuda_env()
    from phantxm.runtime.server import create_fastapi_app

    return create_fastapi_app("/vol/bundles/Qwen3.5-4B", backend="cuda")
