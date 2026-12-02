"""phantxm CLI: `phantxm build`, `phantxm serve`, `phantxm run`."""

from __future__ import annotations

from pathlib import Path
import click
from rich.console import Console

console = Console()


@click.group()
def main() -> None:
    """phantxm: a homomorphic compiler to run any LLM encrypted."""


@main.command()
@click.argument("model")
@click.option("--out", "-o", default=None, help="Output bundle directory")
@click.option("--no-lm-head", is_flag=True, help="Keep lm_head local instead of encrypted on server")
@click.option("--max-layers", type=int, default=None, help="Limit layers (for quick testing)")
def build(model: str, out: str | None, no_lm_head: bool, max_layers: int | None) -> None:
    """Compile any Hugging Face open-weight model into phantxm server + client bundles."""
    from phantxm.compiler.builder import build_bundle

    if out is None:
        safe_name = model.rstrip("/").split("/")[-1]
        out = f"./bundles/{safe_name}"

    console.print(f"[bold cyan]phantxm build[/bold cyan] -> {model}")
    bundle_path = build_bundle(
        model,
        out,
        include_lm_head=not no_lm_head,
        max_layers=max_layers,
    )
    console.print(f"[bold green]✔ Built bundle at[/bold green] {bundle_path}")


@main.command()
@click.argument("bundle_dir")
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8765, type=int)
@click.option("--backend", default="auto", type=click.Choice(["auto", "cuda", "cpu"]))
@click.option("--preset", default="2limb", type=click.Choice(["2limb", "3limb"]))
@click.option("--scheme", default="bsgs", type=click.Choice(["bsgs", "cheetah"]))
@click.option("--downlink-modswitch", is_flag=True, help="Compress 2-limb downlink CTs to 1-limb (30 KB/CT)")
def serve(bundle_dir: str, host: str, port: int, backend: str, preset: str, scheme: str, downlink_modswitch: bool) -> None:
    """Serve encrypted linear/MoE layers from a phantxm bundle over binary WebSocket/HTTP."""
    import uvicorn
    from phantxm.runtime.server import create_fastapi_app

    app = create_fastapi_app(
        bundle_dir, backend=backend, preset=preset, scheme=scheme, downlink_modswitch=downlink_modswitch
    )
    uvicorn.run(app, host=host, port=port, ws_max_size=256 * 1024 * 1024)


@main.command()
@click.argument("bundle_dir")
@click.option("--server", required=True, help="Server URL (ws://... or https://...)")
@click.option("--prompt", required=True, help="Prompt text (stays encrypted end-to-end)")
@click.option("--max-tokens", default=32, type=int)
@click.option("--preset", default="2limb", type=click.Choice(["2limb", "3limb"]))
@click.option("--scheme", default="bsgs", type=click.Choice(["bsgs", "cheetah"]))
@click.option("--moe-mode", default="oblivious", type=click.Choice(["oblivious", "decoy", "routed"]))
@click.option("--decoy-pool", default=32, type=int)
@click.option("--local-lm-head", is_flag=True)
@click.option("--chat/--no-chat", default=True, help="Apply model chat template when available")
def run(
    bundle_dir: str,
    server: str,
    prompt: str,
    max_tokens: int,
    preset: str,
    scheme: str,
    moe_mode: str,
    decoy_pool: int,
    local_lm_head: bool,
    chat: bool,
) -> None:
    """Run an encrypted prompt against a phantxm server."""
    from phantxm.runtime.client import PhantxmClient
    from phantxm.runtime.transport import HTTPTransport, WebSocketTransport

    if server.startswith(("http://", "https://")):
        transport = HTTPTransport(server)
    else:
        transport = WebSocketTransport(server)
    try:
        client = PhantxmClient(
            bundle_dir,
            transport,
            local_lm_head=local_lm_head,
            preset=preset,
            scheme=scheme,
            moe_mode=moe_mode,
            decoy_pool=decoy_pool,
        )
        formatted = prompt
        if chat and hasattr(client.tokenizer, "apply_chat_template"):
            try:
                formatted = client.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                formatted = client.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        text, metrics = client.generate(formatted, max_new_tokens=max_tokens)
        metrics["bytes_up_mb"] = round(transport.bytes_up / (1024 * 1024), 2)
        metrics["bytes_down_mb"] = round(transport.bytes_down / (1024 * 1024), 2)
        metrics["net_ms_total"] = round(transport.net_ms_total, 1)
        metrics["rpcs"] = transport.rpc_count
        console.print(f"\n[bold green]Encrypted Output:[/bold green]\n{text}\n")
        console.print(f"[dim]{metrics}[/dim]")
    finally:
        transport.close()
