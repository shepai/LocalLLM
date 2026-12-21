"""Command line.

    ponder "your question"            ask once in the terminal
    ponder serve                      web page + API
    ponder discord                    Discord bot (@mention it)
    ponder persona init my-shep       copy SHEP's personality files to edit
    ponder --check                    is Ollama running, are the models pulled?

`shep` is an alias for `ponder`.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from . import __version__
from .config import DEFAULT_EFFORT, EFFORTS, Config, DrafterSpec
from .llm import LLMError, OllamaClient

SUBCOMMANDS = ("serve", "discord", "persona")


# --- shared options -------------------------------------------------------------
def _add_model_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("models and research")
    g.add_argument("-e", "--effort", choices=EFFORTS, default=os.environ.get("PONDER_EFFORT", DEFAULT_EFFORT),
                   help="how much time to spend: low (fast, one pass) · medium (default) · "
                        "high (full cross-checking) · extra (wider and deeper). Or set PONDER_EFFORT")
    g.add_argument("-m", "--model", default=Config.model, help="main model (default %(default)s)")
    g.add_argument("--fast-model", help="model for routing/planning/distilling")
    g.add_argument("--judge-model", help="model for cross-checking drafts")
    g.add_argument("--writer-model", help="model for the final answer")
    g.add_argument("--embed-model", help="embedding model for ranking, e.g. nomic-embed-text")
    g.add_argument("--drafters", help="comma list of role[:model], e.g. analyst,sceptic:gemma3:12b,synthesiser")
    g.add_argument("-r", "--rounds", type=int, help="max research rounds (overrides the effort level)")
    g.add_argument("--pages", type=int, help="pages read per round (overrides the effort level)")
    g.add_argument("--search", choices=["duckduckgo", "searxng"], default=Config.search_backend)
    g.add_argument("--searxng-url", default=Config.searxng_url)
    g.add_argument("--ollama-url", default=Config.ollama_url)
    g.add_argument("--ctx", type=int, default=Config.num_ctx, help="context length (num_ctx)")
    g.add_argument("--no-think", action="store_true", help="turn off the model's built-in thinking")
    g.add_argument("--persona", metavar="FILE", default=os.environ.get("PONDER_PERSONA"),
                   help="persona.toml (or its folder); default is the built-in SHEP")
    mode = g.add_mutually_exclusive_group()
    mode.add_argument("--research", action="store_true", help="always research")
    mode.add_argument("--direct", action="store_true", help="never research")


def _config_from(args: argparse.Namespace) -> Config:
    kwargs = dict(
        model=args.model,
        fast_model=args.fast_model,
        judge_model=args.judge_model,
        writer_model=args.writer_model,
        embed_model=args.embed_model,
        search_backend=args.search,
        searxng_url=args.searxng_url,
        ollama_url=args.ollama_url,
        num_ctx=args.ctx,
        think=not args.no_think,
        persona_path=args.persona,
        force_mode="research" if args.research else "direct" if args.direct else None,
    )
    # Only settings you actually typed override the effort preset.
    if args.rounds is not None:
        kwargs["max_rounds"] = max(1, args.rounds)
    if args.pages is not None:
        kwargs["pages_per_round"] = max(1, args.pages)
    if args.drafters:
        kwargs["drafters"] = _parse_drafters(args.drafters)
    return Config.from_effort(args.effort, **kwargs)


def _parse_drafters(spec: str) -> List[DrafterSpec]:
    out = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        role, _, model = item.partition(":")
        out.append(DrafterSpec(role=role, model=model or None))
    return out


def _load_persona(cfg: Config):
    from .persona import Persona

    try:
        return Persona.load(cfg.persona_path)
    except (OSError, ValueError) as e:
        sys.exit(f"ponder: couldn't load persona: {e}")


# --- ponder "question" ----------------------------------------------------------
def _ask_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ponder",
        description="Local research assistant on Ollama. Subcommands: serve, discord, persona.",
        epilog='examples:  ponder "why is the sky blue?"   ponder -e low "quick question"   ponder serve',
    )
    p.add_argument("question", nargs="*", help="the question")
    _add_model_options(p)
    p.add_argument("--trace", metavar="FILE", help="save a JSON trace of every step and LLM call")
    p.add_argument("-q", "--quiet", action="store_true", help="hide progress")
    p.add_argument("--check", action="store_true", help="check Ollama is running and models are pulled")
    p.add_argument("--version", action="version", version=f"ponder {__version__}")
    return p


def _check(cfg: Config) -> int:
    client = OllamaClient(cfg.ollama_url, timeout=10)
    try:
        have = client.list_models()
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    wanted = {cfg.model, cfg.fast_model, cfg.judge_model, cfg.writer_model, cfg.embed_model}
    wanted |= {d.model for d in cfg.drafters}
    wanted.discard(None)

    def present(name: str) -> bool:
        return name in have or (":" not in name and f"{name}:latest" in have)

    ok = True
    for name in sorted(wanted):
        if present(name):
            print(f"  ok       {name}")
        else:
            ok = False
            print(f"  missing  {name}   →  ollama pull {name}")
    persona = _load_persona(cfg)
    print(f"  persona  {persona.name} ({persona.source})")
    print(f"  effort   {cfg.describe()}")
    print("Ollama is running." if ok else "Pull the missing models, then try again.")
    return 0 if ok else 1


def _cmd_ask(argv: List[str]) -> int:
    from .agent import Researcher

    parser = _ask_parser()
    args = parser.parse_args(argv)
    cfg = _config_from(args)
    if args.check:
        return _check(cfg)
    question = " ".join(args.question).strip()
    if not question:
        parser.print_usage(sys.stderr)
        print('ponder: give a question, e.g.  ponder "what changed in python 3.13?"', file=sys.stderr)
        return 2

    def show(stage: str, message: str, _data: dict) -> None:
        print(f"  [{stage}] {message}", file=sys.stderr, flush=True)

    researcher = Researcher(cfg, persona=_load_persona(cfg), on_event=None if args.quiet else show)
    try:
        result = researcher.run(question)
    except LLMError as e:
        print(f"ponder: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        trace = getattr(researcher, "trace", None)
        if args.trace and trace is not None:
            trace.save(args.trace)
            print(f"  trace saved to {args.trace}", file=sys.stderr)

    print()
    print(result.format())
    if not args.quiet:
        print(f"\n({result.timing()})", file=sys.stderr)
    return 0


# --- ponder serve ---------------------------------------------------------------
def _cmd_serve(argv: List[str]) -> int:
    from .server import serve
    from .service import Assistant

    p = argparse.ArgumentParser(prog="ponder serve", description="Run the web page and API.")
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 = this computer only; 0.0.0.0 = your network (default %(default)s)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--token", default=os.environ.get("PONDER_TOKEN"),
                   help="access token visitors must enter (or set PONDER_TOKEN)")
    p.add_argument("--concurrent", type=int, default=1, help="questions run at once (default 1)")
    p.add_argument("-q", "--quiet", action="store_true", help="don't log each request")
    _add_model_options(p)
    args = p.parse_args(argv)
    cfg = _config_from(args)
    assistant = Assistant(cfg, persona=_load_persona(cfg), max_concurrent=args.concurrent)
    serve(assistant, args.host, args.port, args.token, args.quiet)
    return 0


# --- ponder discord -------------------------------------------------------------
def _cmd_discord(argv: List[str]) -> int:
    from .discord_bot import run_bot
    from .service import Assistant

    p = argparse.ArgumentParser(prog="ponder discord", description="Run the Discord bot.")
    p.add_argument("--token-env", default="DISCORD_TOKEN",
                   help="environment variable holding the bot token (default %(default)s)")
    p.add_argument("--no-dms", action="store_true", help="ignore direct messages")
    p.add_argument("--channels", help="comma list of channel ids to answer in (default: all)")
    p.add_argument("--concurrent", type=int, default=1, help="questions run at once (default 1)")
    _add_model_options(p)
    args = p.parse_args(argv)
    token = os.environ.get(args.token_env, "").strip()
    if not token:
        print(f"ponder: set your bot token first, e.g.  export {args.token_env}=...", file=sys.stderr)
        return 2
    channels = [int(c) for c in args.channels.split(",") if c.strip()] if args.channels else None
    cfg = _config_from(args)
    assistant = Assistant(cfg, persona=_load_persona(cfg), max_concurrent=args.concurrent)
    run_bot(assistant, token, history_messages=cfg.history_messages,
            respond_in_dms=not args.no_dms, allowed_channels=channels)
    return 0


# --- ponder persona -------------------------------------------------------------
def _cmd_persona(argv: List[str]) -> int:
    from .persona import Persona, init_persona

    p = argparse.ArgumentParser(prog="ponder persona", description="Manage personality files.")
    sub = p.add_subparsers(dest="action", required=True)
    i = sub.add_parser("init", help="copy SHEP's persona files into a folder to edit")
    i.add_argument("folder")
    s = sub.add_parser("show", help="show the style instructions a persona produces")
    s.add_argument("path", nargs="?", help="persona.toml or folder (default: built-in SHEP)")
    args = p.parse_args(argv)

    if args.action == "init":
        try:
            path = init_persona(args.folder)
        except FileExistsError as e:
            print(f"ponder: {e}", file=sys.stderr)
            return 1
        print(f"Created {path}\nEdit it, then run with:  --persona {path}")
        return 0
    persona = Persona.load(args.path)
    print(persona.voice())
    print(f"\n(knowledge: {len(persona.knowledge)} characters from {persona.source})")
    return 0


# --- entry point ----------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUBCOMMANDS:
        return {"serve": _cmd_serve, "discord": _cmd_discord, "persona": _cmd_persona}[argv[0]](argv[1:])
    return _cmd_ask(argv)


if __name__ == "__main__":
    raise SystemExit(main())
