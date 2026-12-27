"""Command line.

    ponder "your question"            ask once in the terminal
    ponder -i notes/ -o out/ "..."    with files in, files out
    ponder gui                        desktop app
    ponder --mode cad "a servo bracket"   use a chat mode (chat, cad, code, research)
    ponder models [pull [--lite]]     see / download each mode's models
    ponder modes init                 copy modes.toml to ~/.shep to edit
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

SUBCOMMANDS = ("serve", "discord", "persona", "gui", "models", "modes", "site-page")


# --- shared options -------------------------------------------------------------
def _add_model_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("models and research")
    g.add_argument("--mode", default=os.environ.get("PONDER_MODE"),
                   help="chat mode: chat, cad (3D design), code, research (see `shep models`)")
    g.add_argument("-e", "--effort", choices=EFFORTS, default=os.environ.get("PONDER_EFFORT"),
                   help="how much time to spend: low (fast, one pass) · medium · high (full "
                        "cross-checking) · extra (wider and deeper). Default: the mode's own. Or set PONDER_EFFORT")
    g.add_argument("-m", "--model", help="main model (default: the mode's, see `shep models`)")
    g.add_argument("--fast-model", help="model for routing/planning/distilling")
    g.add_argument("--judge-model", help="model for cross-checking drafts")
    g.add_argument("--writer-model", help="model for the final answer")
    g.add_argument("--embed-model", help="embedding model for ranking, e.g. nomic-embed-text")
    g.add_argument("--vision-model", help="model that checks 3D renders, e.g. qwen3-vl:8b")
    g.add_argument("--drafters", help="comma list of role[:model], e.g. analyst,sceptic:gemma3:12b,synthesiser")
    g.add_argument("-r", "--rounds", type=int, help="max research rounds (overrides the effort level)")
    g.add_argument("--pages", type=int, help="pages read per round (overrides the effort level)")
    g.add_argument("--search", choices=["duckduckgo", "searxng"], default=Config.search_backend)
    g.add_argument("--searxng-url", default=Config.searxng_url)
    g.add_argument("--ollama-url", default=Config.ollama_url)
    g.add_argument("--ctx", type=int, help="context length (num_ctx); default: the mode's (Chat 8192, others 16384)")
    g.add_argument("--no-think", action="store_true", help="turn off the model's built-in thinking")
    g.add_argument("--persona", metavar="FILE", default=os.environ.get("PONDER_PERSONA"),
                   help="persona.toml (or its folder); default is the built-in SHEP")
    mode = g.add_mutually_exclusive_group()
    mode.add_argument("--research", action="store_true", help="always research")
    mode.add_argument("--direct", action="store_true", help="never research")


def _config_from(args: argparse.Namespace) -> Config:
    explicit = {role for role in ("model", "fast_model", "judge_model", "writer_model", "vision_model")
                if getattr(args, role, None)}
    if args.ctx:
        explicit.add("num_ctx")
    kwargs = dict(
        model=args.model or Config.model,
        fast_model=args.fast_model,
        judge_model=args.judge_model,
        writer_model=args.writer_model,
        embed_model=args.embed_model,
        vision_model=args.vision_model,
        explicit_models=frozenset(explicit),
        search_backend=args.search,
        searxng_url=args.searxng_url,
        ollama_url=args.ollama_url,
        num_ctx=args.ctx or Config.num_ctx,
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
    f = p.add_argument_group("files")
    f.add_argument("-i", "--input", action="append", default=[], metavar="PATH",
                   help="file or folder to give SHEP as context (repeat for more)")
    f.add_argument("-o", "--output", metavar="FOLDER",
                   help="let SHEP write files, saved into this folder")
    f.add_argument("--force", action="store_true", help="overwrite existing files in the output folder")
    f.add_argument("-w", "--workspace", metavar="FOLDER",
                   help="folder where SHEP writes and runs code (default: a new one in ~/.shep/workspaces)")
    _add_model_options(p)
    p.add_argument("--trace", metavar="FILE", help="save a JSON trace of every step and LLM call")
    p.add_argument("-q", "--quiet", action="store_true", help="hide progress")
    p.add_argument("-v", "--verbose", action="store_true", help="list every step instead of one status line")
    p.add_argument("--check", action="store_true", help="check Ollama is running and models are pulled")
    p.add_argument("--version", action="version", version=f"ponder {__version__}")
    return p


def _models_table(cfg: Config, mode_id: Optional[str] = None) -> int:
    """What's downloaded, and which models each mode will use."""
    from .modes import ROLES, load_modes, resolve
    client = OllamaClient(cfg.ollama_url, timeout=10)
    try:
        have = client.list_models()
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    modes = load_modes()
    from .gpu import detect_vram_gb, fits, need_gb
    vram = detect_vram_gb()
    try:
        sizes = client.model_sizes()
    except LLMError:
        sizes = {}
    print(f"GPU memory: {vram:.0f} GB" if vram else "GPU memory: unknown (no NVIDIA GPU found; set SHEP_VRAM_GB to tell SHEP)")
    def mark(name: Optional[str]) -> str:
        if not name:
            return "—"
        ok = name in have or (":" not in name and f"{name}:latest" in have)
        return f"{'✓' if ok else '✗'} {name}"
    missing_any = False
    for mode in modes.modes.values():
        if mode_id and mode.id != mode_id:
            continue
        res = resolve(mode, have)
        state = {"full": "using full models", "mid": "using mid models", "lite": "using lite models",
                 "mixed": "using a mix of tiers", "older": "using models from an older SHEP version",
                 "missing": "models missing"}.get(res.tier, res.tier)
        print(f"\n{mode.name} ({mode.id}) — {state}")
        print(f"  {'role':<13}{'full':<24}{'mid':<22}{'lite':<20}using")
        for role in ROLES:
            if mode.full.get(role) or mode.mid.get(role) or mode.lite.get(role):
                used = res.models.get(role, "—")
                tag = res.tiers.get(role, "")
                used = f"{used} ({tag})" if tag in ("older", "missing") else used
                print(f"  {role:<13}{mark(mode.full.get(role)):<24}{mark(mode.mid.get(role)):<22}"
                      f"{mark(mode.lite.get(role)):<20}{used}")
        if res.missing:
            missing_any = True
            print("  needs: " + "  ".join(f"ollama pull {m}" for m in res.missing))
        ctx = mode.num_ctx or cfg.num_ctx
        main_fast = [res.models.get("model"), res.models.get("fast_model")]
        need = need_gb([m for m in main_fast if m], ctx, sizes)
        if vram and need is not None:
            if fits([m for m in main_fast if m], ctx, vram, sizes):
                print(f"  fits on your GPU (~{need:.1f} GB with {ctx // 1024}K context)")
            else:
                main = res.models.get("model")
                one = need_gb([main], ctx, sizes) if main else None
                if one is not None and one <= vram * 0.95:
                    print(f"  ~{need:.1f} GB together, more than your {vram:.0f} GB: SHEP will use "
                          f"{res.models['model']} for every step so nothing swaps (~{one:.1f} GB)")
                elif res.tiers.get("model") in ("mid", "lite"):
                    print(f"  ~{need:.1f} GB with {ctx // 1024}K context: a little over your {vram:.0f} GB, so a "
                          f"part may run on the CPU. A smaller context helps: shep serve --ctx 8192")
                else:
                    print(f"  ~{need:.1f} GB: bigger than your {vram:.0f} GB GPU, so part runs on the CPU "
                          f"(slow). Smaller models fit better: shep models pull --mid  (or --lite)")
    print(f"\n(modes from {modes.source})")
    if missing_any:
        print("Download everything with:  shep models pull   (or --mid for ~12 GB GPUs, --lite for smaller)")
    return 0


def _check(cfg: Config) -> int:
    code = _models_table(cfg)
    if code:
        return code
    persona = _load_persona(cfg)
    print(f"persona  {persona.name} ({persona.source})")
    from .cad import find_openscad
    scad = find_openscad()
    print(f"openscad {scad or 'not found — install it from https://openscad.org for 3D design mode'}")
    from .mesh import PythonMesh
    pm = PythonMesh()
    print("python   " + ("manifold3d found: 3D design can write Python and edit STL files" if pm.available and pm.has_manifold
                         else "numpy only: STL edits work on raw triangles; for solids and booleans: pip install manifold3d"
                         if pm.available else "numpy/manifold3d not found — for Python designs and STL editing: "
                         "pip install manifold3d numpy"))
    from .runner import enabled as run_enabled
    print("run code " + ("on: SHEP can write and run Python, pip and venvs in a project folder (SHEP_RUN_CODE=0 turns "
                         "it off)" if run_enabled() else "off (SHEP_RUN_CODE=0)"))
    from .models_online import thingiverse_token
    print("models   finds existing models on Printables, " + ("Thingiverse (token set) " if thingiverse_token() else "")
          + "and web pages that link STL files")
    return 0


def _cmd_models(argv: List[str]) -> int:
    p = argparse.ArgumentParser(prog="ponder models", description="See and download each mode's models.")
    p.add_argument("action", nargs="?", choices=["list", "pull"], default="list")
    p.add_argument("--mid", action="store_true", help="pull the mid models, sized for ~12 GB GPUs")
    p.add_argument("--lite", action="store_true", help="pull the lite (smallest) models instead of the full ones")
    p.add_argument("--both", action="store_true", help="pull both full and lite models")
    p.add_argument("--mode", help="only this mode")
    p.add_argument("--ollama-url", default=Config.ollama_url)
    args = p.parse_args(argv)
    cfg = Config(ollama_url=args.ollama_url)
    if args.action == "list":
        return _models_table(cfg, args.mode)
    from .modes import load_modes
    modes = load_modes()
    if args.mode and args.mode not in modes.modes:
        print(f"ponder: no mode {args.mode!r}; modes are {', '.join(modes.ids())}", file=sys.stderr)
        return 2
    tier = "both" if args.both else ("lite" if args.lite else ("mid" if args.mid else "full"))
    names = modes.models_to_pull(tier, args.mode)
    client = OllamaClient(cfg.ollama_url, timeout=30)
    try:
        have = set(client.list_models())
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    todo = [n for n in names if n not in have and f"{n}:latest" not in have]
    if not todo:
        print(f"All {tier} models are already downloaded.")
        return 0
    print(f"Pulling {len(todo)} model(s): {', '.join(todo)}")
    for name in todo:
        last = [""]
        def progress(status: str, done: int, total: int) -> None:
            line = f"  {name}: {status}" + (f" {done / 1e9:.1f}/{total / 1e9:.1f} GB" if total else "")
            if line != last[0]:
                print("\r" + line.ljust(70), end="", flush=True)
                last[0] = line
        try:
            client.pull(name, progress)
            print(f"\r  {name}: done".ljust(72))
        except LLMError as e:
            print(f"\n  {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\nStopped. Run the same command again to carry on.", file=sys.stderr)
            return 130
    return 0


def _cmd_modes(argv: List[str]) -> int:
    from .modes import init_modes, load_modes
    p = argparse.ArgumentParser(prog="ponder modes", description="Chat modes.")
    p.add_argument("action", nargs="?", choices=["list", "init"], default="list")
    args = p.parse_args(argv)
    if args.action == "init":
        try:
            path = init_modes()
        except FileExistsError as e:
            print(f"ponder: {e}", file=sys.stderr)
            return 1
        print(f"Created {path}. Edit it; SHEP uses it from now on (delete it to go back to the defaults).")
        return 0
    modes = load_modes()
    for m in modes.modes.values():
        star = " (default)" if m.id == modes.default else ""
        print(f"{m.id:<10}{m.name}{star} — {m.description}")
    print(f"\n(from {modes.source})")
    return 0


def _cmd_ask(argv: List[str]) -> int:
    from .service import Assistant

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

    console = Console(verbose=args.verbose, quiet=args.quiet)

    from .files import FileError, describe_inputs, load_inputs

    inputs = []
    if args.input:
        try:
            inputs = load_inputs(args.input)
        except FileError as e:
            print(f"ponder: {e}", file=sys.stderr)
            return 2
        if not inputs:
            print("ponder: none of the inputs contained readable text", file=sys.stderr)
            return 2
        if not args.quiet:
            print("  [files] attached:\n" + "\n".join("    " + l for l in describe_inputs(inputs).splitlines()[:30]),
                  file=sys.stderr)

    assistant = Assistant(cfg, persona=_load_persona(cfg))
    if args.mode and args.mode not in assistant.modes.modes:
        print(f"ponder: no mode {args.mode!r}; modes are {', '.join(assistant.modes.ids())}", file=sys.stderr)
        return 2
    try:
        from .store import ChatStore
        result = assistant.ask(question, on_event=console.event, files=inputs,
                               output=bool(args.output), mode=args.mode, effort=None,
                               on_token=console.token, personality=ChatStore().settings().get("personality"),
                               workspace=__import__("pathlib").Path(args.workspace).expanduser()
                               if args.workspace else None)
    except LLMError as e:
        console.clear()
        print(f"ponder: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        console.clear()
        return 130
    console.clear()
    if args.trace and result.trace is not None:
        result.trace.save(args.trace)
        print(f"  trace saved to {args.trace}", file=sys.stderr)
    if result.files and not args.output:
        args.output = "."  # design mode always produces files: save them here

    if console.streamed:
        print()                       # the answer is already on screen
        if result.sources:
            print("\n" + result.sources_text())
    else:
        print()
        print(result.format())
    if args.output:
        if result.files:
            try:
                written = result.save_files(args.output, force=args.force)
            except FileError as e:
                print(f"\nponder: {e}", file=sys.stderr)
                return 1
            print(f"\nWrote {len(written)} file(s) to {args.output}:")
            for w in written:
                print(f"  {w}")
        else:
            print("\n(no files were written)", file=sys.stderr)
        for problem in result.file_problems:
            print(f"  warning: {problem}", file=sys.stderr)
    if not args.quiet:
        print(f"\n({result.timing()})", file=sys.stderr)
    return 0


class Console:
    """Terminal progress: one status line that updates in place (or every step with -v), then
    the answer streamed underneath it as it's written."""

    def __init__(self, verbose: bool = False, quiet: bool = False):
        self.verbose, self.quiet = verbose, quiet
        self.streamed = False
        self._status = False
        self.tty = sys.stderr.isatty()

    def _width(self) -> int:
        import shutil
        return max(40, shutil.get_terminal_size((100, 20)).columns - 1)

    def clear(self) -> None:
        if self._status:
            sys.stderr.write("\r" + " " * self._width() + "\r")
            sys.stderr.flush()
            self._status = False

    def event(self, stage: str, message: str, data: dict) -> None:
        if self.quiet:
            return
        t = data.get("t")
        line = (f"[{t:5.1f}s] " if isinstance(t, (int, float)) else "") + f"{stage}: {message}"
        important = stage == "models"
        if self.streamed:
            if important or self.verbose:
                print(f"\n  {line}", file=sys.stderr, flush=True)
            return
        if self.verbose or important or not self.tty:
            self.clear()
            print(f"  {line}", file=sys.stderr, flush=True)
            return
        sys.stderr.write("\r  " + line[: self._width() - 2].ljust(self._width() - 2))
        sys.stderr.flush()
        self._status = True

    def token(self, text: str, reset: bool) -> None:
        if not self.streamed:
            self.clear()
            print(file=sys.stdout)
            self.streamed = True
        if reset:
            sys.stdout.write("\n")   # can't un-print: start the cleaned answer on a fresh line
        sys.stdout.write(text)
        sys.stdout.flush()


# --- ponder serve ---------------------------------------------------------------
def _cmd_serve(argv: List[str]) -> int:
    from .server import serve
    from .service import Assistant

    from .share import DEFAULT_SITE

    p = argparse.ArgumentParser(
        prog="shep serve", description="Run the web page and API, and print a SHEP address to paste into "
        "the SHEP page on shepai.github.io.")
    p.add_argument("--lan", action="store_true", help="also reachable from your home network (same as --host 0.0.0.0)")
    p.add_argument("--tunnel", action="store_true",
                   help="also get a public https address through a Cloudflare quick tunnel (needs cloudflared)")
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 = this computer only; 0.0.0.0 = your network (default %(default)s)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--token", default=os.environ.get("PONDER_TOKEN"),
                   help="access key (default: made once and kept in ~/.shep/server_key; or set PONDER_TOKEN)")
    p.add_argument("--new-key", action="store_true", help="make a new access key (old saved addresses stop working)")
    p.add_argument("--site", default=os.environ.get("SHEP_SITE", DEFAULT_SITE),
                   help="website whose SHEP page may connect (default %(default)s)")
    p.add_argument("--no-site", action="store_true", help="only this server's own page may use the API")
    p.add_argument("--allow-origin", action="append", default=[], metavar="URL",
                   help="another site that may connect (repeatable)")
    p.add_argument("--concurrent", type=int, default=1, help="questions run at once (default 1)")
    p.add_argument("--max-upload-mb", type=int, default=200, help="largest file the page can attach (default %(default)s MB)")
    p.add_argument("--keep-days", type=int, default=None,
                   help="days to keep the files SHEP writes before clearing them out (default 30, or SHEP_KEEP_DAYS)")
    p.add_argument("-q", "--quiet", action="store_true", help="don't log each request")
    _add_model_options(p)
    args = p.parse_args(argv)
    if args.lan and args.host == "127.0.0.1":
        args.host = "0.0.0.0"
    cfg = _config_from(args)
    assistant = Assistant(cfg, persona=_load_persona(cfg), max_concurrent=args.concurrent)
    try:
        serve(assistant, args.host, args.port, args.token, args.quiet,
              site=None if args.no_site else args.site, origins=args.allow_origin,
              tunnel=args.tunnel, new_key=args.new_key, max_upload_mb=args.max_upload_mb,
              keep_days=args.keep_days)
    except OSError as e:
        print(f"Couldn't start the server on port {args.port}: {e}. Is SHEP already running? "
              f"Try --port {args.port + 1}.", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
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
            respond_in_dms=not args.no_dms, allowed_channels=channels, default_mode=args.mode)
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


# --- ponder gui -----------------------------------------------------------------
def _cmd_gui(argv: List[str]) -> int:
    p = argparse.ArgumentParser(prog="ponder gui", description="Desktop app.")
    _add_model_options(p)
    args = p.parse_args(argv)
    cfg = _config_from(args)
    from .gui import run_gui

    return run_gui(cfg, _load_persona(cfg))


# --- entry point ----------------------------------------------------------------
# --- shep site-page -------------------------------------------------------------
def _cmd_site_page(argv: List[str]) -> int:
    from .share import site_page

    p = argparse.ArgumentParser(prog="shep site-page",
                                description="Write the chat page for a website (like shepai.github.io/shepapp.html), "
                                "where visitors paste their SHEP address to connect.")
    p.add_argument("out", help="file to write, e.g. shepapp.html")
    p.add_argument("--logo", default="assets/eyeT.png", help="logo path on the site (default %(default)s)")
    p.add_argument("--help-page", default="shepllm.html", help="setup instructions page (default %(default)s)")
    args = p.parse_args(argv)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(site_page(args.logo, args.help_page))
    import shutil
    from pathlib import Path
    sw = Path(args.out).resolve().parent / "shep-sw.js"
    shutil.copyfile(Path(__file__).parent / "web" / "shep-sw.js", sw)
    print(f"wrote {args.out} and {sw.name} (put both in the same folder of the site)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUBCOMMANDS:
        return {"serve": _cmd_serve, "discord": _cmd_discord, "persona": _cmd_persona,
                "gui": _cmd_gui, "models": _cmd_models, "modes": _cmd_modes,
                "site-page": _cmd_site_page}[argv[0]](argv[1:])
    return _cmd_ask(argv)


if __name__ == "__main__":
    raise SystemExit(main())
