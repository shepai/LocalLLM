"""Discord bot: @mention it in a channel (or DM it) and it replies.

Setup (once):
  1. https://discord.com/developers/applications -> New Application -> Bot -> Reset Token (copy it).
  2. On the same Bot page, turn on "Message Content Intent".
  3. OAuth2 -> URL Generator: scopes "bot"; permissions "Send Messages", "Read Message History",
     "View Channels". Open the URL and add the bot to your server.
  4. export DISCORD_TOKEN=...   then   ponder discord

Per message options, at the start of the question:
  !low / !medium / !high / !extra   effort for this question
  !files                            let SHEP send back files it writes
  !chat / !cad (or !3d) / !code / !research   the mode for this question
  @SHEP !stop                       stop the question running in this channel (what it wrote so far is kept)
  @SHEP !extra compare every open-source tactile sensor released this year
  @SHEP !files !low turn the attached notes into a revision sheet      (with files attached)
Files attached to your message are read as context.
"""
from __future__ import annotations

import asyncio
import io
import re
import sys
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import threading

from .agent import Message, Result
from .cancel import Stopped
from .config import EFFORTS
from .files import OutputFile, load_bytes, zip_outputs
from .service import Assistant

DISCORD_LIMIT = 2000
MAX_ATTACHMENT = 8_000_000     # stay under Discord's 10 MB upload limit
MAX_SEPARATE_FILES = 5



def _personality():
    """The personality set in the web page or desktop app's settings (shared through ~/.shep)."""
    from .store import ChatStore
    try:
        return ChatStore().settings().get("personality")
    except Exception:
        return None

def strip_mentions(content: str, bot_id: int) -> str:
    """Remove the bot's own mention(s) from a message."""
    return re.sub(rf"<@!?{bot_id}>", "", content).strip()


MODE_ALIASES = {"3d": "cad", "design": "cad", "coding": "code", "papers": "research", "lit": "research"}


def parse_options(text: str, modes: Optional[List[str]] = None) -> Tuple[Optional[str], bool, Optional[str], str]:
    """'!cad !files !low do x' -> ('low', True, 'cad', 'do x'). Unknown !words stay in the question."""
    effort, want_files, mode = None, False, None
    modes = modes or ["chat", "cad", "code", "research"]
    while True:
        m = re.match(r"^!(\w+)\s*", text)
        if not m:
            break
        word = m.group(1).lower()
        word = MODE_ALIASES.get(word, word) if word not in EFFORTS else word
        if word in EFFORTS:
            effort = word
        elif word in ("files", "file"):
            want_files = True
        elif word in modes:
            mode = word
        else:
            break
        text = text[m.end():]
    return effort, want_files, mode, text.strip()


def parse_flags(text: str) -> Tuple[Optional[str], bool, str]:
    """'!files !low do x' -> ('low', True, 'do x')."""
    effort, want_files, _mode, rest = parse_options(text)
    return effort, want_files, rest


def parse_effort(text: str) -> Tuple[Optional[str], str]:
    """'!low what is x' -> ('low', 'what is x'). No prefix -> (None, text)."""
    effort, _, rest = parse_flags(text)
    return (effort, rest) if effort else (None, text)


def bundle_outputs(files: List[OutputFile]) -> List[Tuple[str, bytes]]:
    """What to attach: renders as images plus a zip of everything (3D designs); otherwise a few
    flat files as themselves, anything bigger or with folders as one zip."""
    if not files:
        return []
    images = [f for f in files if f.kind == "image"]
    if images:
        shown = [(f.path.rsplit("/", 1)[-1], f.as_bytes()) for f in images[:4]]
        return shown + [("shep-files.zip", zip_outputs(files))]
    flat = all("/" not in f.path for f in files)
    small = sum(f.size for f in files) <= MAX_ATTACHMENT
    if flat and small and len(files) <= MAX_SEPARATE_FILES:
        return [(f.path, f.content.encode("utf-8")) for f in files]
    return [("shep-files.zip", zip_outputs(files))]


def format_answer(result: Result) -> str:
    """Answer plus a compact source list. <url> stops Discord making a preview card per link."""
    text = result.answer.strip()
    if result.sources:
        lines = [f"[{s.number}] `{s.title}` (attached file)" if s.kind == "file"
                 else f"[{s.number}] {s.title[:80] + ' — ' if s.title else ''}<{s.url}>"
                 for s in result.sources]
        text += "\n\n**Sources**\n" + "\n".join(lines)
    return text + f"\n-# {result.timing()}"


def split_message(text: str, limit: int = 1900) -> List[str]:
    """Split text into Discord-sized pieces, preferring paragraph, then line, then word breaks,
    and keeping ``` code fences balanced across pieces."""
    chunks: List[str] = []
    rest = text.strip()
    in_code = False
    while rest:
        prefix = "```\n" if in_code else ""
        room = limit - len(prefix) - 4  # leave space to close a fence
        if len(rest) <= room:
            piece, rest = rest, ""
        else:
            cut = -1
            for sep in ("\n\n", "\n", " "):
                cut = rest.rfind(sep, int(room * 0.5), room)
                if cut != -1:
                    break
            if cut == -1:
                cut = room
            piece, rest = rest[:cut], rest[cut:].lstrip("\n ")
        piece = prefix + piece
        if piece.count("```") % 2 == 1:  # fence left open in this piece
            piece += "\n```"
            in_code = True
        else:
            in_code = False
        chunks.append(piece)
    return chunks or [""]


def run_bot(
    assistant: Assistant,
    token: str,
    *,
    history_messages: int = 6,
    respond_in_dms: bool = True,
    allowed_channels: Optional[List[int]] = None,
    default_mode: Optional[str] = None,
) -> None:
    try:
        import discord  # type: ignore
    except ImportError:
        sys.exit("The Discord bot needs discord.py:  pip install \"ponder-llm[discord]\"")

    intents = discord.Intents.default()
    intents.message_content = True
    # Never let an answer ping @everyone, roles or users, whatever text ends up in it.
    client = discord.Client(intents=intents, allowed_mentions=discord.AllowedMentions.none())
    histories: Dict[int, Deque[Message]] = {}
    channel_modes: Dict[int, str] = {}
    running: Dict[int, threading.Event] = {}      # channel -> the question running there, for !stop
    name = assistant.persona.name

    @client.event
    async def on_ready() -> None:
        print(f"{name} is online on Discord as {client.user} — @mention it to ask something.",
              file=sys.stderr)

    @client.event
    async def on_message(message: "discord.Message") -> None:
        if message.author.bot or client.user is None:
            return
        is_dm = isinstance(message.channel, discord.DMChannel)
        if is_dm and not respond_in_dms:
            return
        if not is_dm and client.user not in message.mentions:
            return
        if allowed_channels and not is_dm and message.channel.id not in allowed_channels:
            return

        question = strip_mentions(message.content, client.user.id)
        if question.strip().lower() in ("!stop", "stop", "!cancel"):
            ev = running.get(message.channel.id)
            if ev is None:
                await message.reply("Nothing's running in this channel.", mention_author=False)
            else:
                ev.set()
                await message.reply("Stopping…", mention_author=False)
            return
        effort, want_files, mode, question = parse_options(question, assistant.modes.ids())
        mode = mode or channel_modes.get(message.channel.id) or default_mode
        if mode:
            channel_modes[message.channel.id] = mode  # the channel stays in that mode until changed
        uploads = []
        for att in message.attachments:
            if att.size <= MAX_ATTACHMENT:
                try:
                    uploads.append((att.filename, await att.read()))
                except discord.HTTPException:
                    pass
        inputs = load_bytes(uploads)
        if not question and inputs:
            question = "Summarise the attached file(s)."
        if not question:
            await message.reply(f"Hi, I'm {name}. Ask me something!", mention_author=False)
            return

        status = await message.reply("Thinking…", mention_author=False)
        loop = asyncio.get_running_loop()
        latest = {"text": "Thinking…", "dirty": False}

        def set_status(text: str) -> None:
            def apply() -> None:
                latest["text"] = text[: DISCORD_LIMIT - 5]
                latest["dirty"] = True
            loop.call_soon_threadsafe(apply)

        def on_event(stage: str, msg: str, _data: dict) -> None:
            if not streamed["text"]:
                set_status(f"Thinking… *{stage}: {msg}*"[:300])

        streamed = {"text": ""}

        def on_token(text: str, reset: bool) -> None:
            streamed["text"] = text if reset else streamed["text"] + text
            partial = streamed["text"]
            if len(partial) > DISCORD_LIMIT - 20:
                partial = partial[: DISCORD_LIMIT - 20] + " …"
            set_status(partial + " ▍")

        def on_queue(position: int) -> None:
            set_status(f"Queued behind {position} other question{'s' if position > 1 else ''}…")

        async def update_status() -> None:
            while True:  # edit at most every 3 s to stay well inside Discord's rate limits
                await asyncio.sleep(3)
                if latest["dirty"]:
                    latest["dirty"] = False
                    try:
                        await status.edit(content=latest["text"])
                    except discord.HTTPException:
                        pass

        updater = asyncio.create_task(update_status())
        key = message.channel.id
        history = list(histories.get(key, []))
        stop = threading.Event()
        running[key] = stop
        try:
            async with message.channel.typing():
                personality = _personality()
                result = await asyncio.to_thread(assistant.ask, question, history, on_event, on_queue,
                                                 effort, inputs, want_files, mode, on_token,
                                                 personality, False,   # other people: no "call me" name
                                                 None, stop)
        except Stopped:
            updater.cancel()
            so_far = streamed["text"].strip()
            note = (so_far[: DISCORD_LIMIT - 60] + "\n\n" if so_far else "") + "*Stopped before finishing.*"
            await status.edit(content=note)
            return
        except Exception as e:
            updater.cancel()
            await status.edit(content=f"Sorry, something went wrong: {e}"[:DISCORD_LIMIT])
            return
        finally:
            if running.get(key) is stop:
                running.pop(key, None)
        updater.cancel()

        chunks = split_message(format_answer(result))
        await status.edit(content=chunks[0])
        for chunk in chunks[1:]:
            await message.channel.send(chunk)
        bundle = bundle_outputs(result.files)
        if bundle:
            if sum(len(b) for _, b in bundle) > MAX_ATTACHMENT:
                await message.channel.send("The files I wrote are too big to attach on Discord. "
                                           "Try the web page or the desktop app.")
            else:
                await message.channel.send(
                    files=[discord.File(io.BytesIO(data), filename=name) for name, data in bundle])

        h = histories.setdefault(key, deque(maxlen=history_messages))
        h.append({"role": "user", "content": f"{message.author.display_name}: {question}"})
        h.append({"role": "assistant", "content": result.answer})

    client.run(token)
