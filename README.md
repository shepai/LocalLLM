# SHEP (ponder)

SHEP is a local research assistant that thinks things through, running entirely on
[Ollama](https://ollama.com). It's the latest in Dexter Shepherd's line of SHEP chatbots
(Arduino SHEP V1.0 in 2016, through the self-learning V0.0.9 in 2020, to this).

It decides whether a question needs research, plans searches, reads pages, has several "voices"
draft answers, cross-checks them against the sources, and loops until the question is answered.
Then it writes an answer with citations. You can use it from the terminal, from Python, through a
web page, or as a Discord bot.

```
question (+ recent conversation)
  │
  ▼
route ──direct──► answer in SHEP's voice (knows its own history and its creator)
  │research        (follow-ups like "what about it?" are rewritten into a standalone question)
  ▼
plan sub-questions + search queries
  │
  ▼
┌─► search ─► fetch pages ─► distil into source-tagged notes
│                                    │
│                 draft ×N (analyst / sceptic / synthesiser)
│                                    │
│          judge: consensus · conflicts · unsupported · missing · solved?
│                                    │
└──── not solved & rounds left ◄─────┤
                                     ▼
                write the final answer in SHEP's voice, with citations
```

## Install

```bash
ollama pull qwen3:14b            # ~9 GB VRAM; qwen3:8b for smaller cards, qwen3:32b for 24 GB
ollama pull nomic-embed-text     # optional, better ranking of page chunks

pip install -e .                 # from the unzipped folder
pip install -e ".[discord]"      # also install the Discord bot

shep --check                     # Ollama running? models pulled? persona loaded?
```

`shep` and `ponder` are the same command.

## Effort: speed vs. thoroughness

Every way of using SHEP takes an effort level that sets how much work each stage does:

| effort | rounds | pages / round | drafts + judge | model "thinking" | good for |
|---|---|---|---|---|---|
| `low` | 1 | 3 | none: answers straight from the notes | off | quick lookups |
| `medium` *(default)* | up to 2 | 4 | 2 drafters + judge | final answer only | most questions |
| `high` | up to 3 | 6 | 3 drafters + judge | every stage | things worth checking properly |
| `extra` | up to 5 | 10 | 3 drafters + judge | every stage | deep research |

```bash
shep -e low "who won the 2026 world cup?"
shep --effort extra "compare every open-source vision-based tactile sensor"
shep -e high --rounds 2 "..."      # flags you set yourself beat the preset
export PONDER_EFFORT=low           # change the default for every command
```

- **Web page:** pick the level from the dropdown next to Send (it remembers your choice).
- **Discord:** start the message with `!low`, `!medium`, `!high` or `!extra`, e.g. `@SHEP !low what's a TacTip?`.
- **Python:** `Config.from_effort("low", model="qwen3:8b")`, or `ponder.ask("...", effort="high")`.

Each answer reports its effort level and how long it took, so you can compare. For more speed at any
level, set a smaller `--fast-model` (e.g. `qwen3:4b`). It does the many small page-reading calls.

## 1. Terminal

```bash
shep "What's the current state of solid-state batteries for EVs?"
shep "Who made you, and what were your earlier versions?"
shep --rounds 4 --embed-model nomic-embed-text "Best open-source tactile sensors in 2026?"
shep --trace run.json "..."     # save every step and every prompt/response for debugging
```

## 2. Web page

```bash
shep serve                                  # this computer only: http://localhost:8000
PONDER_TOKEN=pick-a-long-secret shep serve --host 0.0.0.0     # whole home network
```

Open `http://<pc-name-or-ip>:8000` on any device. The page shows SHEP's progress live, renders the
answer with clickable citations, and keeps the conversation so follow-up questions work. With a
token set, the page asks for it once and remembers it.

**Reaching it from outside your home:** don't open a port on your router. Use
[Tailscale](https://tailscale.com) (install it on the PC and your phone or laptop, then browse to the
PC's Tailscale address) or a [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/).
Keep `PONDER_TOKEN` set either way.

API, if you want to build your own front end:

```
POST /api/ask   {"question": "...", "history": [{"role": "user"|"assistant", "content": "..."}],
                 "effort": "low"|"medium"|"high"|"extra"}
                Authorization: Bearer <token>
→ newline-delimited JSON: {"type":"queued"} … {"type":"progress",...} … {"type":"result","answer","sources",...}
GET  /api/info  → {"name","creator","model","auth"}
```

Questions from several people are queued and run one at a time (`--concurrent 2` if your GPU can
take it).

## 3. Discord bot

1. Go to <https://discord.com/developers/applications>, click **New Application**, open **Bot**, then **Reset Token** and copy the token.
2. On the same page, turn on **Message Content Intent**.
3. Under **OAuth2 → URL Generator**, tick the scope `bot` and the permissions *View Channels*, *Send Messages* and *Read Message History*. Open the generated URL to add the bot to your server.
4. Run:

```bash
export DISCORD_TOKEN=your-token        # Windows PowerShell: $env:DISCORD_TOKEN="your-token"
shep discord
```

@mention SHEP in any channel, or DM it. It replies to your message, updates the reply with its
progress while it works, and edits in the answer with sources when it's done. It remembers the last
few messages per channel, so follow-ups work. Options: `--channels 123,456` limits it to those
channels; `--no-dms` ignores DMs. It can never ping @everyone, roles or users.

You can run `shep serve` and `shep discord` at the same time (two terminals).
They each queue on their own, so the GPU may run two questions at once in that case.

## 4. Python

```python
from ponder import Researcher, Config, Persona

r = Researcher(Config.from_effort("medium", model="qwen3:14b", fast_model="qwen3:8b"))
result = r.run("How do vision-based tactile sensors compare with capacitive skins?")
print(result.format())                      # answer + numbered sources

history = [{"role": "user", "content": result.question}, {"role": "assistant", "content": result.answer}]
print(r.run("Which is cheaper to build?", history).format())
```

## Personality

SHEP's identity and style live in a small folder:

```
persona.toml       name, creator, personality traits, spelling, extra instructions
about_shep.md      SHEP's history and how it works
about_dexter.md    about its creator (from shepai.github.io)
```

To customise it:

```bash
shep persona init my-shep            # copies the built-in files into ./my-shep
# edit my-shep/persona.toml and the .md files
shep persona show my-shep            # see the style instructions it produces
shep serve --persona my-shep         # or set PONDER_PERSONA=my-shep for every command
```

Traits go from 0 to 10:

| trait | default | 0 | 10 |
|---|---|---|---|
| sarcasm | **0** | none | relentlessly sarcastic |
| humour | 0 | no jokes | jokes throughout |
| enthusiasm | 5 | flat, calm | very excitable |
| formality | 5 | very casual | very formal |
| verbosity | 5 | as brief as possible | very detailed |
| warmth | 5 | blunt | very warm |
| emoji | 0 | never | lots |

A value of 5 means "no instruction" for enthusiasm, formality, verbosity and warmth. Personality
only changes phrasing: SHEP is told never to change facts, drop citations or hide uncertainty for
style. Add anything else under `[style] extra = "..."`. Any markdown files listed in
`knowledge_files` become what SHEP knows about itself; it's told to say it doesn't know rather
than guess when something isn't in them.

## Settings worth knowing

| Setting | Default | Notes |
|---|---|---|
| `effort` | `medium` | Sets the (effort) settings below; anything you set yourself wins |
| `model` | `qwen3:14b` | Used for every stage without an override |
| `fast_model` | = model | Route, plan, distil. A smaller model speeds things up a lot |
| `drafters` | (effort) | Give each its own `model` to mix model families |
| `use_judge` | (effort) | Cross-check drafts and loop on what's missing |
| `think` / `think_stages` | `True` / (effort) | Master switch / which stages think; `--no-think` turns it all off |
| `num_ctx` | 16384 | Ollama's default context is small; this matters a lot |
| `max_rounds`, `pages_per_round` | (effort) | `--rounds`, `--pages` |
| `persona_path` | built-in SHEP | `--persona` / `PONDER_PERSONA` |
| `history_messages` | 6 | Earlier messages used for follow-ups |
| `search_backend` | `duckduckgo` | Or `searxng` (self-hosted; enable `json` in its `formats`) |

If you use several different models, Ollama swaps them in and out of VRAM. Set
`OLLAMA_MAX_LOADED_MODELS=3` to keep them loaded at once.

## Safety

Downloaded pages are only ever read as text. They reach the model inside `<source>` tags with an
instruction to treat them as data, and local or private network addresses are never fetched. The web
server checks the token in constant time, limits request sizes, and serves nothing but the page and the API.

## Layout

```
src/ponder/
  agent.py         the loop: route → plan → search → distil → draft → judge → write
  prompts.py       every prompt and JSON schema (tune here)
  persona.py       loads persona.toml + knowledge, turns traits into style instructions
  personas/shep/   the built-in SHEP persona
  service.py       shared front door with a queue (used by the server and the bot)
  server.py        web server + API (standard library only)
  web/index.html   the chat page
  discord_bot.py   the Discord bot
  config.py · llm.py · search.py · fetch.py · text.py · scratchpad.py · cli.py
tests/             offline tests with a fake LLM, search engine and fetcher
```
