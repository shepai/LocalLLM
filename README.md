# SHEP (ponder)

SHEP is a local research assistant that thinks things through, running entirely on
[Ollama](https://ollama.com). It's the latest in Dexter Shepherd's line of SHEP chatbots
(Arduino SHEP V1.0 in 2016, through the self-learning V0.0.9 in 2020, to this).

It decides whether a question needs research, plans searches, reads pages, has several "voices"
draft answers, cross-checks them against the sources, and loops until the question is answered.
Then it writes an answer with citations. You can use it from the terminal, from Python, through a
web page, a desktop app, or as a Discord bot. You can attach files and folders for it to work
from, and let it write files and folders back.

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
pip install -e ".[discord]"      # from the unzipped folder (drop [discord] if you don't need the bot)

shep models pull                 # download the full models for every mode (see "Modes" below)
shep models pull --mid           # ...or the set sized for a ~12 GB GPU (RTX 3060 12 GB)
shep models pull --lite          # ...or the smallest set, for less powerful PCs
pip install manifold3d numpy     # optional: Python designs and STL editing in 3D design mode
pip install cryptography         # optional: notifications from the server, even with the page closed
shep --check                     # Ollama running? which models each mode will use? OpenSCAD found?
```

For 3D design mode, also install [OpenSCAD](https://openscad.org). SHEP finds it on PATH or in the
usual install folder, or set `OPENSCAD` to its path.

`shep` and `ponder` are the same command.

## Modes

Every chat has a mode, picked from the dropdown at the top (web page and desktop app), with
`--mode` on the command line, or `!cad` / `!code` / `!research` / `!chat` on Discord, where the
channel stays in that mode until you change it.

| mode | for | full: GPU workstation | mid: 12 GB gaming PC | lite: decent home PC |
|---|---|---|---|---|
| **Chat** | everyday questions; researches when needed | qwen4:35b-a3b + qwen3.5:9b | gemma4:12b + qwen3.5:4b | qwen3.5:4b + qwen3.5:2b |
| **3D design** | designing parts in OpenSCAD or Python, editing STLs | qwen4:35b-a3b + qwen3.5:9b | gemma4:12b + qwen3.5:4b | qwen3.5:4b + qwen3.5:2b |
| **Coding** | writing, running and fixing code | qwen4:35b-a3b + qwen3.5:9b | mimo-v2.6:9b + qwen3.5:4b | qwen3.5:4b + qwen3.5:2b |
| **Research** | literature reviews and paper writing | qwen4:35b-a3b + qwen3.5:9b | gemma4:12b + qwen3.5:4b | qwen3.5:4b + qwen3.5:2b |

All of these models take pictures as well as text, so the main model is also the vision model (it
checks 3D renders and plots itself): nothing swaps on the GPU for a picture.

- **full** is for a GPU workstation. qwen4 is 37 GB (a 35B mixture-of-experts with about 3B
  active), so it fits whole in ~40 GB+ of GPU memory; with 24 GB it still runs, partly on the CPU,
  or put `qwen3.8:27b` (19 GB) in its place in your modes.toml.
- **mid** is for a good gaming PC with a 12 GB GPU (RTX 3060 12 GB, 4070): gemma4:12b is 8 GB.
- **lite** is for a decent home computer: an 8 GB GPU, or no GPU and 16 GB of RAM.
- **older:** models from earlier SHEP versions (qwen3, qwen2.5-coder, qwen3-vl) are still used if
  they're downloaded, so updating SHEP never leaves you without models. `shep models` shows which
  role uses which, and `shep models pull --mid` gets the newer ones. Delete old ones with
  `ollama rm NAME` once you're happy.

**Full, mid or lite.** SHEP uses the best model you've downloaded for each job: the main model and
the vision model each fall back from full to mid to lite on their own, so pulling one bigger model
is always used. The fast model comes from the main model's tier when it can, so it stays small.
`shep models pull --mid` or `--lite` on a smaller PC just works, and a mix is fine too. The label
next to the mode picker follows the main model; hover over it to see every model in use. `shep models` shows what's downloaded and what each mode will use; the web page
shows "lite" or "models missing" next to the mode picker. The 30B models are 19 GB, so they run
fully on the GPU with 24 GB of VRAM. With less they still run, but slower, because Ollama puts part
of the model on the CPU. That's the main reason to choose lite.

**3D design mode** runs a design loop:
1. looks up real dimensions and specs for the parts it must fit (servos, bearings, screws, boards)
   and any OpenSCAD functions it's unsure of;
2. **plans the parts:** for anything the shape library can make, the model fills in a short JSON
   list of parts ("add a torus R=25 r=5", "subtract a screw hole at [15, 15, 0]"), and SHEP turns
   it into OpenSCAD itself. Small models are much better at filling in a plan than at writing
   geometry code. For shapes the library can't make, or when you attach a `.scad` to edit, the
   model writes parametric OpenSCAD directly (key dimensions as variables at the top, in mm);
3. compiles it with OpenSCAD and fixes any errors (up to 3 tries);
4. renders iso, front, right and top views and measures the STL (bounding box, volume);
5. **checks it blind:** the vision model describes the renders *without being told what was asked
   for* ("a cylinder with a hole through it"), then a separate step compares that description and
   the measurements with your request. That's what catches a "torus" that's really a washer: a
   model that knows the request tends to see what it expects;
6. the coder revises the plan (or the code), and it repeats (0 / 1 / 2 / 3 checks at low / medium /
   high / extra effort). If a revision changes nothing it tries again a different way, and if the
   last check still says it's wrong, the reply starts with **Not right yet** and what's wrong;
7. hands back `name.scad`, `name.stl` and the renders, and says what to tweak.

At high and extra effort it writes 2 or 3 drafts, compiles them all, and keeps the one whose blind
description best matches your request before the check-and-revise rounds.

**Reference pictures.** Before designing, SHEP gathers pictures of what it's making:

- pictures you attach (PNG or JPEG: photos, sketches, screenshots, drawings);
- renders of any STL you attach;
- when you attach none and name a specific object (a product, a real part, a tool), a few pictures
  from a web image search (2 / 3 / 4 at medium / high / extra effort; none at low).

The vision model breaks the object down from them: its overall form and proportions, each main
part as a simple solid, how big it is compared with the whole, where it sits and what it attaches
to, plus details and what the pictures don't show. The coder builds from that breakdown. When the
design is checked, the vision model also sees the references next to the renders and lists the
differences in form ("the handles should wrap around the sphere"), which feed the revisions. Web
pictures are only shown to the models, not saved into your files; the reply links the pages they
came from. A photo shows shape, not size, so give one real dimension ("about 30 cm across") for
the best result. Remove `"images"` from the cad mode's `tools` to turn the web search off.

**Python designs and STL editing.** SHEP can also design in Python, which is better for
patterns, maths-defined shapes and anything OpenSCAD's language makes awkward, and it can edit STL
files you attach. Install the mesh tools in SHEP's environment once:

```bash
pip install manifold3d numpy          # or: pip install -e ".[mesh]"
shep --check                          # should say "manifold3d found"
```

The model writes a script using SHEP's helpers (`shep_mesh`: `box`, `cylinder`, `torus`, `tube`,
`rounded_box`, `polygon_extrude`, `revolve`, `hull`, arrays, cuts, `load_stl`, `save` and more,
built on [manifold3d](https://github.com/elalish/manifold) for exact booleans). SHEP runs it,
fixes errors from the traceback, renders the STL itself (no OpenSCAD needed) and puts it through
the same blind check and revisions. You get `name.py`, `shep_mesh.py` (so the script re-runs on
its own: `python name.py`), the STL and the renders.

Python is used when you attach an STL ("make this 20% taller", "cut a 3 mm hole through the
middle"), when you say "use Python", or when OpenSCAD can't build the part. Set
`design_tool = "python"` for the cad mode in `~/.shep/modes.toml` to always use it.

Scripts are checked before they run: only `math`, `numpy`, `manifold3d`, `shep_mesh` and a few
standard modules can be imported, there's no file, network or system access (attached STLs are
the only files a script can open), secrets are removed from its environment, and it's stopped
after 2 minutes. That contains a model's mistakes, but it isn't a full sandbox. Remove `"python"`
from the cad mode's `tools` to turn scripts off.

**Which models?** Small models are the main limit on complex parts: they lose track of where
things are in 3D. On a 12 GB GPU the `mid` tier (gemma4:12b, which also checks the renders) is the
one to use:

```bash
shep models pull --mid
```

It also helps to describe the part as its pieces and where they sit ("a 40 x 20 x 3 plate; two
standoffs 30 mm apart; a slot down the middle"), use high effort, and iterate in the chat
("move the hole 5 mm left").

**Shape library.** Small models often get basic shapes wrong when they build them from scratch
(a torus needs `rotate_extrude`, so they fake it with cylinders). SHEP gives the model tested,
parametric building blocks to call instead: `torus`, `tube` (washer/pipe), `rounded_box`,
`rounded_cube`, `enclosure` + `lid`, `hex_nut`, `hex_prism`, `screw_hole`, `standoff`, `cone`,
`pyramid`, `dome`, `capsule`, `l_bracket`, `wedge`, `spring`, `star` and `text_plate`, plus three
for complex shapes:

- `silhouette(side, top, front)`: the body is whatever is inside its side view, top view and
  (optionally) front view, each given as a list of points. Small models are much better at
  writing three 2D outlines than at 3D geometry, and it gets vehicles, animals, furniture and
  tools recognisably right. The reference-picture step can trace the outlines from photos.
- `loft(sections)`: a smooth skin through cross-sections along the length (fuselages, hulls,
  bottles, streamlined bodies).
- `wheel_set(wheelbase, track, d, w)`: four wheels with their axles the right way round; subtract
  a slightly bigger set first to cut the wheel arches.

The Python helpers have the same three (`silhouette`, `loft`, `wheel_set`). They're in
`src/ponder/cad_shapes/shep_shapes.scad`. The final `.scad` includes copies of the modules it
uses, so it opens in OpenSCAD on its own.

**Existing models from the web.** Ask "find an existing Toyota Hilux model online" or paste a
link (a Printables model, a `.stl`, `.3mf` or `.zip` file, a GitHub file or folder, or a model page) and SHEP downloads the STLs
instead of designing from scratch. This works from chat mode too, when the conversation is about
3D models. It searches:

1. the link you gave, if any;
2. Printables, through the GraphQL API its own website uses (not an official, documented API).
   Searching works without an account, but Printables only gives download links to signed-in people,
   so by default SHEP lists the models it found, with pictures and links: download one and attach it,
   and SHEP shows and edits it. To let SHEP download them itself, give it your own sign-in token:
   sign in on printables.com in Chrome, press F12, open **Network**, type `graphql` in the filter,
   click any request, and under **Request Headers** copy the `authorization` value after `Bearer `.
   Then `setx SHEP_PRINTABLES_TOKEN "that-value"` and restart SHEP. It's your login, so keep it
   private; SHEP only sends it to api.printables.com when asking for a download link. It expires
   after a while (SHEP then says so), and automated downloads may not fit Printables' terms, so
   it's your call;
3. Thingiverse, only if you have an app token (`setx SHEP_THINGIVERSE_TOKEN "your-token"`). New
   Thingiverse apps currently can't be created, so most people will skip this;
4. the web, for pages that link STL files directly (GitHub repositories, project pages, ...).

3MF files (common on Printables) are converted to STL, including multi-part ones; colours and print
settings are dropped.

Up to 3 models (5 on extra effort) come back with preview renders, the 3D viewer (buttons switch
between files), the STLs, and `models/SOURCES.md` with each model's page, author and licence. Check
the licence before you share or sell prints. Zips are unpacked (STLs and 3MFs only), and files over
100 MB are skipped. Sites that need a login or block scripts (Thingiverse pages, Cults3D, MakerWorld)
won't hand files over: download those yourself and attach them.

**Editing what it found (or made).** Just say what to change in the same chat: "make it 20% bigger",
"cut a 5 mm hole through the middle", "scale model 2 by half". SHEP attaches the last answer's STLs
for you and writes a Python script that edits them, so you get the script, the new STL and renders.
Editing raw triangles needs only numpy; booleans like holes need `pip install manifold3d`.

**Colours.** "Make it green" (or "find a Hilux and make it green") needs no script: SHEP puts the
colour in the STL (the viewer and renders show it) and adds a `.3mf` copy with the colour set, which
slicers can read. An STL is only a shape, so the print's colour comes from the filament you load.

You see the renders and a 3D view you can rotate (web page) or the renders and an "Open the STL"
link (desktop app). To edit an existing design, attach your `.scad`. Other `.scad` files you attach
are available to `use`/`include`.

**Research mode** searches real papers through Semantic Scholar (with arXiv as a backup) and works
from their abstracts. Every citation is a real paper with its DOI or arXiv link, and you get
**BibTeX** for everything cited (a "Copy BibTeX" button, or a `references.bib` file when SHEP can
write files). It's told never to cite from memory.

**Customise:** `shep modes init` copies `modes.toml` to `~/.shep/modes.toml`. Edit the models,
effort, instructions (`prompt`) and tools (`web`, `papers`, `openscad`) for each mode, or add your
own modes. Delete the file to go back to the defaults. A model you pass yourself (`--model`) beats
the mode's.

## Running code

In coding mode (and in chat, when you ask about code), SHEP can write files and run them on your
PC: "plot the attached CSV", "make a venv, install requests and test this script", "run my file and
show me the STL it makes". It writes a script, runs it, reads the output or the traceback, fixes the
problem (or `pip install`s the missing package) and runs it again, up to 10–40 steps depending on
effort. Plots and pictures it saves show in the chat, STLs in the 3D viewer, and every new or changed
file is in the download zip.

- **Other people's code:** after downloading a repo SHEP gets an overview of it: its layout, the
  start of its README, model files (.xml, .urdf, meshes), dependency files, and which scripts would
  never finish here (they open a viewer window, call `plt.show()`, wait for input or loop forever).
  It's told to read and search the code (`list_files`, `search_code`) before running anything, to
  write its own scripts rather than run a repo's examples unless you ask, and never to edit the
  repo's files. A command that has failed twice is refused until a file changes, and a timeout comes
  with the reason (e.g. "example.py uses mujoco.viewer"). Long jobs such as training can ask for a
  longer limit than the usual 3 minutes (up to 30).
- **Working until it's done:** a coding job starts by turning your request into a checklist of end
  goals (e.g. "the package installs with pip", "the OpenG1 model loads in a generated terrain",
  "render.png shows the robot on the terrain", "tests pass"). SHEP works in rounds; after each one
  it checks the goals itself, from the files, a fresh `pytest` run it does on its own, the last
  program output and what the newest pictures show, and failing tests always count as not done.
  Any goal not met starts another round, with a fresh conversation that begins from the folder, the
  goal status (what's missing and what to try next) and the model's own `NOTES.md`, so long jobs
  don't lose the thread. If rounds stop making progress it's told to change approach (a tiny
  script that reproduces the problem, the docs, or a simpler rewrite). It only comes back when every
  goal is met or the time is up: low 10 minutes (one round), medium 45 minutes, high 3 hours, extra
  8 hours (`SHEP_CODE_MINUTES` changes it). The answer ends with the goals ticked off. Stop ends a
  job any time; the phone notification tells you when it's done. While a long job runs, other
  questions wait in the queue.
- **Testing and pictures:** in coding mode, anything that writes code (not just "run this") works in
  the project folder, so it can be run and tested. Before it may finish, code it wrote has to have
  passing tests: SHEP asks for pytest tests of the main behaviour and edge cases (in `tests/`), runs
  them and fixes the code until they pass; the answer ends with the result ("**Tests:** 12
  passed"). When the results are numbers (a simulation, training, an optimiser, data) it's also
  asked for a plot of them. Low effort skips both.
- **Big projects:** on high and extra effort a bigger job starts with a `PLAN.md` (files, steps, how
  each part is tested, what gets plotted) that SHEP ticks off as it goes.
- **Debugging:** a failed run comes back with the full traceback, the lines of your file it points at,
  and the actual error line in the summary (e.g. "ValueError: XML Error: Schema violation:
  unrecognized attribute 'type' / Element 'actuator', line 19"). If the same error happens twice,
  SHEP searches the web for it (with the library's name) and adds what the top pages say, so the
  model can fix it the documented way. Fixes go through `edit_file` (change just the broken lines)
  instead of rewriting whole files, and long files are written in parts (`append_file`). If a reply
  writing a file still gets cut off at the length limit, SHEP keeps every whole line that arrived and
  has the model carry on from the next line, so big files get written in pieces and joined up.
- **Not giving up early:** an answer that only says what to try next ("Next, I'll investigate…", "you
  may want to adjust…") is sent back while there are steps left, with the request shown again. Three
  errors of the same kind in a row (say AttributeError) tell it to stop guessing and use `inspect`,
  which runs a little setup code and lists what an object really has (its type, the attributes
  matching a word, their values and its docs). A downloaded repo stays in the project folder and
  isn't sent back as "files written".
- **Checking its work:** scripts must print their key numbers (the model can't see plots). Before
  answering, SHEP shows the model the request, the last output and, if it drew a plot, a description
  of the plot from the vision model, and asks it to check every part of the request was done and the
  numbers make sense (e.g. a best-so-far value that gets worse). It fixes and reruns if not. Medium
  effort checks once, high and extra re-check after fixes, low skips it. Describing a plot swaps the
  vision model onto the GPU, which adds a little time. Questions like "why does the fitness go down?"
  are investigated (read the code, print the values) rather than just rerun.
- **Where:** each web chat gets its own project folder, `~/.shep/workspaces/<chat>`, so a follow-up
  ("now add a legend") carries on with the same files. It's deleted with the chat, or after 30 days
  untouched (`--keep-days`). In the terminal: `shep -w myfolder "..."`.
- **What it may run:** `python` (scripts, `-c`, `-m`), `pip install|uninstall|list|show|freeze`,
  `pytest`, and venv commands: `python -m venv NAME [--python 3.11] [--clear]`, `use NAME` (switch the
  active venv), `venvs` (list venvs and Python versions), and `python3.11 ...`, `py -3.11 ...` or
  `NAME/Scripts/python ...` for a particular one. Nothing else, one command at a time (no pipes or
  `&&`), and every path must stay inside the project folder. It can also download files and GitHub
  repos into the folder, search the web and read pages (for docs, or which Python a package supports).
- **venvs and Python versions:** a project can have several venvs, each with its own Python version.
  Installed versions are found through the Windows `py` launcher or `pythonX.Y` on PATH. A version you
  don't have is fetched by [uv](https://github.com/astral-sh/uv), which SHEP installs into
  `~/.shep/tools/uv` the first time it's needed. Venvs are isolated from SHEP's own packages (add
  `--system-site-packages` to share them), so a project's installs can't clash with SHEP's. When pip
  says "No matching distribution" or reports a conflict, SHEP is nudged to make a venv with a Python
  version the package supports rather than going round in circles.
- **Limits:** 3 minutes per command (15 for pip), output trimmed for the model, API keys and tokens
  removed from the environment, and plots save instead of opening windows.
- **It isn't a sandbox.** The command list stops SHEP starting other programs, but a Python script can
  do anything Python can on your PC, and SHEP doesn't ask before running. Turn it off with
  `setx SHEP_RUN_CODE 0` (then restart), or remove `"run"` from a mode's `tools` in `modes.toml`.
  Anyone with your access key can use it through the tunnel, so keep the key private.

## Context size: picked for you, and stepped down after a crash

Each mode asks for a context size (Chat 8K, the others 16K). Before loading a model SHEP works out
the biggest of 16K, 12K, 8K, 6K that fits on your GPU with it, and uses that (the progress steps say
so). If Ollama still crashes loading it (on Windows often `0xc0000409 CUDA error`), SHEP unloads
everything, tries once more at the same size, then steps down (16K → 12K → 8K → 6K → 4K) until it
loads. The size that worked is remembered for that model in `~/.shep/ctx_limits.json`, so the next
question starts there; delete the file to let SHEP try bigger again (after a driver update, say).
`--ctx` still sets the size you want; crashes step it down just the same. The coding loop fits its
conversation to whatever size the model really gets.

## When a model gets stuck repeating itself

Small models sometimes fall into a loop, writing the same tokens over and over; Ollama then aborts
the reply with "token repeat limit reached". SHEP retries that call with a repeat penalty (1.15,
then 1.3) and a little more randomness, which breaks the loop, and the progress steps say so. In a
coding job, a call that still fails is thrown away and the model is asked for a shorter reply
(files in smaller pieces), so one bad reply never ends the job.

## Stopping early

While an answer is running, the **Send** button turns into **■ Stop** (web page, Try SHEP and the
Android app). Press it and SHEP stops at its next step: whatever it had written so far stays in
the chat, marked "Stopped before finishing", and a command it was running (a script, a pip
install) is killed. A question still waiting in the queue is dropped straight away. A model call
that isn't streamed finishes the step it's on first, so a stop can take a few seconds. On Discord,
`@SHEP !stop` stops the question running in that channel; in the terminal, Ctrl+C.

From code: pass `cancel=threading.Event()` to `Assistant.ask` and set it; `ask` raises
`ponder.cancel.Stopped`. Over HTTP: `POST /api/jobs/<id>/stop`.

## Speed

Most of the time goes on the GPU, so SHEP tries hard to keep everything on it:

- **No model swapping.** If a mode's main and fast models won't fit in your VRAM together,
  SHEP uses the main model for every step, so Ollama doesn't keep unloading one to load the
  other. It tells you when it does this. `shep models` shows whether each mode fits your GPU.
- **CPU warning.** After each answer SHEP checks whether a model is partly running on the CPU
  (much slower) and tells you once, with what to do about it.
- **One context size per mode.** Chat uses 8K and the others 16K, so a model isn't reloaded
  mid-question. A smaller context also means less VRAM. Override it with `--ctx`.
- **Fewer calls.** Low effort reads pages without a model call per page. Thinking is off at
  low and medium effort (it's the slowest part), only the judge and final answer think at high,
  and everything thinks at extra.
- **Streaming.** The answer appears word by word in the terminal, web page, desktop app and
  Discord. Reasoning that a model leaks into its reply is filtered out, even when it isn't tagged.
- **Timings.** Every step in "How I worked this out" (or `-v` in the terminal) shows when it
  happened, so you can see where the time goes.

Two Ollama settings help a lot on 8–12 GB cards. They store the context memory at 8-bit, roughly
halving it. Run these once in PowerShell, then quit Ollama from the tray and reopen it:

```
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
```

To see what's happening, run `ollama ps` while SHEP is answering. "100% GPU" is good. A CPU/GPU
split means that model is too big for your card at this context size: try the lite models or a
smaller `--ctx`.

## Themes, saved chats and settings

The web page and the desktop app both have a sidebar with SHEP's logo, **+ New chat**, and every past
chat (grouped by day on the web page), with rename and delete. Open one to carry on where you left
off: SHEP gets that chat's history as context.

**Settings** (bottom of the sidebar) has:

- **Theme:** System (follows your OS), Light, Dark or Custom. With Custom you pick a
  **primary** colour (the background) and a **secondary** colour (buttons, your messages, links).
  Text automatically switches between black and white, whichever reads better, and the preview
  updates as you pick.
- **Models for each mode:** which are in use (full or lite) and which are missing.

The effort level and "can write files" follow the mode you pick (3D design writes files by default),
and you can change them for any message.

Everything is saved in one folder, shared by the web page and the desktop app, so a chat started in
one shows up in the other:

```
~/.shep/settings.json     theme, colours, defaults
~/.shep/chats/*.json      one file per chat
~/.shep/files/<id>/       files SHEP wrote, so download links keep working
```

Set `SHEP_HOME` to keep it somewhere else. Deleting a chat also deletes the files it wrote there.
On the web page these need the access token if you set one; download links don't, because the link
itself is the key.

The logo is SHEP's eye from shepai.github.io. It's part of the persona (`logo = "logo.png"` in
`persona.toml`), so a custom persona can use its own.

## Effort: speed vs. thoroughness

Every way of using SHEP takes an effort level that sets how much work each stage does. Each mode
has its own default (Chat: low, 3D design and Coding: medium, Research: high), and you can change it
for any message:

| effort | rounds | pages / round | drafts + judge | model "thinking" | good for |
|---|---|---|---|---|---|
| `low` | 1 | 3 (best excerpts go straight to the writer) | none | off | quick lookups |
| `medium` | up to 2 | 4 | 2 drafters + judge | off | most questions |
| `high` | up to 3 | 6 | 3 drafters + judge | judge + final answer | things worth checking properly |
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

## Files in, files out

Attach files or whole folders as context: text, markdown, code, PDF, Word (.docx) and HTML.
Images, binaries, hidden folders, `node_modules` and the like are skipped. SHEP cites your files
like web sources (`[2] notes/week3.md (attached file)`), and if the task is only about your files
(summarise, explain, edit) it skips web search.

Small attachments go into the prompt whole. A big folder is split into pieces and only the most
relevant pieces are used. How much text fits depends on the effort level (about 6k / 12k / 16k / 24k
characters for low / medium / high / extra). For big file jobs, also raise the context: `--ctx 32768`.

Let SHEP write files and it can create or rewrite whole files and folders. It only ever writes
inside the output folder you choose: absolute paths and `..` are refused, nothing is overwritten
without `--force`, and nothing it writes is ever run.

```bash
shep -i notes/ -i paper.pdf "what are the open questions across these?"
shep -i notes/ -o revision/ "turn these into a one-page revision sheet per topic"
shep -i my_script.py -o fixed/ "add argparse and docstrings"     # rewritten file lands in fixed/
```

```python
from ponder import Researcher, load_inputs
result = Researcher().run("summarise into summary.md", files=load_inputs(["notes/"]), output=True)
result.files                 # [OutputFile(path="summary.md", content=...)]
result.save_files("out/")
```

## Desktop app

```bash
shep gui                      # takes the same --model / --effort / --persona options
```

A window with the chat on the left. On the right you can attach files and folders, tick
**SHEP can write files**, choose where they're saved (default `~/SHEP_outputs`, with a new folder
for each answer), open that folder, and watch the steps live. Pick the effort at the top. Enter
sends and Shift+Enter adds a new line.

It uses tkinter, which comes with Python from python.org on Windows and macOS. On Ubuntu or
Debian: `sudo apt install python3-tk`.

## 1. Terminal

```bash
shep "What's the current state of solid-state batteries for EVs?"
shep "Who made you, and what were your earlier versions?"
shep --rounds 4 --embed-model nomic-embed-text "Best open-source tactile sensors in 2026?"
shep --trace run.json "..."     # save every step and every prompt/response for debugging
shep -v "..."                   # list every step (default: one status line, then the answer streams)
```

## 2. Web page, and SHEP on shepai.github.io

```bash
shep serve            # this PC
shep serve --lan      # ...and your home network
shep serve --tunnel   # ...and a public https address (phone on mobile data, Firefox, Safari)
```

`shep serve` prints a **SHEP address**: the server's address with an access key on the end.

```
  Your SHEP address. Paste it into https://shepai.github.io/shepapp.html
      http://localhost:8000/#key=rkRtoxg3xhIJhirS1IS7fbtm
  ...or click:  https://shepai.github.io/shepapp.html#connect=http%3A%2F%2Flocalhost...
```

Paste it into **Try SHEP** on [shepai.github.io](https://shepai.github.io/shepllm.html) (or click the
second link), and that page becomes your chat window: the same chats, modes, files, renders and 3D
viewer as the page the server hosts itself. The browser remembers the address (in a cookie, with
the key kept in local storage so it's never sent to the website), so you only paste it once. The
key is made once and kept in `~/.shep/server_key`, so the address stays the same between restarts.
`--new-key` makes a new one, which logs everything else out.

Your questions go straight from your browser to your PC. Nothing passes through the website.

Opening the address itself (`http://localhost:8000/#key=...`) gives the same page, served by SHEP.

- **Chrome and Edge** ask once to let the site reach devices on your network: click **Allow**.
  They can then use both the `localhost` and the `--lan` addresses.
- **Firefox and Safari** block http:// addresses on your network from an https page. Use
  `--tunnel` there. Firefox can reach `http://localhost` on the same PC.
- `--tunnel` runs a free [Cloudflare quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/)
  (no account; install with `winget install --id Cloudflare.cloudflared` and open a new terminal).
  The https address works from anywhere, and it changes each time the tunnel starts. Anyone without
  the key gets nothing. Quick tunnels drop now and then, so SHEP checks every 30 seconds that
  cloudflared is running and the public address answers; after three failed checks (or as soon as
  cloudflared exits) it starts a new tunnel, prints the new address and connect link in the
  terminal, and, if notifications are on, pushes it to your phone: tap the notification and the
  page reconnects to the new address by itself.

**Where written files go.** When SHEP writes files (tick **SHEP can write files**), each answer's
files are saved on the PC in `~/.shep/user-content/<chat>/<id>/`, and an answer with more than one
file also gets `<id>.zip` with everything in its folders, which **⬇ Download everything (.zip)**
hands you. `~/.shep/user-content/index.csv` logs every answer's files: chat, when written, when
they expire, how many, how big, and whether they're still there. After 30 days they're deleted
(the row stays, marked "deleted" with the date), and empty chat folders go too. Change the period
with `shep serve --keep-days 60` or `SHEP_KEEP_DAYS`. The page shows "Kept on your PC until …"
under each set of files.

**Notifications and picking up where you left off.** Every answer runs as a job on the server,
and carries on whether or not a page is watching. If you switch tabs, lock your phone or refresh,
the page picks the answer back up where it stopped when you come back: the question, the steps so
far and the answer as it's written. Chats still being answered say "working…" in the list.

Click **🔔** at the top of the chat and allow notifications. With `pip install cryptography` where
SHEP runs, the server itself sends them (Web Push), so they arrive even when the page is closed or
your phone is locked. A test one arrives as soon as you turn them on. They're encrypted for your
browser; the push service (Google's for Chrome on Android) only passes them on. Tapping one opens
that chat. Without `cryptography` you only get them while the page is open. Notifications need an
https page or `http://localhost`, so they work on shepai.github.io, a `--tunnel` address, or
on the PC itself, but not on an `http://192.168…` address.

The page shows SHEP's progress live, renders the answer with clickable citations, and keeps the
conversation so follow-up questions work. Use **+ Files** / **+ Folder** (or drag files onto the
page) to attach text, code, PDFs, Word files, pictures (PNG or JPEG) and STL models. Each file is
uploaded to a temporary folder on the SHEP PC (`~/.shep/uploads`) as soon as you attach it, so
you can see it's there before you send; files are up to 200 MB each (`shep serve
--max-upload-mb 500` to change), and the temporary copies are deleted once the answer is done, or
after a day if you never send them. In every mode SHEP's vision model looks at attached pictures and describes them, so
questions like "what's in this photo?" or "what does this error screenshot say?" are answered from
what's actually in the picture (direct answers come from the vision model itself, looking at it). In
3D design mode, pictures and STL models are used as references. Tick **SHEP can write files** to get a download box with each file
(previewable) and a zip of everything.

Other sites can be allowed with `--allow-origin https://example.com`; `--no-site` turns the
website off; `--site` points it at a different copy of the page (`SHEP_SITE`).

API, if you want to build your own front end:

```
POST /api/ask   {"question": "...", "history": [{"role": "user"|"assistant", "content": "..."}],
                 "effort": "low"|"medium"|"high"|"extra",
                 "files": [{"name": "notes/a.md", "data": "<base64>"}], "output": true}
GET  /api/files/<files_id>.zip     files SHEP wrote (files_id comes in the result)
GET/POST /api/settings · GET/POST /api/chats · GET/POST/DELETE /api/chats/<id>
(send "chat_id" with /api/ask to continue a saved chat; see server.py for details)
                Authorization: Bearer <token>
→ newline-delimited JSON: {"type":"queued"} … {"type":"progress",...} … {"type":"result","answer","sources",...}
GET  /api/info  → {"name","creator","model","auth","modes",...}   (no key needed)
The stream sends {"type":"ping"} every 15 s so proxies and tunnels keep it open. The first event
carries a job_id; GET /api/jobs lists running and recent jobs, and
GET /api/jobs/<id>/events?from=N replays a job's events from N and then follows it live.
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

@mention SHEP in any channel, or DM it. Files attached to your message are read as context. Add
`!files` to get files back as attachments: a few files come as themselves, and anything with
folders comes as a zip. Options combine, e.g. `@SHEP !files !low make a cheat sheet from this`. It replies to your message, updates the reply with its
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

The quickest way: **Settings → Personality** in the web page (or on shepai.github.io) and the desktop
app. There's a slider for each trait below, each showing what its value tells SHEP, plus
**What should SHEP call you?** and a box for any other style instructions. **Reset to SHEP's
defaults** goes back to `persona.toml`. These settings are saved in `~/.shep/settings.json` and used
everywhere: the web page, the desktop app, the terminal and Discord. Discord uses the sliders but
not your name, because other people talk to it there.

Underneath, SHEP's identity and default style live in a small folder:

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
server checks the token in constant time, limits request sizes, and serves nothing but the page and the API. Other
websites can't use your SHEP from a visitor's browser, except shepai.github.io (or what you pass to
`--site` / `--allow-origin`), and then only with the key.

## Layout

```
src/ponder/
  agent.py         the loop: route → plan → search → distil → draft → judge → write
  prompts.py       every prompt and JSON schema (tune here)
  persona.py       loads persona.toml + knowledge, turns traits into style instructions
  personas/shep/   the built-in SHEP persona
  service.py       shared front door with a queue (used by the server and the bot)
  server.py        web server + API (standard library only)
  references.py    reference pictures for 3D design: attached, rendered from STLs, image search
  mesh.py          Python mesh scripts: checks, runner, numpy STL renderer
  jobs.py          answers as jobs that keep their events, so pages can reconnect
  push.py          Web Push (VAPID + RFC 8291 encryption) for notifications
  share.py         SHEP addresses, the access key, home-network address, Cloudflare tunnel
  web/index.html   the chat page
  files.py         reading attachments, parsing and safely writing output files
  store.py         saved chats, settings and written files (~/.shep)
  theme.py         light / dark / custom palettes, black-or-white text contrast
  modes/           modes.toml (built-in modes) + loader with full/lite fallback
  cad.py           OpenSCAD: compile, render views, read and measure STL
  papers.py        Semantic Scholar + arXiv search, BibTeX
  gui.py           the desktop app (controller + tkinter window)
  discord_bot.py   the Discord bot
  config.py · llm.py · search.py · fetch.py · text.py · scratchpad.py · cli.py
tests/             offline tests with a fake LLM, search engine and fetcher
```
