"""Desktop app:  shep gui

A tkinter window (tkinter ships with Python on Windows and macOS; on Linux install python3-tk):
saved chats in a sidebar, light / dark / custom themes, attach files and folders, pick the effort,
let SHEP write files into a folder, and watch each step as it works.

Chats and settings are saved in ~/.shep (or $SHEP_HOME), the same place the web page uses, so a
chat started in one shows up in the other.

GuiController holds all the logic and talks to the window only through a queue, so it can be
used (and tested) without a display. GuiApp is the window.
"""
from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .agent import Message, Result
from .config import EFFORTS, Config
from .files import FileError, InputFile, load_inputs
from .persona import Persona
from .service import Assistant
from .store import ChatStore
from .theme import mix, palette

Event = Tuple[str, Any]   # ("progress", (stage, msg, t)) | ("token", (text, reset)) | ("result", (Result, folder, chat_id)) | ("error", str) | ("status", str)


def default_output_root() -> Path:
    return Path.home() / "SHEP_outputs"


def answer_folder(root: Path, question: str) -> Path:
    """A fresh, readable folder name for one answer's files, e.g. 2026-12-25_230601_revision-sheet."""
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:40] or "answer"
    base = root / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{slug}"
    folder, n = base, 2
    while folder.exists():
        folder = Path(f"{base}-{n}")
        n += 1
    return folder


def open_in_file_manager(path: Path) -> None:
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def system_prefers_dark() -> bool:
    """Best guess at whether the OS is in dark mode (Windows, macOS, GNOME)."""
    try:
        if sys.platform.startswith("win"):
            import winreg  # type: ignore[import-not-found]
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                 r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
            return winreg.QueryValueEx(key, "AppsUseLightTheme")[0] == 0
        if sys.platform == "darwin":
            out = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"],
                                 capture_output=True, text=True, timeout=2)
            return "dark" in out.stdout.lower()
        out = subprocess.run(["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"],
                             capture_output=True, text=True, timeout=2)
        return "dark" in out.stdout.lower()
    except Exception:
        return False


def resolve_palette(settings: Dict[str, Any]) -> Dict[str, str]:
    theme = settings.get("theme", "system")
    if theme == "system":
        theme = "dark" if system_prefers_dark() else "light"
    return palette(theme, settings.get("primary", ""), settings.get("secondary", ""))


class GuiController:
    def __init__(self, config: Config, persona: Optional[Persona] = None, *,
                 llm: Any = None, search: Any = None, fetcher: Any = None,
                 output_root: Optional[Path] = None, store: Optional[ChatStore] = None):
        self.store = store or ChatStore()
        self.settings = self.store.settings()
        if output_root is None and self.settings.get("output_dir"):
            output_root = Path(self.settings["output_dir"])
        self.assistant = Assistant(config, persona=persona, llm=llm, search=search, fetcher=fetcher)
        self.persona = self.assistant.persona
        self.config = config
        self.output_root = Path(output_root) if output_root else default_output_root()
        self.attachments: List[Path] = []
        self.chat_id: Optional[str] = None
        self.mode_id: str = self.assistant.modes.default
        self.events: "queue.Queue[Event]" = queue.Queue()
        self.busy = False
        self.last_folder: Optional[Path] = None

    # -- settings --------------------------------------------------------------------
    def save_settings(self, **values: Any) -> Dict[str, Any]:
        self.settings = self.store.save_settings(values)
        return self.settings

    # -- attachments -------------------------------------------------------------
    def add_paths(self, paths: Sequence[str]) -> List[Path]:
        added = []
        for p in paths:
            path = Path(p).expanduser()
            if path.exists() and path not in self.attachments:
                self.attachments.append(path)
                added.append(path)
        return added

    def remove(self, index: int) -> None:
        if 0 <= index < len(self.attachments):
            del self.attachments[index]

    def clear(self) -> None:
        self.attachments.clear()

    def label(self, path: Path) -> str:
        return f"{path.name}/" if path.is_dir() else path.name

    # -- saved chats -------------------------------------------------------------------
    def chats(self) -> List[Dict[str, Any]]:
        return self.store.list_chats()

    def modes(self) -> List[Dict[str, Any]]:
        return self.assistant.describe_modes()

    def set_mode(self, mode_id: str) -> None:
        if mode_id in self.assistant.modes.modes:
            self.mode_id = mode_id
            if self.chat_id and not self.busy:
                self.store.set_mode(self.chat_id, mode_id)

    def open_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        if self.busy:
            return None
        chat = self.store.get(chat_id)
        if chat:
            self.chat_id = chat_id
            if chat.get("mode") in self.assistant.modes.modes:
                self.mode_id = chat["mode"]
        return chat

    def new_chat(self) -> None:
        if not self.busy:
            self.chat_id = None

    def rename_chat(self, chat_id: str, title: str) -> bool:
        return self.store.rename(chat_id, title)

    def delete_chat(self, chat_id: str) -> bool:
        if self.busy and chat_id == self.chat_id:
            return False
        ok = self.store.delete(chat_id)
        if ok and chat_id == self.chat_id:
            self.chat_id = None
        return ok

    def files_location(self, message: Dict[str, Any]) -> Optional[Path]:
        """Where a saved answer's files are: the folder it was saved to, else the shared copy."""
        if message.get("files_folder") and Path(message["files_folder"]).exists():
            return Path(message["files_folder"])
        if message.get("files_id"):
            p = self.store.files_dir / message["files_id"]
            return p if p.exists() else None
        return None

    # -- asking ------------------------------------------------------------------------
    def check_ollama(self) -> None:
        """Report in the background whether Ollama is reachable."""
        def work() -> None:
            lister = getattr(self.assistant.llm, "list_models", None)
            if lister is None:
                return
            try:
                models = lister()
                self.events.put(("status", f"Connected to Ollama · {len(models)} model(s) downloaded"))
            except Exception as e:
                self.events.put(("status", f"Can't reach Ollama: {e}"))
        threading.Thread(target=work, daemon=True).start()

    def ask(self, question: str, effort: str, write_files: bool) -> bool:
        """Start answering in a background thread. Returns False if already busy or empty."""
        question = question.strip()
        if self.busy or not question:
            return False
        self.busy = True
        paths = list(self.attachments)
        threading.Thread(target=self._work, args=(question, effort, write_files, paths, self.chat_id,
                                                  self.mode_id), daemon=True).start()
        return True

    def _work(self, question: str, effort: str, write_files: bool,
              paths: List[Path], chat_id: Optional[str], mode_id: Optional[str] = None) -> None:
        try:
            inputs: List[InputFile] = []
            if paths:
                self.events.put(("progress", ("files", f"reading {len(paths)} attachment(s)…", None)))
                inputs = load_inputs(paths)
                if not inputs:
                    raise FileError("none of the attached files contain readable text")
            chat = self.store.get(chat_id) if chat_id else None
            history: List[Message] = ChatStore.model_history(chat)
            result = self.assistant.ask(
                question, history,
                on_event=lambda stage, msg, d: self.events.put(("progress", (stage, msg, d.get("t")))),
                effort=effort, files=inputs, output=write_files, mode=mode_id,
                on_token=lambda text, reset: self.events.put(("token", (text, reset))),
                personality=self.store.settings().get("personality"),   # the web page may have changed it
            )
            folder = None
            files_id = None
            if result.files:
                folder = answer_folder(self.output_root, question)
                result.save_files(str(folder))
                files_id = self.store.save_outputs(result.files)  # so the web page can offer them too
                self.last_folder = folder
            if chat is None:
                chat = self.store.create(question, mode=mode_id)
            self.store.append(chat["id"], [
                {"role": "user", "content": question, "attachments": [self.label(p) for p in paths]},
                {"role": "assistant", "content": result.answer, "mode": result.mode,
                 "sources": [{"number": s.number, "title": s.title, "url": s.url, "kind": s.kind}
                             for s in result.sources],
                 "files": [{"path": f.path, "size": f.size, "kind": f.kind} for f in result.files],
                 "files_id": files_id, "files_folder": str(folder) if folder else None,
                 "file_problems": result.file_problems, "bibtex": result.bibtex,
                 "effort": result.effort, "elapsed": round(result.elapsed, 1), "chat_mode": mode_id},
            ])
            self.chat_id = chat["id"]
            self.events.put(("result", (result, folder, chat["id"])))
        except Exception as e:  # shown in the window instead of crashing the thread
            self.events.put(("error", f"{type(e).__name__}: {e}"))
        finally:
            self.busy = False

    def poll(self) -> List[Event]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out


# --- the window ----------------------------------------------------------------------
_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")


class GuiApp:
    def __init__(self, controller: GuiController):
        import tkinter as tk
        from tkinter import filedialog, font as tkfont, messagebox, scrolledtext, simpledialog, ttk

        self.tk, self.ttk = tk, ttk
        self.filedialog, self.messagebox, self.simpledialog = filedialog, messagebox, simpledialog
        self.c = controller
        self.name = name = controller.persona.name

        root = self.root = tk.Tk()
        root.title(name)
        root.geometry("1240x760")
        root.minsize(900, 540)
        self.style = ttk.Style(root)
        self.style.theme_use("clam")  # the one built-in theme that honours custom colours everywhere

        base = tkfont.nametofont("TkDefaultFont").actual()
        family = base["family"]
        size = int(base["size"]) if int(base["size"]) > 0 else 10
        size = max(10, size)
        self.family, self.size = family, size
        body = (family, size + 1)
        mono = tkfont.nametofont("TkFixedFont").actual()["family"]

        # logo (PNG) for the sidebar and the window icon
        self.logo_small = self.logo_icon = None
        if controller.persona.logo_path:
            try:
                img = tk.PhotoImage(file=str(controller.persona.logo_path))
                self.logo_small = img.subsample(max(1, img.width() // 32))
                self.logo_icon = img.subsample(max(1, img.width() // 64))
                root.iconphoto(True, self.logo_icon)
            except tk.TclError:
                pass

        # ---- sidebar: logo, new chat, saved chats, settings -------------------------
        side = self.sidebar = ttk.Frame(root, style="Side.TFrame", padding=(10, 10))
        side.pack(side="left", fill="y")
        brand = ttk.Frame(side, style="Side.TFrame")
        brand.pack(fill="x")
        if self.logo_small:
            ttk.Label(brand, image=self.logo_small, style="Side.TLabel").pack(side="left", padx=(0, 8))
        ttk.Label(brand, text=name, style="Brand.TLabel").pack(side="left")
        ttk.Button(side, text="+ New chat", command=self.new_chat).pack(fill="x", pady=(10, 8))
        ttk.Label(side, text="Chats", style="SideMuted.TLabel").pack(anchor="w")
        list_row = ttk.Frame(side, style="Side.TFrame")
        list_row.pack(fill="both", expand=True, pady=(4, 6))
        self.chat_list = tk.Listbox(list_row, width=28, activestyle="none", exportselection=False,
                                    relief="flat", highlightthickness=0, font=(family, size))
        bar = ttk.Scrollbar(list_row, orient="vertical", command=self.chat_list.yview)
        self.chat_list.configure(yscrollcommand=bar.set)
        self.chat_list.pack(side="left", fill="both", expand=True)
        bar.pack(side="left", fill="y")
        self.chat_list.bind("<<ListboxSelect>>", self._on_chat_select)
        self.chat_list.bind("<Double-Button-1>", lambda e: self.rename_chat())
        self.chat_ids: List[str] = []
        row = ttk.Frame(side, style="Side.TFrame")
        row.pack(fill="x")
        ttk.Button(row, text="Rename", command=self.rename_chat).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Delete", command=self.delete_chat).pack(side="left", expand=True, fill="x", padx=(4, 0))
        ttk.Button(side, text="⚙  Settings", command=self.open_settings).pack(fill="x", pady=(10, 0))

        # ---- top bar ------------------------------------------------------------
        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)
        top = ttk.Frame(right, padding=(12, 8))
        top.pack(fill="x")
        self.title_lbl = ttk.Label(top, text="New chat", font=(family, size + 3, "bold"))
        self.title_lbl.pack(side="left")
        self.status = ttk.Label(top, text="checking Ollama…", style="Muted.TLabel")
        self.status.pack(side="left", padx=12)
        self.effort = tk.StringVar(value=controller.config.effort)
        eff = ttk.Combobox(top, textvariable=self.effort, values=list(EFFORTS), state="readonly", width=8)
        eff.pack(side="right", padx=(8, 0))
        ttk.Label(top, text="Effort").pack(side="right")
        self.mode_info = {m["id"]: m for m in controller.modes()}
        self.mode_names = {m["name"]: m["id"] for m in self.mode_info.values()}
        self.mode_var = tk.StringVar()
        mode_box = ttk.Combobox(top, textvariable=self.mode_var, values=list(self.mode_names),
                                state="readonly", width=12)
        mode_box.pack(side="right", padx=(8, 16))
        mode_box.bind("<<ComboboxSelected>>", lambda e: self.change_mode(self.mode_names[self.mode_var.get()]))
        ttk.Label(top, text="Mode").pack(side="right")
        self.tier_lbl = ttk.Label(top, text="", style="Muted.TLabel")
        self.tier_lbl.pack(side="right", padx=8)

        main = ttk.PanedWindow(right, orient="horizontal")
        main.pack(fill="both", expand=True, padx=12)

        # ---- conversation ---------------------------------------------------------
        left = ttk.Frame(main)
        self.chat = scrolledtext.ScrolledText(left, wrap="word", font=body, relief="flat",
                                              padx=14, pady=10, state="disabled", cursor="arrow",
                                              highlightthickness=0, borderwidth=0)
        self.chat.pack(fill="both", expand=True)
        self.chat.tag_configure("you", font=(family, size + 1, "bold"), spacing1=14)
        self.chat.tag_configure("bot", font=(family, size + 1, "bold"), spacing1=14)
        self.chat.tag_configure("usermsg", lmargin1=8, lmargin2=8, rmargin=40, spacing1=4, spacing3=4)
        self.chat.tag_configure("bold", font=(family, size + 1, "bold"))
        self.chat.tag_configure("code", font=(mono, size))
        self.chat.tag_configure("muted", font=(family, size))
        self.chat.tag_configure("link", underline=True)
        self.chat.tag_bind("link", "<Enter>", lambda e: self.chat.configure(cursor="hand2"))
        self.chat.tag_bind("link", "<Leave>", lambda e: self.chat.configure(cursor="arrow"))
        self._links: Dict[str, str] = {}
        main.add(left, weight=3)

        # ---- right panel: files, output, steps ------------------------------------------
        panel = ttk.Frame(main, padding=(10, 0, 0, 0))
        ttk.Label(panel, text="Attached files", font=(family, size, "bold")).pack(anchor="w")
        self.files_list = tk.Listbox(panel, height=7, activestyle="none", selectmode="extended",
                                     relief="flat", highlightthickness=1, font=(family, size))
        self.files_list.pack(fill="x", pady=(4, 4))
        row2 = ttk.Frame(panel)
        row2.pack(fill="x")
        ttk.Button(row2, text="Add files…", command=self.add_files).pack(side="left")
        ttk.Button(row2, text="Add folder…", command=self.add_folder).pack(side="left", padx=4)
        ttk.Button(row2, text="Remove", command=self.remove_selected).pack(side="left")
        ttk.Button(row2, text="Clear", command=self.clear_files).pack(side="left", padx=4)

        ttk.Separator(panel).pack(fill="x", pady=10)
        self.write_files = tk.BooleanVar(value=bool(controller.settings.get("write_files")))
        ttk.Checkbutton(panel, text=f"{name} can write files", variable=self.write_files).pack(anchor="w")
        ttk.Label(panel, text="Save files under:").pack(anchor="w", pady=(6, 0))
        out_row = ttk.Frame(panel)
        out_row.pack(fill="x")
        self.out_dir = tk.StringVar(value=str(controller.output_root))
        ttk.Entry(out_row, textvariable=self.out_dir).pack(side="left", fill="x", expand=True)
        ttk.Button(out_row, text="…", width=3, command=self.pick_output).pack(side="left", padx=(4, 0))
        self.open_btn = ttk.Button(panel, text="Open last output folder", command=self.open_output,
                                   state="disabled")
        self.open_btn.pack(anchor="w", pady=6)

        ttk.Separator(panel).pack(fill="x", pady=6)
        ttk.Label(panel, text="Steps", font=(family, size, "bold")).pack(anchor="w")
        self.steps = scrolledtext.ScrolledText(panel, height=12, wrap="word", font=(family, size - 1),
                                               relief="flat", state="disabled", highlightthickness=0)
        self.steps.pack(fill="both", expand=True, pady=(4, 0))
        main.add(panel, weight=1)

        # ---- input -------------------------------------------------------------------
        bottom = ttk.Frame(right, padding=12)
        bottom.pack(fill="x")
        self.progress = ttk.Progressbar(bottom, mode="indeterminate")
        self.now = ttk.Label(bottom, text="", style="Muted.TLabel")
        self.now.pack(fill="x")
        entry_row = ttk.Frame(bottom)
        entry_row.pack(fill="x", pady=(4, 0))
        self.entry = tk.Text(entry_row, height=3, wrap="word", font=body, relief="flat",
                             highlightthickness=1, padx=8, pady=6)
        self.entry.pack(side="left", fill="x", expand=True)
        self.send_btn = ttk.Button(entry_row, text="Send", style="Accent.TButton", command=self.send)
        self.send_btn.pack(side="left", padx=(8, 0), fill="y")
        self.entry.bind("<Return>", self._on_return)
        self.entry.focus_set()

        self.apply_theme(controller.settings)
        self._images: List[Any] = []   # keep PhotoImages alive
        self._live = False             # an answer is streaming into the chat
        self.change_mode(controller.mode_id, save=False)
        self._welcome()
        self.refresh_chats()
        controller.check_ollama()
        root.after(100, self._poll)

    # -- theme -----------------------------------------------------------------------
    def apply_theme(self, settings: Dict[str, Any]) -> None:
        p = resolve_palette(settings)
        s = self.style
        s.configure(".", background=p["bg"], foreground=p["text"], fieldbackground=p["panel"],
                    bordercolor=p["line"], lightcolor=p["bg"], darkcolor=p["bg"], troughcolor=p["line"],
                    focuscolor=p["accent"], selectbackground=p["accent"], selectforeground=p["accent_text"],
                    insertcolor=p["text"], arrowcolor=p["text"])
        s.configure("TFrame", background=p["bg"])
        s.configure("TLabel", background=p["bg"], foreground=p["text"])
        s.configure("Muted.TLabel", background=p["bg"], foreground=p["muted"])
        s.configure("Side.TFrame", background=p["sidebar"])
        s.configure("Side.TLabel", background=p["sidebar"], foreground=p["text"])
        s.configure("SideMuted.TLabel", background=p["sidebar"], foreground=p["muted"])
        s.configure("Brand.TLabel", background=p["sidebar"], foreground=p["text"],
                    font=(self.family, self.size + 5, "bold"))
        s.configure("TButton", background=p["panel"], foreground=p["text"], padding=(10, 4),
                    bordercolor=p["line"], lightcolor=p["panel"], darkcolor=p["panel"])
        s.map("TButton", background=[("disabled", p["bg"]), ("active", mix(p["panel"], p["text"], 0.08))],
              foreground=[("disabled", p["muted"])])
        s.configure("Accent.TButton", background=p["accent"], foreground=p["accent_text"],
                    bordercolor=p["accent"], lightcolor=p["accent"], darkcolor=p["accent"])
        s.map("Accent.TButton", background=[("disabled", p["line"]), ("active", mix(p["accent"], p["text"], 0.15))],
              foreground=[("disabled", p["muted"])])
        s.configure("TCheckbutton", background=p["bg"], foreground=p["text"], indicatorbackground=p["panel"])
        s.map("TCheckbutton", background=[("active", p["bg"])],
              indicatorbackground=[("selected", p["accent"]), ("!selected", p["panel"])])
        s.configure("Panel.TCheckbutton", background=p["panel"], foreground=p["text"],
                    indicatorbackground=p["panel"])
        s.map("Panel.TCheckbutton", background=[("active", p["panel"])],
              indicatorbackground=[("selected", p["accent"]), ("!selected", p["panel"])])
        s.configure("TRadiobutton", background=p["panel"], foreground=p["text"], indicatorbackground=p["panel"])
        s.map("TRadiobutton", background=[("active", p["panel"])],
              indicatorbackground=[("selected", p["accent"]), ("!selected", p["panel"])])
        s.configure("TCombobox", fieldbackground=p["panel"], background=p["panel"], foreground=p["text"])
        s.map("TCombobox", fieldbackground=[("readonly", p["panel"])], foreground=[("readonly", p["text"])],
              selectbackground=[("readonly", p["panel"])], selectforeground=[("readonly", p["text"])])
        s.configure("TEntry", fieldbackground=p["panel"], foreground=p["text"])
        s.configure("Horizontal.TProgressbar", background=p["accent"], troughcolor=p["line"])
        s.configure("TSeparator", background=p["line"])
        s.configure("Vertical.TScrollbar", background=p["panel"], troughcolor=p["bg"], arrowcolor=p["muted"])
        s.configure("Panel.TFrame", background=p["panel"])
        s.configure("Panel.TLabel", background=p["panel"], foreground=p["text"])
        s.configure("PanelMuted.TLabel", background=p["panel"], foreground=p["muted"])
        s.configure("TNotebook", background=p["panel"], borderwidth=0)
        s.configure("TNotebook.Tab", background=p["panel"], foreground=p["muted"], padding=(12, 5), borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", p["bg"])], foreground=[("selected", p["text"])])
        s.configure("Horizontal.TScale", background=p["panel"], troughcolor=p["line"])
        self.root.configure(bg=p["bg"])
        self.root.option_add("*TCombobox*Listbox.background", p["panel"])
        self.root.option_add("*TCombobox*Listbox.foreground", p["text"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", p["accent"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", p["accent_text"])

        for w, bg in ((self.chat, p["bg"]), (self.steps, p["bg"]), (self.entry, p["panel"])):
            w.configure(background=bg, foreground=p["text"], insertbackground=p["text"],
                        selectbackground=p["accent"], selectforeground=p["accent_text"],
                        highlightbackground=p["line"], highlightcolor=p["accent"])
        for lb, bg in ((self.chat_list, p["sidebar"]), (self.files_list, p["panel"])):
            lb.configure(background=bg, foreground=p["text"], selectbackground=p["accent"],
                         selectforeground=p["accent_text"], highlightbackground=p["line"],
                         highlightcolor=p["accent"])
        self.chat.tag_configure("you", foreground=p["link"])
        self.chat.tag_configure("bot", foreground=p["text"])
        self.chat.tag_configure("usermsg", background=p["user"], foreground=p["user_text"])
        self.chat.tag_configure("code", background=p["code"])
        self.chat.tag_configure("muted", foreground=p["muted"])
        self.chat.tag_configure("error", foreground=p["err"])
        self.chat.tag_configure("link", foreground=p["link"])
        self.palette = p

    def open_settings(self) -> None:
        SettingsDialog(self)

    def change_mode(self, mode_id: str, save: bool = True) -> None:
        m = self.mode_info.get(mode_id)
        if not m:
            return
        if save:
            self.c.set_mode(mode_id)
        else:
            self.c.mode_id = mode_id
        self.mode_var.set(m["name"])
        if m.get("effort"):
            self.effort.set(m["effort"])
        self.write_files.set(bool(m.get("write_files")))
        tier = "missing" if m.get("tier") == "missing" else str(m.get("main_tier") or m.get("tier") or "")
        self.tier_lbl.configure(text={"missing": "models missing: shep models pull", "lite": "lite models",
                                      "mid": "mid models", "mixed": "some smaller models"}.get(tier, ""))
        if save:
            self.refresh_chats()

    # -- writing to the conversation ----------------------------------------------------
    def _say(self, tag: str, text: str) -> None:
        self.chat.configure(state="normal")
        self.chat.insert("end", text, (tag,) if tag else ())
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _say_markdown(self, text: str) -> None:
        """Very small markdown: **bold**, `code` and fenced blocks."""
        self.chat.configure(state="normal")
        for i, block in enumerate(text.split("```")):
            if i % 2:
                self.chat.insert("end", re.sub(r"^[\w+-]*\n", "", block).rstrip() + "\n", "code")
                continue
            block = re.sub(r"(?m)^#{1,6}\s+(.*)$", r"**\1**", block)       # headings -> bold
            block = re.sub(r"(?m)^(\s*)[-*]\s+", r"\1• ", block)             # bullets
            for j, part in enumerate(re.split(r"(`[^`\n]+`)", block)):
                if j % 2:
                    self.chat.insert("end", part.strip("`"), "code")
                    continue
                pos = 0
                for m in _MD_BOLD.finditer(part):
                    self.chat.insert("end", part[pos:m.start()])
                    self.chat.insert("end", m.group(1), "bold")
                    pos = m.end()
                self.chat.insert("end", part[pos:])
        self.chat.insert("end", "\n")
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _say_link(self, text: str, target: str) -> None:
        tag = f"link{len(self._links)}"
        self._links[tag] = target
        self.chat.configure(state="normal")
        self.chat.insert("end", text, ("link", tag))
        self.chat.configure(state="disabled")

        def click(_event: Any) -> None:
            self._open_target(target)
        self.chat.tag_bind(tag, "<Button-1>", click)

    def _open_target(self, target: str) -> None:
        if target.startswith("http"):
            webbrowser.open(target)
        else:
            open_in_file_manager(Path(target))  # a folder opens in the file manager, a file in its app

    def _clear_chat(self) -> None:
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self._links.clear()

    def _welcome(self) -> None:
        self._say("muted", f"Ask {self.name} anything. Attach files or folders on the right; tick "
                           f"“{self.name} can write files” to get files back. Past chats are on the left.\n")

    def _show_user(self, text: str, attachments: Sequence[str]) -> None:
        self._say("you", "You\n")
        self._say("usermsg", " " + text.replace("\n", "\n ") + " \n")
        if attachments:
            self._say("muted", "Attached: " + ", ".join(attachments) + "\n")

    def _show_image(self, path: Path, label: str) -> None:
        try:
            img = self.tk.PhotoImage(file=str(path))
        except Exception:
            return
        img = img.subsample(max(1, img.width() // 220))
        self._images.append(img)
        self.chat.configure(state="normal")
        self.chat.image_create("end", image=img, padx=4, pady=4)
        self.chat.configure(state="disabled")

    def _copy(self, text: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.now.configure(text="Copied to the clipboard")

    def _say_action(self, text: str, action: Any) -> None:
        tag = f"act{len(self._links)}"
        self._links[tag] = text
        self.chat.configure(state="normal")
        self.chat.insert("end", text, ("link", tag))
        self.chat.configure(state="disabled")
        self.chat.tag_bind(tag, "<Button-1>", lambda e: action())

    def _show_answer(self, answer: str, sources: Sequence[Dict[str, Any]], files: Sequence[Dict[str, Any]],
                     folder: Optional[Path], problems: Sequence[str], timing: str, bibtex: str = "") -> None:
        self._say("bot", f"{self.name}\n")
        self._say_markdown(answer)
        if sources:
            self._say("muted", "Sources\n")
            for s in sources:
                if s.get("kind") == "file":
                    self._say("muted", f"  [{s['number']}] {s['title']} (your file)\n")
                else:
                    self._say("muted", f"  [{s['number']}] ")
                    self._say_link(s.get("title") or s["url"], s["url"])
                    self._say("muted", "\n")
        if files:
            images = [f for f in files if f.get("kind") == "image" or f["path"].lower().endswith(".png")]
            if folder and images:
                for f in images[:4]:
                    self._show_image(folder / f["path"], f["path"])
                self._say("", "\n")
            self._say("muted", f"Wrote {len(files)} file(s)")
            if folder:
                self._say("muted", ": ")
                self._say_link(str(folder), str(folder))
            self._say("muted", "\n" + "".join(f"  • {f['path']}\n" for f in files[:20] if f not in images))
            stl = next((f for f in files if f["path"].lower().endswith(".stl")), None)
            if folder and stl:
                self._say("muted", "  ")
                self._say_link("Open the STL", str(folder / stl["path"]))
                self._say("muted", " (in your default 3D viewer or slicer)\n")
        if bibtex:
            n = bibtex.count("\n@") + (1 if bibtex.startswith("@") else 0)
            self._say("muted", f"BibTeX for {n} reference(s): ")
            self._say_action("Copy BibTeX", lambda b=bibtex: self._copy(b))
            self._say("muted", "\n")
        for p in problems:
            self._say("error", f"  {p}\n")
        if timing:
            self._say("muted", f"{timing}\n")

    def _step(self, text: str, clear: bool = False) -> None:
        self.steps.configure(state="normal")
        if clear:
            self.steps.delete("1.0", "end")
        if text:
            self.steps.insert("end", text + "\n")
        self.steps.configure(state="disabled")
        self.steps.see("end")

    # -- chats ------------------------------------------------------------------------
    def refresh_chats(self) -> None:
        chats = self.c.chats()
        self.chat_ids = [c["id"] for c in chats]
        self.chat_list.delete(0, "end")
        for c in chats:
            self.chat_list.insert("end", "  " + c["title"])
        if self.c.chat_id in self.chat_ids:
            i = self.chat_ids.index(self.c.chat_id)
            self.chat_list.selection_clear(0, "end")
            self.chat_list.selection_set(i)
            self.chat_list.see(i)

    def _selected_chat(self) -> Optional[str]:
        sel = self.chat_list.curselection()
        return self.chat_ids[sel[0]] if sel and sel[0] < len(self.chat_ids) else None

    def _on_chat_select(self, _event: Any) -> None:
        chat_id = self._selected_chat()
        if not chat_id or chat_id == self.c.chat_id:
            return
        if self.c.busy:
            self.refresh_chats()  # put the selection back while an answer is running
            return
        chat = self.c.open_chat(chat_id)
        if not chat:
            return
        self._clear_chat()
        self.title_lbl.configure(text=chat["title"])
        self._step("", clear=True)
        self.change_mode(self.c.mode_id, save=False)
        for m in chat["messages"]:
            if m["role"] == "user":
                self._show_user(m["content"], m.get("attachments") or [])
            else:
                timing = f"{m['effort']} effort · {round(m.get('elapsed') or 0)}s" if m.get("effort") else ""
                self._show_answer(m["content"], m.get("sources") or [], m.get("files") or [],
                                  self.c.files_location(m), m.get("file_problems") or [], timing,
                                  m.get("bibtex") or "")
        if not chat["messages"]:
            self._welcome()

    def new_chat(self) -> None:
        if self.c.busy:
            return
        self.c.new_chat()
        self._clear_chat()
        self.title_lbl.configure(text="New chat")
        self._step("", clear=True)
        self.chat_list.selection_clear(0, "end")
        self._welcome()

    def rename_chat(self) -> None:
        chat_id = self._selected_chat()
        if not chat_id:
            return
        current = next((c["title"] for c in self.c.chats() if c["id"] == chat_id), "")
        title = self.simpledialog.askstring("Rename chat", "New name:", initialvalue=current, parent=self.root)
        if title and title.strip() and self.c.rename_chat(chat_id, title):
            if chat_id == self.c.chat_id:
                self.title_lbl.configure(text=title.strip())
            self.refresh_chats()

    def delete_chat(self) -> None:
        chat_id = self._selected_chat()
        if not chat_id:
            return
        title = next((c["title"] for c in self.c.chats() if c["id"] == chat_id), "this chat")
        if not self.messagebox.askyesno("Delete chat", f"Delete “{title}”?", parent=self.root):
            return
        was_open = chat_id == self.c.chat_id
        if self.c.delete_chat(chat_id):
            if was_open:
                self.new_chat()
            self.refresh_chats()

    # -- files ------------------------------------------------------------------------
    def _refresh_files(self) -> None:
        self.files_list.delete(0, "end")
        for p in self.c.attachments:
            self.files_list.insert("end", self.c.label(p))

    def add_files(self) -> None:
        self.c.add_paths(self.filedialog.askopenfilenames(title="Attach files"))
        self._refresh_files()

    def add_folder(self) -> None:
        folder = self.filedialog.askdirectory(title="Attach a folder")
        if folder:
            self.c.add_paths([folder])
            self._refresh_files()

    def remove_selected(self) -> None:
        for i in sorted(self.files_list.curselection(), reverse=True):
            self.c.remove(i)
        self._refresh_files()

    def clear_files(self) -> None:
        self.c.clear()
        self._refresh_files()

    def pick_output(self) -> None:
        folder = self.filedialog.askdirectory(title=f"Save {self.name}'s files under…")
        if folder:
            self.out_dir.set(folder)
            self.c.save_settings(output_dir=folder)

    def open_output(self) -> None:
        if self.c.last_folder:
            open_in_file_manager(self.c.last_folder)

    # -- sending ---------------------------------------------------------------------
    def _on_return(self, event: Any) -> Optional[str]:
        if event.state & 0x0001:  # Shift+Enter: new line
            return None
        self.send()
        return "break"

    def send(self) -> None:
        question = self.entry.get("1.0", "end").strip()
        if not question or self.c.busy:
            return
        out = Path(self.out_dir.get()).expanduser()
        if out != self.c.output_root:
            self.c.output_root = out
            self.c.save_settings(output_dir=str(out))
        if not self.c.ask(question, self.effort.get(), self.write_files.get()):
            return
        self.entry.delete("1.0", "end")
        self._show_user(question, [self.c.label(p) for p in self.c.attachments])
        if self.c.chat_id is None:
            self.title_lbl.configure(text=question[:60])
        self._step(f"— {self.effort.get()} effort —", clear=True)
        self.send_btn.configure(state="disabled")
        self.progress.pack(fill="x", before=self.now)
        self.progress.start(12)
        self.now.configure(text="Thinking…")

    def _done(self) -> None:
        self.progress.stop()
        self.progress.pack_forget()
        self.send_btn.configure(state="normal")
        self.now.configure(text="")
        self.entry.focus_set()

    def _live_token(self, text: str, reset: bool) -> None:
        """Show the answer as it's written; the formatted version replaces it when it's done."""
        self.chat.configure(state="normal")
        if not self._live:
            self._live = True
            self.chat.mark_set("livehead", "end-1c")
            self.chat.mark_gravity("livehead", "left")
            self.chat.insert("end", f"{self.name}\n", ("bot",))
            self.chat.mark_set("livebody", "end-1c")
            self.chat.mark_gravity("livebody", "left")
        if reset:
            self.chat.delete("livebody", "end-1c")
        self.chat.insert("end", text)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _drop_live(self) -> None:
        if self._live:
            self.chat.configure(state="normal")
            self.chat.delete("livehead", "end-1c")
            self.chat.configure(state="disabled")
            self._live = False

    def _poll(self) -> None:
        for kind, data in self.c.poll():
            if kind == "progress":
                stage, msg, t = data
                stamp = f"{t:5.1f}s  " if isinstance(t, (int, float)) else ""
                self.now.configure(text=f"{stage}: {msg}"[:160])
                self._step(f"{stamp}{stage}: {msg}")
                if stage == "models":
                    self._say("error", f"{msg}\n")
            elif kind == "token":
                self._live_token(*data)
            elif kind == "result":
                self._drop_live()
                result, folder, _chat_id = data
                self._show_answer(result.answer, [s.__dict__ for s in result.sources],
                                  [{"path": f.path, "size": f.size, "kind": f.kind} for f in result.files],
                                  folder, result.file_problems, result.timing(), result.bibtex)
                if folder:
                    self.open_btn.configure(state="normal")
                self._done()
                self.refresh_chats()
            elif kind == "error":
                self._drop_live()
                self._say("error", f"Something went wrong: {data}\n")
                self._done()
            elif kind == "status":
                self.status.configure(text=data)
        self.root.after(100, self._poll)

    def run(self) -> None:
        self.root.mainloop()


class SettingsDialog:
    """Theme (system / light / dark / custom with two colours) and defaults. Changes preview live."""

    def __init__(self, app: GuiApp):
        tk, ttk = app.tk, app.ttk
        from tkinter import colorchooser

        self.app, self.colorchooser = app, colorchooser
        self.original = dict(app.c.settings)
        s = self.original
        win = self.win = tk.Toplevel(app.root)
        win.title("Settings")
        win.transient(app.root)
        win.resizable(False, False)
        win.configure(bg=app.palette["panel"])
        outer = ttk.Frame(win, padding=14, style="Panel.TFrame")
        outer.pack(fill="both", expand=True)
        tabs = ttk.Notebook(outer)
        tabs.pack(fill="both", expand=True)
        body = ttk.Frame(tabs, padding=14, style="Panel.TFrame")
        persona_tab = ttk.Frame(tabs, padding=14, style="Panel.TFrame")
        models_tab = ttk.Frame(tabs, padding=14, style="Panel.TFrame")
        tabs.add(body, text="Look")
        tabs.add(persona_tab, text="Personality")
        tabs.add(models_tab, text="Models")

        ttk.Label(body, text="Theme", style="Panel.TLabel", font=(app.family, app.size + 1, "bold")).pack(anchor="w")
        self.theme = tk.StringVar(value=s.get("theme", "system"))
        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(anchor="w", pady=(4, 8))
        for value, label in (("system", "System"), ("light", "Light"), ("dark", "Dark"), ("custom", "Custom")):
            ttk.Radiobutton(row, text=label, value=value, variable=self.theme,
                            command=self.preview).pack(side="left", padx=(0, 12))

        self.colours = ttk.Frame(body, style="Panel.TFrame")
        self.primary = s.get("primary", "#1e2a38")
        self.secondary = s.get("secondary", "#e8553e")
        # clickable colour swatches (labels, because macOS ignores button background colours)
        self.p_btn = tk.Label(self.colours, width=5, height=1, relief="solid", borderwidth=1, cursor="hand2")
        self.s_btn = tk.Label(self.colours, width=5, height=1, relief="solid", borderwidth=1, cursor="hand2")
        self.p_btn.bind("<Button-1>", lambda e: self.pick("primary"))
        self.s_btn.bind("<Button-1>", lambda e: self.pick("secondary"))
        self.p_btn.grid(row=0, column=0, padx=(0, 8), pady=4)
        ttk.Label(self.colours, text="Primary — background", style="Panel.TLabel").grid(row=0, column=1, sticky="w")
        self.s_btn.grid(row=1, column=0, padx=(0, 8), pady=4)
        ttk.Label(self.colours, text="Secondary — buttons, your messages, links",
                  style="Panel.TLabel").grid(row=1, column=1, sticky="w")
        ttk.Label(self.colours, text="Text switches between black and white to stay readable.",
                  style="PanelMuted.TLabel").grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 0))

        ttk.Label(models_tab, text="Models for each mode", style="Panel.TLabel",
                  font=(app.family, app.size + 1, "bold")).pack(anchor="w")
        for m in app.c.modes():
            state = ("missing: " + ", ".join(m["missing"])) if m["tier"] == "missing" else \
                f"{m['tier']}: " + ", ".join(sorted(set(m["models"].values())))
            ttk.Label(models_tab, text=f"{m['name']} — {state}", style="PanelMuted.TLabel",
                      wraplength=420).pack(anchor="w", pady=1)
        ttk.Label(models_tab, text="Download with  shep models pull  (or --lite for smaller models).",
                  style="PanelMuted.TLabel").pack(anchor="w", pady=(4, 0))

        self._build_personality(persona_tab, s.get("personality") or {})

        foot = ttk.Frame(outer, style="Panel.TFrame")
        foot.pack(fill="x", pady=(12, 0))
        ttk.Button(foot, text="Save", style="Accent.TButton", command=self.save).pack(side="right")
        ttk.Button(foot, text="Cancel", command=self.cancel).pack(side="right", padx=8)
        win.protocol("WM_DELETE_WINDOW", self.cancel)
        self.preview()
        win.grab_set()

    # -- personality tab ------------------------------------------------------------
    def _build_personality(self, tab: Any, saved: Dict[str, Any]) -> None:
        tk, ttk, app = self.app.tk, self.app.ttk, self.app
        name = app.c.assistant.persona.name
        ttk.Label(tab, text=f"What should {name} call you?", style="Panel.TLabel").pack(anchor="w")
        self.user_name = tk.StringVar(value=saved.get("user_name", ""))
        ttk.Entry(tab, textvariable=self.user_name, width=32).pack(anchor="w", pady=(2, 0))
        ttk.Label(tab, text="Leave it empty to skip names.", style="PanelMuted.TLabel").pack(anchor="w", pady=(0, 8))

        self.traits = app.c.assistant.persona.describe_traits()
        grid = ttk.Frame(tab, style="Panel.TFrame")
        grid.pack(fill="x")
        self.trait_vars: Dict[str, Any] = {}
        self.trait_say: Dict[str, Any] = {}
        self.trait_val: Dict[str, Any] = {}
        self.trait_scales: Dict[str, Any] = {}
        values = saved.get("traits") or {}
        for i, tr in enumerate(self.traits):
            var = tk.IntVar(value=int(values.get(tr["id"], tr["default"])))
            self.trait_vars[tr["id"]] = var
            r = i * 2
            ttk.Label(grid, text=tr["label"], style="Panel.TLabel", width=11).grid(row=r, column=0, sticky="w")
            ttk.Label(grid, text=tr["low"], style="PanelMuted.TLabel").grid(row=r, column=1, sticky="e", padx=(0, 4))
            self.trait_val[tr["id"]] = ttk.Label(grid, style="Panel.TLabel", width=3)
            self.trait_say[tr["id"]] = ttk.Label(grid, style="PanelMuted.TLabel", wraplength=470)
            scale = ttk.Scale(grid, from_=0, to=10, orient="horizontal", length=170,
                              command=lambda v, t=tr, var=var: self._slide(t, var, v))
            scale.set(var.get())
            scale.grid(row=r, column=2)
            ttk.Label(grid, text=tr["high"], style="PanelMuted.TLabel").grid(row=r, column=3, sticky="w", padx=(4, 8))
            self.trait_val[tr["id"]].grid(row=r, column=4)
            self.trait_say[tr["id"]].grid(row=r + 1, column=0, columnspan=5, sticky="w", pady=(0, 6))
            self.trait_scales[tr["id"]] = scale
            self._paint(tr, var.get())

        ttk.Label(tab, text="Anything else about how it talks", style="Panel.TLabel").pack(anchor="w", pady=(6, 2))
        self.extra = tk.Text(tab, height=2, width=56, wrap="word", relief="solid", borderwidth=1,
                             background=app.palette["bg"], foreground=app.palette["text"],
                             insertbackground=app.palette["text"], font=(app.family, app.size))
        self.extra.insert("1.0", saved.get("extra", ""))
        self.extra.pack(anchor="w", fill="x")
        ttk.Label(tab, text="Personality only changes wording, never facts or citations. "
                            "Discord uses the sliders too, but not your name.",
                  style="PanelMuted.TLabel", wraplength=470).pack(anchor="w", pady=(6, 0))
        ttk.Button(tab, text=f"Reset to {name}'s defaults", command=self._reset).pack(anchor="w", pady=(8, 0))

    def _slide(self, tr: Dict[str, Any], var: Any, value: str) -> None:
        v = int(round(float(value)))
        var.set(v)
        self._paint(tr, v)

    def _paint(self, tr: Dict[str, Any], v: int) -> None:
        from .persona import _band
        self.trait_val[tr["id"]].configure(text=str(v))
        self.trait_say[tr["id"]].configure(text=tr["bands"][_band(v)] or "No instruction: the model's natural tone.")

    def _reset(self) -> None:
        for tr in self.traits:
            self.trait_vars[tr["id"]].set(tr["default"])
            self.trait_scales[tr["id"]].set(tr["default"])
            self._paint(tr, tr["default"])
        self.user_name.set("")
        self.extra.delete("1.0", "end")

    def personality(self) -> Dict[str, Any]:
        traits: Dict[str, Optional[int]] = {}
        for tr in self.traits:
            v = int(self.trait_vars[tr["id"]].get())
            traits[tr["id"]] = None if v == tr["default"] else v
        return {"traits": traits, "user_name": self.user_name.get(), "extra": self.extra.get("1.0", "end").strip()}

    def _current(self) -> Dict[str, Any]:
        return {"theme": self.theme.get(), "primary": self.primary, "secondary": self.secondary}

    def preview(self) -> None:
        if self.theme.get() == "custom":
            self.colours.pack(anchor="w", fill="x", after=self.colours.master.winfo_children()[1])
        else:
            self.colours.pack_forget()
        self.p_btn.configure(bg=self.primary)
        self.s_btn.configure(bg=self.secondary)
        self.app.apply_theme(self._current())
        self.win.configure(bg=self.app.palette["panel"])

    def pick(self, which: str) -> None:
        start = self.primary if which == "primary" else self.secondary
        _, chosen = self.colorchooser.askcolor(color=start, parent=self.win,
                                               title="Primary (background)" if which == "primary" else
                                               "Secondary (accents)")
        if chosen:
            if which == "primary":
                self.primary = chosen
            else:
                self.secondary = chosen
            self.preview()

    def save(self) -> None:
        self.app.c.save_settings(**self._current(), personality=self.personality())
        self.app.apply_theme(self.app.c.settings)
        self.win.destroy()

    def cancel(self) -> None:
        self.app.apply_theme(self.original)
        self.win.destroy()


def run_gui(config: Config, persona: Optional[Persona] = None) -> int:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        print("The desktop app needs tkinter.\n"
              "  Windows/macOS: it comes with the python.org installer.\n"
              "  Ubuntu/Debian: sudo apt install python3-tk\n"
              "Or use the web page instead:  shep serve", file=sys.stderr)
        return 1
    GuiApp(GuiController(config, persona)).run()
    return 0
