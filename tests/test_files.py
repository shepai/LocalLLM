"""Files in, files out: loading, safety, the loop, server, Discord and the GUI controller."""
import base64
import io
import json
import time
import urllib.request
import zipfile

import pytest

from ponder import Config, Researcher, load_bytes, load_inputs
from ponder.cli import _ask_parser
from ponder.discord_bot import bundle_outputs, format_answer, parse_flags
from ponder.files import (FileError, OutputFile, parse_file_blocks, safe_relpath, write_outputs,
                          zip_outputs)
from ponder.gui import GuiController, answer_folder
from ponder.llm import ChatResponse
from ponder.server import PonderHTTPServer
from ponder.service import Assistant

from test_pipeline import FakeFetcher, FakeLLM, FakeSearch
from test_shep import _post


class FileLLM(FakeLLM):
    """Routes to direct when files are attached; cites F1; writes files when asked."""

    def chat(self, model, messages, **kw):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "decide how" in system:
            self.calls.append((model, system[:40], kw.get("think")))
            self.messages.append(messages)
            mode = "direct" if "attached these files" in user else "research"
            return ChatResponse(json.dumps({"mode": mode, "reason": "r", "standalone_question": "q"}))
        if "Think the problem through" in system or "writing the final answer" in system:
            self.calls.append((model, system[:40], kw.get("think")))
            self.messages.append(messages)
            text = "Here is the summary [F1]."
            if "<<<FILE" in system:
                text += ("\n\n<<<FILE notes/summary.md>>>\n# Summary\nWidgets are gadgets.\n<<<END FILE>>>\n"
                         "<<<FILE ../evil.sh>>>\nrm -rf /\n<<<END FILE>>>\nDone.")
            return ChatResponse(text)
        return super().chat(model, messages, **kw)


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "project"
    (d / "src").mkdir(parents=True)
    (d / ".git").mkdir()
    (d / "node_modules").mkdir()
    (d / "README.md").write_text("# Widget project\nWidgets are small gadgets.")
    (d / "src" / "main.py").write_text("print('hello widgets')\n")
    (d / ".git" / "config").write_text("secret")
    (d / "node_modules" / "x.js").write_text("junk")
    (d / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    (d / "blob.dat").write_bytes(b"\x00\x01\x02" * 100)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", "<w:document><w:p><w:t>Docx says hi &amp; bye</w:t></w:p></w:document>")
    (d / "notes.docx").write_bytes(buf.getvalue())
    return d


# --- loading ------------------------------------------------------------------------
def test_load_folder_skips_junk(folder):
    files = load_inputs([folder])
    paths = [f.path for f in files]
    assert paths == ["project/README.md", "project/notes.docx", "project/src/main.py"]
    assert [f.id for f in files] == ["F1", "F2", "F3"]
    assert "Docx says hi & bye" in files[1].text


def test_load_single_file_and_missing(folder):
    assert load_inputs([folder / "README.md"])[0].path == "README.md"
    with pytest.raises(FileError):
        load_inputs([folder / "nope.txt"])


def test_load_bytes_cleans_names():
    files = load_bytes([("../../etc/passwd", b"hi"), ("C:\\Users\\me\\a.txt", b"yo"), ("bin.png", b"\x89PNG")])
    assert [f.path for f in files] == ["etc/passwd", "Users/me/a.txt"]


# --- output safety ----------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["/etc/passwd", "../x", "a/../../x", "C:/x", "~/x", "a:b", "", "con?"])
def test_safe_relpath_refuses(bad):
    assert safe_relpath(bad) is None


def test_safe_relpath_normalises():
    assert safe_relpath("./src//main.py") == "src/main.py"
    assert safe_relpath("src\\win\\path.txt") == "src/win/path.txt"


def test_parse_blocks():
    text = ("Made two files.\n<<<FILE a.md>>>\nA\n<<<END FILE>>>\n<<<FILE /abs.txt>>>\nX\n<<<END FILE>>>\n"
            "<<<FILE a.md>>>\nA2\n<<<END FILE>>>\n<<<FILE empty.txt>>>\n<<<END FILE>>>\n<<<FILE open.txt>>>\nnever closed")
    cleaned, files, problems = parse_file_blocks(text)
    assert [(f.path, f.content) for f in files] == [("a.md", "A2"), ("empty.txt", "")]
    assert "`a.md`" in cleaned and "<<<" not in cleaned
    assert len(problems) == 2


def test_write_outputs_all_or_nothing(tmp_path):
    files = [OutputFile("x/a.txt", "1"), OutputFile("b.txt", "2")]
    written = write_outputs(files, tmp_path)
    assert (tmp_path / "x" / "a.txt").read_text() == "1" and len(written) == 2
    with pytest.raises(FileError):
        write_outputs([OutputFile("new.txt", "n"), OutputFile("b.txt", "3")], tmp_path)
    assert not (tmp_path / "new.txt").exists()          # nothing written
    write_outputs([OutputFile("b.txt", "3")], tmp_path, force=True)
    assert (tmp_path / "b.txt").read_text() == "3"
    with pytest.raises(FileError):
        write_outputs([OutputFile("../escape.txt", "!")], tmp_path)


def test_zip_outputs():
    z = zipfile.ZipFile(io.BytesIO(zip_outputs([OutputFile("d/a.txt", "hi")])))
    assert z.read("d/a.txt") == b"hi"


# --- the loop ------------------------------------------------------------------------------
def test_files_go_to_writer_and_are_cited(folder, tmp_path):
    llm = FileLLM()
    r = Researcher(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    res = r.run("summarise my project", files=load_inputs([folder]), output=True)
    assert res.mode == "direct"
    sent = llm.messages[-1][-1]["content"]
    assert '<file id="F1" path="project/README.md">' in sent and "hello widgets" in sent
    assert res.sources[0].kind == "file" and res.sources[0].title == "project/README.md"
    assert "[1]" in res.answer and "(attached file)" in res.format()
    assert [f.path for f in res.files] == ["notes/summary.md"]
    assert res.file_problems  # ../evil.sh refused
    assert res.inputs == ["project/README.md", "project/notes.docx", "project/src/main.py"]
    saved = res.save_files(str(tmp_path / "out"))
    assert (tmp_path / "out" / "notes" / "summary.md").exists() and len(saved) == 1


def test_no_file_blocks_without_output(folder):
    llm = FileLLM()
    r = Researcher(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    res = r.run("summarise", files=load_inputs([folder]))
    assert res.files == [] and "<<<FILE" not in llm.messages[-1][0]["content"]


def test_big_folder_uses_excerpts(tmp_path):
    d = tmp_path / "big"
    d.mkdir()
    for i in range(30):
        topic = "robot tactile sensors" if i == 7 else "cooking pasta recipes"
        (d / f"doc{i:02d}.md").write_text(("\n\n".join([f"Paragraph about {topic} number {k}." * 8 for k in range(12)])))
    llm = FileLLM()
    r = Researcher(Config.from_effort("low"), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    r.run("what do my notes say about tactile sensors?", files=load_inputs([d]))
    sent = llm.messages[-1][-1]["content"]
    assert 'path="big/doc07.md" excerpt="true"' in sent
    assert len(sent) < 12_000          # stayed within the low-effort budget (6k chars + framing)
    assert "Also attached but not shown" in sent


def test_research_mode_with_files_cites_both(folder):
    class Both(FakeLLM):
        def chat(self, model, messages, **kw):
            if "writing the final answer" in messages[0]["content"]:
                self.messages.append(messages)
                return ChatResponse("Web says [N1]; your file says [F1].")
            return super().chat(model, messages, **kw)
    llm = Both(solve_on_round=1)
    r = Researcher(Config(max_rounds=1), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    res = r.run("compare", files=load_inputs([folder / "README.md"]))
    assert [s.kind for s in res.sources] == ["web", "file"]
    assert "<file id=\"F1\"" in llm.messages[-1][-1]["content"]


# --- server ------------------------------------------------------------------------------
def test_server_upload_and_download():
    a = Assistant(Config(), llm=FileLLM(), search=FakeSearch(), fetcher=FakeFetcher())
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, quiet=True)
    import threading
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    try:
        body = {"question": "summarise", "output": True,
                "files": [{"name": "notes/a.md", "data": base64.b64encode(b"Widgets!").decode()}]}
        events = [json.loads(l) for l in _post(base + "/api/ask", body).read().decode().splitlines() if l.strip()]
        final = events[-1]
        assert final["type"] == "result" and final["inputs"] == ["notes/a.md"]
        assert final["files"][0]["path"] == "notes/summary.md" and final["files_id"]
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"{base}/api/files/{final['files_id']}.zip").read()))
        assert z.namelist() == ["notes/summary.md"]
        one = urllib.request.urlopen(f"{base}/api/files/{final['files_id']}/notes/summary.md").read()
        assert one.startswith(b"# Summary")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/api/files/nope.zip")
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(base + "/api/ask", {"question": "q", "files": [{"name": "a", "data": "!!notb64"}]})
        assert e.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


# --- discord ---------------------------------------------------------------------------------
def test_discord_flags_and_bundles():
    assert parse_flags("!files !low make it") == ("low", True, "make it")
    assert parse_flags("!high hi") == ("high", False, "hi")
    assert parse_flags("!nope hi") == (None, False, "!nope hi")
    few = [OutputFile("a.md", "1"), OutputFile("b.py", "2")]
    assert [n for n, _ in bundle_outputs(few)] == ["a.md", "b.py"]
    assert [n for n, _ in bundle_outputs([OutputFile("d/a.md", "1")])] == ["shep-files.zip"]
    assert [n for n, _ in bundle_outputs([OutputFile(f"{i}.md", "x") for i in range(9)])] == ["shep-files.zip"]


def test_discord_format_file_sources(folder):
    r = Researcher(Config(), llm=FileLLM(), search=FakeSearch(), fetcher=FakeFetcher())
    res = r.run("summarise", files=load_inputs([folder / "README.md"]))
    out = format_answer(res)
    assert "`README.md` (attached file)" in out and "<>" not in out


# --- GUI controller (no display needed) -----------------------------------------------------
def test_gui_controller_round_trip(folder, tmp_path):
    c = GuiController(Config(), llm=FileLLM(), search=FakeSearch(), fetcher=FakeFetcher(),
                      output_root=tmp_path / "outs")
    assert c.add_paths([str(folder), str(folder), str(tmp_path / "missing")]) == [folder]
    assert c.label(folder) == "project/"
    assert c.ask("summarise my project", "low", True)
    assert not c.ask("second question while busy", "low", True)
    events = []
    deadline = time.time() + 10
    while not any(k in ("result", "error") for k, _ in events) and time.time() < deadline:
        events += c.poll()
        time.sleep(0.02)
    kinds = [k for k, _ in events]
    assert "progress" in kinds and kinds[-1] == "result", events[-1]
    result, out, chat_id = events[-1][1]
    assert out.parent == tmp_path / "outs" and (out / "notes" / "summary.md").exists()
    assert c.last_folder == out and not c.busy
    saved = c.store.get(chat_id)
    assert c.chat_id == chat_id and len(saved["messages"]) == 2
    assert saved["messages"][1]["files_folder"] == str(out)
    assert c.files_location(saved["messages"][1]) == out
    c.new_chat()
    assert c.chat_id is None


def test_gui_reports_errors(tmp_path):
    c = GuiController(Config(), llm=FileLLM(), search=FakeSearch(), fetcher=FakeFetcher())
    empty = tmp_path / "empty"
    empty.mkdir()
    c.add_paths([str(empty)])
    c.ask("q", "low", False)
    deadline = time.time() + 5
    events = []
    while not events and time.time() < deadline:
        events = [e for e in c.poll() if e[0] in ("error", "result")]
        time.sleep(0.02)
    assert events[0][0] == "error" and "readable text" in events[0][1]


def test_answer_folder_unique(tmp_path):
    a = answer_folder(tmp_path, "Make me a Revision Sheet!")
    a.mkdir()
    b = answer_folder(tmp_path, "Make me a Revision Sheet!")
    assert a != b and "make-me-a-revision-sheet" in a.name


def test_cli_file_flags():
    args = _ask_parser().parse_args(["-i", "notes/", "-i", "paper.pdf", "-o", "out", "--force", "go"])
    assert args.input == ["notes/", "paper.pdf"] and args.output == "out" and args.force
