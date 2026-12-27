"""Files SHEP writes: kept per chat in user-content, zipped, logged in index.csv, cleared after 30 days."""
import csv
import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile

import pytest

from ponder.files import OutputFile
from ponder.store import ChatStore


def files():
    return [OutputFile("src/main.py", "print('hi')\n"), OutputFile("README.md", "# demo\n"),
            OutputFile("model.stl", data=b"\x00" * 120)]


def test_saved_per_chat_zipped_and_indexed(tmp_path):
    st = ChatStore(tmp_path)
    oid = st.save_outputs(files(), "chat123")
    folder = tmp_path / "user-content" / "chat123" / oid
    assert (folder / "src" / "main.py").read_text() == "print('hi')\n"
    z = zipfile.ZipFile(tmp_path / "user-content" / "chat123" / f"{oid}.zip")
    assert sorted(z.namelist()) == ["README.md", "model.stl", "src/main.py"]
    rows = list(csv.DictReader(open(tmp_path / "user-content" / "index.csv", encoding="utf-8")))
    assert rows[0]["files_id"] == oid and rows[0]["chat_id"] == "chat123" and rows[0]["files"] == "3"
    assert rows[0]["status"] == "active" and rows[0]["expires"] > rows[0]["created"]
    assert [f.path for f in st.load_outputs(oid)] == ["README.md", "model.stl", "src/main.py"]
    single = st.save_outputs([OutputFile("one.txt", "x")], "chat123")
    assert st.content.zip_for(single) is None                       # one file: no zip needed


def test_old_content_is_cleared_and_logged(tmp_path):
    st = ChatStore(tmp_path)
    old = st.save_outputs(files(), "chatA")
    new = st.save_outputs(files(), "chatB")
    removed = st.content.clean(now=time.time() + 31 * 86400 - 3600)   # 31 days on, the newer one is 30d23h old
    assert set(removed) == {old, new}
    st2 = ChatStore(tmp_path)
    rows = {r["files_id"]: r for r in st2.content.rows()}
    assert rows[old]["status"] == "deleted" and rows[old]["deleted"]
    assert not (tmp_path / "user-content" / "chatA").exists()        # empty chat folder removed too
    assert st2.load_outputs(old) is None and st2.content.expired(old)


def test_clean_keeps_recent_files(tmp_path):
    st = ChatStore(tmp_path)
    oid = st.save_outputs(files(), "chatA")
    assert st.content.clean(now=time.time() + 29 * 86400) == []
    assert st.load_outputs(oid)


def test_older_answers_move_into_user_content(tmp_path):
    legacy = tmp_path / "files" / "AbCdEfGh123456"
    legacy.mkdir(parents=True)
    (legacy / "notes.md").write_text("old answer")
    st = ChatStore(tmp_path)
    assert not (tmp_path / "files").exists()
    assert st.load_outputs("AbCdEfGh123456")[0].content == "old answer"
    assert st.content.row("AbCdEfGh123456")["status"] == "active"


def test_server_serves_the_saved_zip_and_says_when_files_are_gone(tmp_path):
    from ponder import Config
    from ponder.server import PonderHTTPServer
    from ponder.service import Assistant
    from test_pipeline import FakeFetcher, FakeLLM, FakeSearch
    st = ChatStore(tmp_path)
    oid = st.save_outputs(files(), "chat1")
    a = Assistant(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher())
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, quiet=True, store=st)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    try:
        r = urllib.request.urlopen(f"{base}/api/files/{oid}.zip")
        assert r.headers["Content-Type"] == "application/zip"
        assert len(zipfile.ZipFile(io.BytesIO(r.read())).namelist()) == 3
        assert json.loads(urllib.request.urlopen(base + "/api/info").read())["keep_days"] == 30
        st.content.clean(now=time.time() + 40 * 86400)
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"{base}/api/files/{oid}/README.md")
        assert e.value.code == 410 and b"removed on" in e.value.read()
    finally:
        httpd.shutdown()
        httpd.server_close()
