"""Serve the build in a clean directory mounted at its actual Pages base."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
import threading


class Static(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if "404" in str(args):
            super().log_message(fmt, *args)


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "dist/site"
    assert (folder / "index.html").is_file(), "Run pnpm run build first"
    assert not any(p.is_symlink() for p in folder.rglob("*"))
    source = (folder / "index.html").read_text(encoding="utf-8")
    match = re.search(r'(?:src|href)="(/(?:[\w.-]+/)*?)assets/app\.[^"]+\.js"', source)
    assert match, "No VitePress entry script"
    prefix = match.group(1)
    assert all(p not in {".", ".."} for p in prefix.split("/"))
    expected = os.environ.get("HANDBOOK_BASE")
    if expected:
        assert prefix == expected.rstrip("/") + "/", (prefix, expected)
    with tempfile.TemporaryDirectory(prefix="handbook-site-") as temp:
        mount = Path(temp) / prefix.strip("/")
        shutil.copytree(folder, mount, dirs_exist_ok=True)
        handler = partial(Static, directory=temp)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                print("Testing VitePress at", prefix, flush=True)
                env = dict(os.environ, BOOK_URL=f"http://127.0.0.1:{server.server_port}{prefix}",
                           ONLY_WORKFLOW="1")
                for script in ("checks/site.mjs", "checks/browser.mjs"):
                    subprocess.run(["node", script], env=env, cwd=root, check=True)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
