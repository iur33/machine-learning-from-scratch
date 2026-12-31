"""检查随书 Notebook。只执行默认的离线复核路径，禁止进入训练分支或访问云端。"""
import contextlib
import os
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
from unittest.mock import patch
from zipfile import ZipFile


@contextlib.contextmanager
def in_folder(temp):
    base=Path.cwd()
    try:
        os.chdir(temp)
        yield
    finally:
        os.chdir(base)


def main():
    archive = Path("dist/pytorch-labs.zip").resolve()
    with ZipFile(archive) as z:
        nb = json.loads(z.read("projects/tiny-reasoner/handbook.ipynb"))
    cells = nb["cells"]
    assert nb["nbformat"]==4 and len({c["id"] for c in cells})==len(cells)
    calls = []
    run = subprocess.run

    def check_cmd(cmd, **kwargs):
        filename = Path(cmd[-1]).name
        assert filename in ("arithmetic.py", "audit.py") and len(cmd)==3
        calls.append(filename)
        return run(cmd, **kwargs)

    with tempfile.TemporaryDirectory(prefix="verify-notebook-") as td:
        temp = Path(td)
        shutil.copyfile(archive, temp/"pytorch-labs.zip")
        make_dir = tempfile.mkdtemp
        ns = {}
        with in_folder(temp), patch.object(tempfile, "mkdtemp",
                lambda prefix: make_dir(prefix=prefix, dir=td)), patch.object(subprocess,"run",check_cmd):
            for c in cells:
                if c["cell_type"]=="code":
                    assert not c["outputs"] and c["execution_count"] is None
                    exec(compile("".join(c["source"]),c["id"],"exec"),ns)
            assert calls==["arithmetic.py","audit.py"]
            assert (len(ns["gain"]),len(ns["loss"]))==(59,13)
            assert not ns["check_torch"] and not ns["run_smoke"] and not ns["run_full"]
    print("Notebook OK: trusted packaged ZIP, default offline cells, all training switched off.")


if __name__=="__main__":
    main()
