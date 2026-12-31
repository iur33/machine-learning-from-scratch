"""Check what a reader receives without installing torch or running a model."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import zipfile
import venv
from email.parser import BytesParser


def main():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INDEX="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(prefix="handbook-wheel-") as tmp:
        tmp = Path(tmp).resolve()
        book = tmp / "book"
        with zipfile.ZipFile(root / "dist/pytorch-labs.zip") as bundle:
            for key in bundle.namelist():
                assert book in (book / key).resolve().parents, key
            bundle.extractall(book)
        for key in ("LICENSE", "LICENSE-DOCS", "COPYING.md", "pyproject.toml"):
            assert (book / key).read_bytes() == (root / key).read_bytes(), key
        # System packages supply pip, wheel and setuptools. Keep all writes in the temporary environment.
        where = tmp / "test"
        venv.EnvBuilder(system_site_packages=True, with_pip=False).create(where)
        python = where / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        pip = [str(python), "-B", "-m", "pip"]
        local = ["--no-cache-dir", "--no-deps", "--no-build-isolation", "--no-index"]
        for args in (["wheel", *local, "--wheel-dir", str(tmp), "."], ["install", *local, "-e", "."]):
            subprocess.run(pip + args, cwd=book, check=True, env=env, stdout=subprocess.DEVNULL)
        with zipfile.ZipFile(next(tmp.glob("*.whl"))) as z:
            members = z.namelist()
            assert all(n.startswith("labs/") or ".dist-info/" in n for n in members)
            expected = {k.relative_to(book).as_posix() for k in (book / "labs").rglob("*.py")}
            assert {n for n in members if n.startswith("labs/")} == expected
            meta = BytesParser().parsebytes(z.read(next(n for n in members if n.endswith("/METADATA"))))
            assert meta["License-Expression"] == "MIT"
            assert meta["Requires-Python"] == ">=3.10"
            assert any(k.endswith("/licenses/LICENSE") for k in members)
            req = meta.get_all("Requires-Dist")
            assert len(req) == 3 and sum("extra" in v for v in req) == 2
        code = "import labs,sys,pathlib; assert pathlib.Path(labs.__file__).resolve().parent==pathlib.Path(sys.argv[1])"
        subprocess.run([str(python), "-B", "-c", code, str((book / "labs").resolve())],
                       cwd=tmp, check=True, env=env)
        print(f"Verified wheel and editable install of {len(expected)} Python modules. No dependencies fetched.")


if __name__ == "__main__":
    main()
