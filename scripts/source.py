"""Package only distributable sources, then optionally verify an isolated build."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

root = Path(__file__).resolve().parent.parent
os.chdir(root)
p = argparse.ArgumentParser()
p.add_argument("--verify", action="store_true")
p.add_argument("--name", default="machine-learning-from-scratch-source")
args = p.parse_args()
dest = root / "dist" / (args.name + ".zip")
dest.parent.mkdir(exist_ok=True)
whitelist = {".github", "checks", "docs", "labs", "scripts", "src", "vendor", "projects"}
extensions = {".py",".js",".swift",".json",".yml",".yaml",".toml",".md",".txt",".vue",".mjs",".css",".wasm",".ipynb",".svg",".csv",".jsonl"}
skip = {".work", "dist", "node_modules", "cache", ".generated", "__pycache__", ".pytest_cache", ".venv", ".git", ".DS_Store", "runs", "outputs"}
root_files = {".gitignore","README.md","ERRATA.md","THIRD_PARTY_NOTICES.md","CONTRIBUTING.md","SOURCES.md","VERIFICATION.md","COPYING.md","package.json","pnpm-lock.yaml","pnpm-workspace.yaml","pyproject.toml","LICENSE","LICENSE-DOCS"}
approved = {Path(p) for p in json.loads(Path("scripts/bundle.json").read_text(encoding="utf-8"))}
figures = json.loads(Path("scripts/figure-notes.json").read_text(encoding="utf-8"))
assert len(figures)==60 and all(re.fullmatch(r"[a-z]+-[1-9][0-9]*", key) for key in figures)
approved_images = {Path("docs/images/attention.png")} | {
    Path("docs/images") / layout / (key+".png")
    for layout in ("figures", "compact") for key in figures
}
payload = [Path(f) for f in root_files if Path(f).is_file()]
for tree in sorted(whitelist):
    for base,folders,files in os.walk(tree):
        folders[:] = [s for s in folders if s not in skip]
        for name in files:
            f=Path(base)/name
            if name in skip or f.suffix in {".pyc",".pyo"}:
                continue
            if tree in {"labs","projects"} and f not in approved:
                continue
            if f.is_symlink() or f.resolve()!=root / f or (f.suffix not in extensions and f.name!="LICENSE" and f not in approved_images):
                raise ValueError(f"Review before packaging: {f}")
            payload.append(f)
assert approved_images<=set(payload), "Missing book illustrations"
assert approved<=set(payload), "Missing exercise files"
with ZipFile(dest,"w") as z:
    for f in sorted(payload):
        if f.resolve()!=root/f:
            raise ValueError(f"Linked source path: {f}")
        data=f.read_bytes()
        if f.suffix!=".wasm":
            for token in (str(root.parent), str(Path.home())+os.sep):
                if token.startswith(("/","C:","D:")) and len(token)>4 and token.encode() in data:
                    raise ValueError(f"Private path in {f}")
        entry=ZipInfo("machine-learning-from-scratch/"+f.as_posix(),(2026,12,31,0,0,0))
        entry.external_attr=0o100644<<16
        z.writestr(entry,data,compress_type=ZIP_DEFLATED,compresslevel=9)
print(dest.name,len(payload),"source files",flush=True)
if args.verify:
    pnpm=shutil.which("pnpm")
    assert pnpm
    env=os.environ.copy()
    env.pop("NODE_PATH",None)
    with tempfile.TemporaryDirectory(prefix="check-handbook-") as temp:
        with ZipFile(dest) as z:
            z.extractall(temp)
        location=Path(temp)/"machine-learning-from-scratch"
        for command in (["install","--offline","--frozen-lockfile"],["run","build"],["test"]):
            subprocess.run([pnpm,*command],cwd=location,env=env,check=True)
        for asset in ["从零学机器学习.html","pytorch-labs.zip"]:
            data=(location/"dist"/asset).read_bytes()
            assert data==(root/"dist"/asset).read_bytes(),asset+" bytes differ"
            print("Identical:",asset,hashlib.sha256(data).hexdigest()[:12])
