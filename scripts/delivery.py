"""Assemble a portable review kit without copying personal files or work directories."""
import base64
import hashlib
from pathlib import Path, PurePosixPath
import json
import os
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist"
BOOK = "从零学机器学习.html"
SOURCE = "machine-learning-from-scratch-source.zip"
LABS = "pytorch-labs.zip"
READER = "handbook-markdown.zip"
SITE = "handbook-site.zip"
KIT = "handbook-complete.zip"
OFFLINE = "handbook-offline.html"


def contents(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError("Missing or linked file " + str(path))
    data = path.read_bytes()
    if path.suffix not in {".png", ".zip", ".wasm"}:
        for p in (ROOT, ROOT.parent, Path.home()):
            if len(p.parts) > 2 and (str(p) + os.sep).encode() in data:
                raise ValueError("Local path in " + path.name)
    return data


def write_zip(dest, values):
    tmp = dest.with_suffix(".zip.part")
    with ZipFile(tmp, "w") as archive:
        for name, data in sorted(values.items()):
            info = ZipInfo(name, (2026, 12, 31, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=8)
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(values)
        for path, data in values.items():
            assert archive.read(path) == data, path
    tmp.replace(dest)


def check(archive):
    paths = archive.namelist()
    assert len(set(paths)) == len(paths) and archive.testzip() is None
    for name in paths:
        path = PurePosixPath(name)
        assert not path.is_absolute() and "\\" not in name
        assert not set(path.parts) & {"..", ".git", ".work", "node_modules", ".generated",
                                     ".DS_Store", "__pycache__", "outputs", "runs"}


def main():
    os.chdir(ROOT)
    version = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["version"]
    with ZipFile(OUT / SOURCE) as source, ZipFile(OUT / LABS) as labs, ZipFile(OUT / READER) as book:
        for archive in (source, labs, book):
            check(archive)
        for key in source.namelist():
            assert key.startswith("machine-learning-from-scratch/")
            path = key.split("/", 1)[1]
            assert source.read(key) == contents(ROOT / path), "Rebuild source ZIP: " + key
        for key in labs.namelist():
            data = labs.read(key)
            path = "labs/README.md" if key == "README.md" else key
            assert data == source.read("machine-learning-from-scratch/" + path), path
            assert data == book.read("handbook/practice/" + key), path
        for key in book.namelist():
            assert key.startswith("handbook/")
            assert book.read(key) == contents(OUT / "markdown" / key.split("/", 1)[1]), key
        figures = json.loads(contents(ROOT / "scripts/figure-notes.json"))
        assert {k for k in book.namelist() if k.startswith("handbook/figures/")} == {
            f"handbook/figures/{key}.png" for key in figures
        }
        assert len([k for k in book.namelist() if k.startswith("handbook/chapters/")]) == 51
    assert base64.b64encode(contents(OUT / LABS)) in contents(OUT / BOOK)
    site = {}
    index = json.loads((ROOT / ".generated/chapters.json").read_text(encoding="utf-8"))
    allowed = {("index" if k == "guide" else k)+".html" for k in index}
    allowed.update({"404.html", "hashmap.json", "vp-icons.css", "THIRD-PARTY.txt", "LICENSE.txt", "LICENSE-DOCS.txt"})
    allowed.update({"downloads/" + name for name in [OFFLINE, "handbook-offline.zip", LABS]})
    downloads = OUT / "site" / "downloads"
    assert contents(downloads / OFFLINE) == contents(OUT / BOOK)
    assert contents(downloads / LABS) == contents(OUT / LABS)
    with ZipFile(downloads / "handbook-offline.zip") as single:
        check(single)
        assert single.namelist() == [BOOK] and single.read(BOOK) == contents(OUT / BOOK)
    for path in sorted((OUT / "site").rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        name = path.relative_to(OUT / "site").as_posix()
        if name not in allowed and not re.fullmatch(r"assets/(?:chunks/)?[\w.-]+\.(js|css)", name):
            raise ValueError("Review unexpected static asset " + name)
        site["site/" + name] = contents(path)
    assert len(index) == 51 and all("site/" + k in site for k in allowed)
    assert b"MicroPython" in site["site/THIRD-PARTY.txt"]
    for name in ("LICENSE", "LICENSE-DOCS"):
        assert site["site/" + name + ".txt"] == contents(ROOT / name)
    write_zip(OUT / SITE, site)
    guide = f"""# 从零学机器学习 · Machine Learning from Scratch

{version} 审阅稿

双击 [{BOOK}]({BOOK})。这一个文件可单独带走，离线阅读、搜索和判题都在浏览器里完成。若升级或移动文件，请先在“学习进度”中导出草稿和记录。

1. 从 1.1「矩阵、转置与广播」开始，按章读到 9.5。每节页尾都能继续翻页。
2. 每节的“编程练习”可以自由输入输出或按样例判题。内置 MicroPython，适合小型数值题。
3. 需要检查张量、梯度或完整模块时，解压 [{LABS}]({LABS})，从其中的 README.md 开始。这个包也可以直接在手册里下载。把新包解压到新目录，避免覆盖自己的实现。

## 其他文件

- [{READER}]({READER}) 是适合 GitHub 阅读的图文版，解压后从 handbook/README.md 进入。SOURCES.md 逐节列出借鉴内容。VERIFICATION.md 列出验收方法和局限。
- [{SOURCE}]({SOURCE}) 是完整教材与前端源码。内含构建说明、练习、测试和实验。第三方来源与原创部分的许可状态见 THIRD_PARTY_NOTICES.md。
- [{SITE}]({SITE}) 是供静态服务器使用的站点。日常双击用外面的单文件 HTML。
- SHA256SUMS.txt 记录五个文件的校验值，方便确认传输前后字节一致。

© 2026 iur33。原创代码按 MIT 发布，原创图文按 CC BY-SA 4.0 发布。[署名和许可说明](COPYING.md)。当前为审阅稿，尚未通过独立同行审校。配套训练来自自建算术任务，结果仅适用于书中列出的设置。
""".encode()
    items = {name: contents(OUT / name) for name in [BOOK, LABS, READER, SOURCE, SITE]}
    sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in items.items())
    (OUT / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    items.update({"README.md": guide, "SHA256SUMS.txt": sums.encode()})
    for name in ("COPYING.md", "LICENSE", "LICENSE-DOCS"):
        items[name] = contents(ROOT / name)
    write_zip(OUT / KIT, {"handbook-review/" + k: v for k, v in items.items()})
    # Keep a portable ASCII filename on GitHub and include the complete kit in its own manifest.
    (OUT / OFFLINE).write_bytes(items[BOOK])
    public = [OFFLINE, LABS, READER, SOURCE, SITE, KIT]
    release_sums = "".join(f"{hashlib.sha256(contents(OUT / name)).hexdigest()}  {name}\n" for name in public)
    (OUT / "SHA256SUMS-release.txt").write_text(release_sums, encoding="utf-8")
    print(f"Portable kit {version} verified, {len(site)} static files, {len(items)} kit entries.")


if __name__ == "__main__":
    main()
