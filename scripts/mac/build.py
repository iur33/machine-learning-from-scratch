"""Package the trusted single-file reader with a local, opt-in Python bridge."""
import argparse
import json
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

here = Path(__file__).resolve().parent
root = here.parents[1]
dist = root / 'dist'
parser = argparse.ArgumentParser()
parser.add_argument('--check', action='store_true', help='Run a hidden WKWebView smoke test on the bundled examples')
parser.add_argument('--output-dir', type=Path, default=Path.home()/'Applications', help='Local application folder')
args = parser.parse_args()
if sys.platform != 'darwin':
    raise SystemExit('This optional app requires macOS. The HTML and notebooks work independently.')
if not (dist / '从零学机器学习.html').is_file():
    raise SystemExit('Build the book with pnpm run build first.')
# Preserve the virtual environment's launcher path, even when it is a symlink.
python = str(Path(sys.executable).absolute())
version = subprocess.check_output(
    [python, '-I', '-B', '-c', 'import torch;print(torch.__version__)'], text=True).strip()
name = '从零学机器学习 · PyTorch'
target = args.output_dir.expanduser().absolute() / (name + '.app')
target.parent.mkdir(parents=True, exist_ok=True)
bundle_id = 'io.github.iur33.mlbook.torch'
with TemporaryDirectory(dir=target.parent) as tmp:
    app = Path(tmp) / target.name
    resources = app / 'Contents' / 'Resources'
    binary = app / 'Contents' / 'MacOS' / 'Handbook'
    resources.mkdir(parents=True)
    binary.parent.mkdir(parents=True)
    shutil.copyfile(dist / '从零学机器学习.html', resources / 'handbook.html')
    # Use only named, packaged lab sources, never the user's working files.
    with ZipFile(dist / 'pytorch-labs.zip') as z:
        for filename in json.loads((root/'scripts/bundle.json').read_text()):
            if filename.startswith('labs/') and filename.endswith('.py') and '..' not in Path(filename).parts:
                dest = resources / filename
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(z.read(filename))
    info = dict(CFBundleName=name, CFBundleDisplayName=name, CFBundleIdentifier=bundle_id,
                CFBundleExecutable=binary.name, CFBundlePackageType='APPL', CFBundleVersion='1',
                LSMinimumSystemVersion='13.0', NSHighResolutionCapable=True, NSPrincipalClass='NSApplication',
                BookPython=python, BookTorchVersion=version)
    flags = ['-swift-version','5','-target',platform.machine()+'-apple-macosx13.0']
    if args.check:
        flags.extend(['-D','CHECK_BOOK'])
        info.update(LSUIElement=True, CFBundleIdentifier=bundle_id+'.check')
        shutil.copyfile(here / 'check.js', resources / 'check.js')
    (app / 'Contents' / 'Info.plist').write_bytes(plistlib.dumps(info))
    subprocess.run(['xcrun','swiftc',*flags,str(here / 'main.swift'),str(here / 'TorchRunner.swift'),
                    '-o',str(binary)],check=True)
    subprocess.run(['codesign','--sign','-',str(app)],check=True)
    subprocess.run(['codesign','--verify','--strict',str(app)],check=True)
    if args.check:
        subprocess.run([str(binary)],check=True,timeout=110)
    else:
        if target.is_symlink():
            raise SystemExit('Refusing to replace a symlink')
        if target.exists():
            old = target / 'Contents' / 'Info.plist'
            if not old.is_file() or plistlib.loads(old.read_bytes()).get('CFBundleIdentifier') != bundle_id:
                raise SystemExit('Unexpected application at output path')
            target.rename(Path(tmp) / 'old.app')
        app.rename(target)
        print('Built', target.name, 'with PyTorch', version)
