"""Check the reader path against a clean copy of the packaged labs, on CPU only.

The synthetic pass record is deleted with the temporary directory. Nothing in
labs/unit, the reader's workspace or the browser's storage is changed.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main():
    archive = Path("dist/pytorch-labs.zip")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    for name in ("PYTHONPATH", "BOOK_SOLUTIONS"):
        env.pop(name, None)
    with tempfile.TemporaryDirectory(prefix="handbook-fixture-") as temp:
        root = Path(temp).resolve()
        with zipfile.ZipFile(archive) as source:
            for entry in source.namelist():
                if not (entry.startswith("labs/") and entry.endswith(".py")):
                    continue
                target = (root / entry).resolve()
                assert root in target.parents
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(source.read(entry))

        record = root / "sample.json"

        def run(*args, success=True):
            result = subprocess.run([sys.executable, "-B", "-m", "labs.check", *args],
                                    cwd=root, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace", timeout=100)
            assert (result.returncode == 0) == success, result.stdout[-2000:]
            return result.stdout

        out = run("attention", "--record", record.name, success=False)
        assert "NotImplementedError" in out and not record.exists()
        unit_keys = set()
        for directory, count in (("unit", 48), ("mini_projects", 5)):
            stubs = sorted((root / "labs" / directory).glob("[!_]*.py"))
            assert len(stubs) == count
            for stub in stubs:
                body = (root / "labs/solutions" / stub.name).read_text(encoding="utf-8")
                if directory == "mini_projects":
                    body = body.replace("from .", "from labs.unit.")
                else:
                    unit_keys.add(stub.stem)
                stub.write_text(body, encoding="utf-8")
        # The student command must not read the solutions directory.
        (root / "labs/solutions").rename(root / "unused")
        for key in ("lora", "attention", "attention"):
            run(key, "--record", record.name)
        assert json.loads(record.read_text())["passed"] == ["attention", "lora"]
        report = run("all", "--record", record.name)
        assert "Ran 56 tests" in report
        assert json.loads(record.read_text()) == {"format": "handbook-lab-v1",
                                                  "passed": sorted(unit_keys)}
        print("Verified packaged stubs, blank failure, 56 student-path checks, "
              "merged 48-topic report. No student progress retained.")


if __name__ == "__main__":
    main()
