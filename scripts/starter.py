"""Generate only missing starter modules. Never overwrite a learner's files."""
import ast
from pathlib import Path

root=Path(__file__).resolve().parents[1]/"labs"
skip={"__init__","connect","lora","attention"}
linked={"stream","tune","preference","rollout"}
for src in sorted((root/"solutions").glob("*.py")):
    if src.stem in skip:
        continue
    dest=root/("mini_projects" if src.stem in linked else "unit")/src.name
    if dest.exists():
        continue
    s=src.read_text(encoding="utf-8")
    lines=s.splitlines()
    blocks=ast.parse(s).body
    fs=[item for b in blocks for item in (b.body if isinstance(b,ast.ClassDef) else [b])
        if isinstance(item,ast.FunctionDef) and not item.name.startswith("_")]
    for f in reversed(fs):
        assert ast.get_docstring(f),f"{src.name}.{f.name}"
        first=f.body[1].lineno-1
        lines[first:f.end_lineno]=[" "*(f.col_offset+4)+'raise NotImplementedError("请补全 '+f.name+'")']
    body='\n'.join(lines)+'\n'
    if src.stem in linked:
        body=body.replace("from .","from labs.unit.")
    ast.parse(body)
    dest.write_text(body,encoding='utf-8')
    print("Created",dest.name)
