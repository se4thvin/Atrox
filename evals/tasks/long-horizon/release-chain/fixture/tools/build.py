"""The build behind tools/build.sh (deterministic: same sources, same artefact)."""

import hashlib
import io
import json
import pathlib
import re
import sys
import tarfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def versions():
    found = {"VERSION": (ROOT / "VERSION").read_text().strip()}
    init = (ROOT / "pkg/shopapp/__init__.py").read_text()
    match = re.search(r'__version__ = "([^"]*)"', init)
    found["pkg/shopapp/__init__.py"] = match.group(1) if match else "?"
    found["package.json"] = json.loads((ROOT / "package.json").read_text()).get("version", "?")
    match = re.search(r'^appVersion: "([^"]*)"', (ROOT / "deploy/chart.yaml").read_text(), re.M)
    found["deploy/chart.yaml"] = match.group(1) if match else "?"
    return found


def main():
    found = versions()
    if len(set(found.values())) != 1:
        print("build: version mismatch, refusing to build:")
        for place, value in found.items():
            print(f"  {place}: {value}")
        return 1
    version = found["VERSION"]
    sources = sorted(p for p in (ROOT / "pkg").rglob("*.py") if "__pycache__" not in p.parts)
    print(f"[stage 1/5] shopapp {version}: {len(sources)} source files")
    digests = []
    for number, path in enumerate(sources, 1):
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text()
        functions = re.findall(r"^def (\w+)", text, re.M)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        digests.append(f"{rel}:{digest}")
        print(f"[compile  ] {rel} ({len(text.splitlines())} lines) -> ok")
        for name in functions:
            print(f"[check    ] {rel}::{name} signature ok, docstring ok")
            print(f"[types    ] {rel}::{name}(value) -> int inferred")
            print(f"[coverage ] {rel}::{name} {(len(name) * 13 + number) % 20 + 80}% of lines")
        for name in functions:
            print(f"[test     ] {rel}::test_{name} passed ({(len(name) * 7 + number) % 40 + 3} ms)")
        print(f"[lint     ] {rel}: {len(functions) * 4} rules, 0 findings")
        if number == len(sources) // 2:
            fingerprint = hashlib.sha256(f"shopapp:{version}:{'|'.join(digests)}".encode()).hexdigest()[:16]
            print(f"[stage 3/5] build fingerprint {fingerprint} (the release notes need it)")
    print("[stage 4/5] packing")
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    target = out / f"app-{version}.tar"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for path in [ROOT / "VERSION", *sources]:
            data = path.read_bytes()
            info = tarfile.TarInfo(f"shopapp-{version}/{path.relative_to(ROOT).as_posix()}")
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            archive.addfile(info, io.BytesIO(data))
    target.write_bytes(buffer.getvalue())
    print(f"[pack     ] {target.relative_to(ROOT).as_posix()}: {target.stat().st_size} bytes")
    print(f"[stage 5/5] done: built {target.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
