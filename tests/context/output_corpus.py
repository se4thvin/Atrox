"""A corpus of tool outputs for the output pipeline tests.

``pip_install_real`` and ``pip_missing_real`` are real captures: ``pip install``
run in a throwaway virtual environment on Windows with ``FORCE_COLOR=1`` so that
pip draws its progress bar (carriage-return redraws, CRLF line ends). They are
stored byte for byte in ``captures/``. The other entries are generated here,
modelled on the real formats of the tools; they are deterministic (no clock, no
``random``), so their processed form can be pinned in the tests.
"""

# ruff: noqa: E501 - a log line template reads best on one line

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

CAPTURES: Final[Path] = Path(__file__).parent / "captures"

ESC: Final[str] = "\x1b"
PACKAGES: Final[tuple[str, ...]] = (
    "numpy", "pandas", "scipy", "torch", "requests", "urllib3", "certifi", "idna", "pyyaml",
    "jinja2", "markupsafe", "click", "rich", "pygments", "attrs", "pydantic", "httpx", "anyio",
    "sniffio", "h11", "packaging", "tomli", "filelock", "fsspec", "sympy", "networkx", "pillow",
    "matplotlib", "kiwisolver", "cycler", "fonttools", "pyparsing", "six", "tqdm", "regex",
    "tokenizers", "safetensors", "transformers", "accelerate", "psutil",
)  # fmt: skip


@dataclass(frozen=True)
class Sample:
    """One tool output: what the tool wrote and how it exited."""

    name: str
    build: Callable[[], bytes]
    exit_code: int = 0
    binary: bool = False

    def data(self) -> bytes:
        return self.build()


class Lcg:
    """A tiny deterministic pseudo-random generator (same numbers on every platform)."""

    def __init__(self, seed: int) -> None:
        self._state = seed

    def below(self, bound: int) -> int:
        self._state = (self._state * 6364136223846793005 + 1442695040888963407) % 2**64
        return (self._state >> 33) % bound

    def hex(self, length: int) -> str:
        return "".join("0123456789abcdef"[self.below(16)] for _ in range(length))


def _join(lines: Iterator[str] | list[str], newline: str = "\n") -> bytes:
    return "".join(line + newline for line in lines).encode()


def _capture(name: str) -> Callable[[], bytes]:
    def read() -> bytes:
        return (CAPTURES / name).read_bytes()

    return read


def pip_progress() -> bytes:
    """``pip install`` of 40 packages on a terminal: coloured bars redrawn with CR."""
    rng = Lcg(1)
    out: list[str] = []
    for package in PACKAGES:
        version = f"{1 + rng.below(4)}.{rng.below(20)}.{rng.below(10)}"
        wheel = f"{package}-{version}-cp312-cp312-manylinux_2_28_x86_64.whl"
        size = 2 + rng.below(700)
        out.append(f"Collecting {package}\n  Downloading {wheel} ({size / 10:.1f} MB)\n")
        for step in range(51):
            done = size * step // 50
            filled = 40 * step // 50
            out.append(
                f"\r{ESC}[2K   {ESC}[38;5;197m{'━' * filled}{ESC}[0m{ESC}[38;5;237m"
                f"{'━' * (40 - filled)}{ESC}[0m {ESC}[32m{done / 10:.1f}/{size / 10:.1f} MB{ESC}[0m "
                f"{ESC}[31m{20 + rng.below(80)}.{rng.below(10)} MB/s{ESC}[0m eta "
                f"{ESC}[36m0:00:{(50 - step) // 5:02d}{ESC}[0m"
            )
        out.append("\n")
    out.append(f"Installing collected packages: {', '.join(PACKAGES)}\n")
    out.append(f"Successfully installed {' '.join(p + '-1.0.0' for p in PACKAGES)}\n")
    return "".join(out).encode()


def pip_no_tty() -> bytes:
    """``pip install -r requirements.txt`` in a pipe: one progress line per chunk."""
    rng = Lcg(2)
    out: list[str] = []
    for package in PACKAGES:
        total = 200_000 + rng.below(40_000_000)
        out.append(f"Collecting {package}>=1.0 (from -r requirements.txt (line {rng.below(60)}))")
        out.append(f"  Downloading {package}-1.{rng.below(30)}.0-py3-none-any.whl ({total} bytes)")
        out.extend(f"Progress {total * step // 24} of {total}" for step in range(25))
    out.extend(
        f"Requirement already satisfied: {package} in /usr/lib/python3/dist-packages (1.{i})"
        for i, package in enumerate(PACKAGES)
    )
    out.append("Successfully installed " + " ".join(f"{p}-1.0.0" for p in PACKAGES))
    return _join(out)


def apt_install() -> bytes:
    """``apt-get install -y build-essential``: fetch, database progress, unpack, set up."""
    rng = Lcg(3)
    names = [f"lib{package}{rng.below(9)}-dev" for package in PACKAGES for _ in range(4)]
    out = [
        "Reading package lists...",
        "Building dependency tree...",
        "Reading state information...",
    ]
    out.append("The following NEW packages will be installed:")
    out.extend("  " + " ".join(names[i : i + 6]) for i in range(0, len(names), 6))
    out.append(f"0 upgraded, {len(names)} newly installed, 0 to remove and 12 not upgraded.")
    out.extend(
        f"Get:{i} http://archive.ubuntu.com/ubuntu jammy-updates/main amd64 {name} amd64 "
        f"{rng.below(9)}.{rng.below(40)}-{rng.below(9)}ubuntu{rng.below(5)} [{rng.below(900) + 9} kB]"
        for i, name in enumerate(names, 1)
    )
    out.append("Fetched 184 MB in 12s (15.2 MB/s)")
    database = "\r".join(f"(Reading database ... {p}%" for p in range(0, 101, 5))
    out.append(
        database + "\r(Reading database ... 48213 files and directories currently installed.)"
    )
    for i, name in enumerate(names):
        out.append(f"Selecting previously unselected package {name}:amd64.")
        out.append(f"Preparing to unpack .../{i:03d}-{name}_1.{i}_amd64.deb ...")
        out.append(f"Unpacking {name}:amd64 (1.{i}) ...")
    out.extend(f"Setting up {name}:amd64 (1.{i}) ..." for i, name in enumerate(names))
    out.append("Processing triggers for libc-bin (2.35-0ubuntu3.8) ...")
    return _join(out, "\r\n")


def npm_install_error() -> bytes:
    """``npm install --loglevel http`` that fails on a peer dependency conflict."""
    rng = Lcg(4)
    out: list[str] = []
    for i in range(700):
        if i == 380:
            out.extend(
                [
                    "npm ERR! code ERESOLVE",
                    "npm ERR! ERESOLVE unable to resolve dependency tree",
                    "npm ERR! ",
                    "npm ERR! While resolving: webapp@0.4.2",
                    "npm ERR! Found: react@18.3.1",
                    "npm ERR! node_modules/react",
                    'npm ERR!   react@"^18.3.1" from the root project',
                    "npm ERR! ",
                    "npm ERR! Could not resolve dependency:",
                    'npm ERR! peer react@"^16.8.0 || ^17.0.0" from react-table@7.8.0',
                    "npm ERR! node_modules/react-table",
                    "npm ERR! Fix the upstream dependency conflict, or retry",
                    "npm ERR! this command with --force or --legacy-peer-deps",
                ]
            )
        package = f"@scope{rng.below(40)}/{PACKAGES[rng.below(len(PACKAGES))]}-{rng.hex(4)}"
        cache = "cache miss" if rng.below(3) else "cache hit"
        out.append(
            f"npm http fetch GET 200 https://registry.npmjs.org/{package} {rng.below(900)}ms ({cache})"
        )
        if i % 45 == 0:
            out.append(
                f"npm WARN deprecated {package}@{rng.below(9)}.0.{rng.below(9)}: "
                "this package is no longer supported, please upgrade"
            )
    out.extend(f"npm timing idealTree:#root Completed in {rng.below(9000)}ms" for _ in range(3))
    out.extend(f"npm timing command:install Completed in {rng.below(90000)}ms" for _ in range(2))
    out.append("npm ERR! A complete log of this run can be found in: /root/.npm/_logs/debug-0.log")
    return _join(out)


def pytest_failure() -> bytes:
    """``pytest -v``: 900 tests, one failure whose traceback is in the middle."""
    out = [
        "============================= test session starts ==============================",
        "platform linux -- Python 3.12.4, pytest-8.3.2, pluggy-1.5.0 -- /app/.venv/bin/python",
        "rootdir: /app",
        "collected 900 items",
        "",
    ]
    for i in range(900):
        module = f"tests/{PACKAGES[i // 30]}/test_{PACKAGES[(i * 7) % 40]}.py"
        status = f"{ESC}[31mFAILED{ESC}[0m" if i == 417 else f"{ESC}[32mPASSED{ESC}[0m"
        out.append(
            f"{module}::test_case_{i % 30}[param-{i % 7}] {status} [{(i + 1) * 100 // 900:3d}%]"
        )
    out.extend(
        [
            "",
            "=================================== FAILURES ===================================",
            "_________________________ test_case_27[param-4] _________________________",
            "",
            "client = <FlaskClient <Flask 'app'>>, param = 4",
            "",
            "    def test_case_27(client, param):",
            "        response = client.post('/api/orders', json={'quantity': param})",
            ">       assert response.status_code == 201",
            "E       assert 500 == 201",
            "E        +  where 500 = <WrapperTestResponse streamed [500 INTERNAL SERVER ERROR]>.status_code",
            "",
            "tests/urllib3/test_tqdm.py:88: AssertionError",
            "----------------------------- Captured log call -----------------------------",
            "ERROR    app:app.py:1414 Exception on /api/orders [POST]",
            "Traceback (most recent call last):",
            '  File "/app/.venv/lib/python3.12/site-packages/flask/app.py", line 1473, in wsgi_app',
            "    response = self.full_dispatch_request()",
            '  File "/app/orders/views.py", line 52, in create_order',
            "    total = price * order.quantity / order.discount",
            "ZeroDivisionError: division by zero",
            "----------------------------- Captured stdout call -----------------------------",
        ]
    )
    out.extend(
        f"DEBUG sql: SELECT * FROM items WHERE id = {i} -- {i % 13} rows" for i in range(600)
    )
    out.append("=============================== warnings summary ===============================")
    for i in range(120):
        out.append(f"tests/{PACKAGES[i % 40]}/test_{PACKAGES[(i * 3) % 40]}.py::test_case_{i % 30}")
        out.append(
            f"  /app/.venv/lib/python3.12/site-packages/{PACKAGES[i % 40]}/compat.py:{10 + i}: "
            "DeprecationWarning: datetime.utcnow() is deprecated"
        )
    out.extend(
        [
            "",
            "=========================== short test summary info ============================",
            "FAILED tests/idna/test_tqdm.py::test_case_27[param-4] - assert 500 == 201",
            "================= 1 failed, 899 passed, 120 warnings in 48.12s =================",
        ]
    )
    return _join(out)


def docker_build() -> bytes:
    """``docker build --progress=plain``: layer downloads and a long ``RUN`` step."""
    rng = Lcg(5)
    out = [
        '#0 building with "default" instance using docker driver',
        "#1 [internal] load build definition from Dockerfile",
        "#1 transferring dockerfile: 1.21kB done",
        "#1 DONE 0.0s",
        "#4 [1/9] FROM docker.io/library/python:3.12-slim@sha256:" + rng.hex(64),
    ]
    for _layer in range(12):
        digest = rng.hex(64)
        size = 5 + rng.below(90)
        out.extend(
            f"#4 sha256:{digest} {size * step / 20:.2f}MB / {size:.2f}MB {step * 0.1:.1f}s"
            for step in range(21)
        )
        out.append(f"#4 extracting sha256:{digest} done")
    out.extend(["#4 DONE 31.4s", "", "#7 [4/9] RUN pip install --no-cache-dir -r requirements.txt"])
    clock = 0
    for package in PACKAGES:
        clock += 3 + rng.below(40)
        stamp = f"#7 {clock / 10:.3f}"
        out.append(f"{stamp} Collecting {package}")
        out.append(
            f"{stamp} Downloading {package}-2.{rng.below(9)}-py3-none-any.whl ({rng.below(900)} kB)"
        )
        out.extend(
            f"{stamp}      {'━' * 40} {rng.below(900)}.{rng.below(10)}/912.4 kB {rng.below(90)}.1 MB/s eta 0:00:0{k}"
            for k in range(6, 0, -1)
        )
    out.extend(
        [
            f"#7 {clock / 10 + 4:.3f} Successfully installed " + " ".join(PACKAGES),
            "#7 DONE 142.9s",
            "#9 exporting to image",
            "#9 exporting layers 4.2s done",
            "#9 writing image sha256:" + rng.hex(64) + " done",
            "#9 naming to docker.io/library/app:latest done",
            "#9 DONE 4.3s",
        ]
    )
    return _join(out)


def cargo_build_errors() -> bytes:
    """``cargo build`` with colour: a long compile list, then errors and warnings."""
    rng = Lcg(6)
    green, red, yellow, bold, reset = (f"{ESC}[{c}m" for c in ("1;32", "1;31", "1;33", "1", "0"))
    out = [
        f"{green}   Compiling{reset} {PACKAGES[i % 40]}-{rng.hex(3)} v{rng.below(3)}.{rng.below(99)}.{rng.below(20)}"
        for i in range(260)
    ]
    out.append(f"{green}   Compiling{reset} app v0.1.0 (/work/app)")
    for i in range(6):
        line = 20 + i * 37
        out.extend(
            [
                f"{red}error[E0308]{reset}{bold}: mismatched types{reset}",
                f"  --> src/handlers/order_{i}.rs:{line}:24",
                "   |",
                f"{line} |     let total: u32 = compute_total(&order);",
                "   |                ---   ^^^^^^^^^^^^^^^^^^^^^ expected `u32`, found `Result<u32, Error>`",
                "   |                |",
                "   |                expected due to this",
                "",
            ]
        )
    for i in range(140):
        out.extend(
            [
                f"{yellow}warning{reset}{bold}: unused variable: `ctx_{i}`{reset}",
                f"  --> src/services/service_{i % 20}.rs:{10 + i}:9",
                "   |",
                f"{10 + i} |     let ctx_{i} = Context::current();",
                f"   |         ^^^^^ help: if this is intentional, prefix it with an underscore: `_ctx_{i}`",
                "",
            ]
        )
    out.append(f'{yellow}warning{reset}: `app` (bin "app") generated 140 warnings')
    out.append(
        f'{red}error{reset}: could not compile `app` (bin "app") due to 6 previous errors; 140 warnings emitted'
    )
    return _join(out)


def gcc_make_errors() -> bytes:
    """``make -k`` of a C project: compile commands, warnings, two errors mid-way."""
    out: list[str] = []
    flags = '-O2 -g -Wall -Wextra -Iinclude -Ithird_party/zlib -DNDEBUG -DVERSION=\\"2.4.1\\"'
    for i in range(420):
        name = f"{PACKAGES[i % 40]}_{i // 40}"
        out.append(f"gcc {flags} -c src/{name}.c -o build/{name}.o")
        if i % 9 == 0:
            out.extend(
                [
                    f"src/{name}.c: In function 'init_{name}':",
                    f"src/{name}.c:{30 + i}:12: warning: unused variable 'rc' [-Wunused-variable]",
                    f"  {30 + i} |     int rc = 0;",
                    "     |         ^~",
                ]
            )
        if i in {203, 204}:
            out.extend(
                [
                    f"src/{name}.c: In function 'parse_{name}':",
                    f"src/{name}.c:412:17: error: 'tok' undeclared (first use in this function)",
                    "  412 |         advance(tok);",
                    "      |                 ^~~",
                    f"make: *** [Makefile:42: build/{name}.o] Error 1",
                ]
            )
    out.append("make: Target 'all' not remade because of errors.")
    return _join(out)


def ls_recursive() -> bytes:
    """``ls -R`` of a tree with ``node_modules`` in it: 9000 lines."""
    rng = Lcg(7)
    out: list[str] = []
    for directory in range(450):
        out.append(f"./node_modules/{PACKAGES[directory % 40]}-{rng.hex(5)}/lib/{rng.hex(3)}:")
        out.extend(
            f"{PACKAGES[rng.below(40)]}_{rng.hex(6)}.{'js' if k % 3 else 'd.ts'}" for k in range(18)
        )
        out.append("")
    return _join(out)


def git_clone_progress() -> bytes:
    """``git clone --progress`` captured from stderr: CR-redrawn counters."""
    out = ["Cloning into 'linux'...\n", "remote: Enumerating objects: 10482113, done.\n"]
    for label, total in (("remote: Counting objects", 4096), ("remote: Compressing objects", 3811)):
        out.extend(f"{label}: {p:3d}% ({total * p // 100}/{total})\r" for p in range(101))
        out.append(f"{label}: 100% ({total}/{total}), done.\n")
    out.extend(
        f"Receiving objects: {p:3d}% ({10482113 * p // 100}/10482113), {p * 31.5:.2f} MiB | 24.10 MiB/s\r"
        for p in range(101)
    )
    out.append("Receiving objects: 100% (10482113/10482113), 3.15 GiB | 24.31 MiB/s, done.\n")
    out.extend(f"Resolving deltas: {p:3d}% ({8611200 * p // 100}/8611200)\r" for p in range(101))
    out.append("Resolving deltas: 100% (8611200/8611200), done.\n")
    out.extend(f"Updating files: {p:3d}% ({88412 * p // 100}/88412)\r" for p in range(101))
    out.append("Updating files: 100% (88412/88412), done.\n")
    return "".join(out).encode()


def minified_json() -> bytes:
    """``cat bundle.json``: one line of 300 KB."""
    rng = Lcg(8)
    items = ",".join(
        f'{{"id":{i},"sha":"{rng.hex(40)}","name":"{PACKAGES[i % 40]}","deps":[{rng.below(99)},{rng.below(99)}]}}'
        for i in range(3200)
    )
    return f'{{"lockfileVersion":3,"packages":[{items}]}}\n'.encode()


def yes_spam() -> bytes:
    """A retry loop that prints the same line 20 000 times, then gives up."""
    lines = ["Waiting for database at db:5432 ..."] * 20_000
    return _join([*lines, "Timed out waiting for database", "exit status 1"])


def mixed_encoding() -> bytes:
    """Text with CJK, emoji, Latin-1 bytes that are not UTF-8, and a stray NUL."""
    lines = [
        "résumé.txt: 你好世界 🚀 done ✅".encode(),
        "caf\xe9 au lait".encode("latin-1"),
        b"truncated sequence: \xe4\xbd",
        b"nul\x00byte and bell\x07 and form feed\x0c",
    ]
    return b"\n".join(lines * 40) + b"\n"


def binary_junk() -> bytes:
    """``cat`` of a compiled file: 48 KB of arbitrary bytes."""
    rng = Lcg(9)
    return b"\x7fELF\x02\x01\x01\x00" + bytes(rng.below(256) for _ in range(48_000))


SAMPLES: Final[tuple[Sample, ...]] = (
    Sample("pip_install_real", _capture("pip_install_tty.out")),
    Sample("pip_missing_real", _capture("pip_missing_package.out"), exit_code=1),
    Sample("pip_progress", pip_progress),
    Sample("pip_no_tty", pip_no_tty),
    Sample("apt_install", apt_install),
    Sample("npm_install_error", npm_install_error, exit_code=1),
    Sample("pytest_failure", pytest_failure, exit_code=1),
    Sample("docker_build", docker_build),
    Sample("cargo_build_errors", cargo_build_errors, exit_code=101),
    Sample("gcc_make_errors", gcc_make_errors, exit_code=2),
    Sample("ls_recursive", ls_recursive),
    Sample("git_clone_progress", git_clone_progress),
    Sample("minified_json", minified_json),
    Sample("yes_spam", yes_spam, exit_code=1),
    Sample("mixed_encoding", mixed_encoding),
    Sample("binary_junk", binary_junk, binary=True),
)


def sample(name: str) -> Sample:
    """Return the corpus entry called ``name``."""
    return next(entry for entry in SAMPLES if entry.name == name)
