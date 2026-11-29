"""The output pipeline on a corpus of realistic tool outputs (see ``output_corpus.py``)."""

import hashlib
import os
import re
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
from output_corpus import SAMPLES, Sample, sample

from atrox.context import MemoryOutputSink, OutputPipeline, ProcessedOutput
from atrox.core import ContextConfig

CAP = 2000
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

# What the model sees for every sample, pinned: (estimated tokens of the raw
# output, estimated tokens kept, first 16 hex digits of the SHA-256 of the text).
# The pipeline must give the same bytes on every platform and Python version, or
# a replayed session no longer matches the prompt cache. After an intended change
# of the pipeline, print the new values with
# `pytest tests/context/test_corpus.py -k pinned -vv` and review the difference.
PINNED: Final[Mapping[str, tuple[int, int, str]]] = {
    "pip_install_real": (1268, 680, "449b82b2ad36053c"),
    "pip_missing_real": (67, 64, "d038d06ead684485"),
    "pip_progress": (262926, 1952, "5c7dac3c4bba5d09"),
    "pip_no_tty": (25090, 1989, "590dbed150dcde34"),
    "apt_install": (35281, 1982, "d616afe96e14ad6b"),
    "npm_install_error": (35393, 1961, "db7ef1183fac3752"),
    "pytest_failure": (66030, 1933, "183f8d9d91c099cb"),
    "docker_build": (46883, 1926, "eac26948bb85fb2f"),
    "cargo_build_errors": (24578, 1993, "5083d47f8ba1325b"),
    "gcc_make_errors": (29442, 1937, "b31cda2d11ec7cd7"),
    "ls_recursive": (116706, 1990, "d1ba2eec69f67633"),
    "git_clone_progress": (15061, 197, "db973b698a2085a4"),
    "minified_json": (252337, 270, "c765228a21f59233"),
    "yes_spam": (280015, 39, "45778e2e598b0bd4"),
    "mixed_encoding": (1640, 1519, "620b389feb8e3c07"),
    "binary_junk": (43478, 52, "009d6f7a69881e71"),
}


def run(entry: Sample, cap: int = CAP) -> ProcessedOutput:
    pipeline = OutputPipeline(ContextConfig(tool_output_cap_tokens=cap), MemoryOutputSink())
    return pipeline.process("01JDK2Z9QXTOOLCALL", entry.data(), exit_code=entry.exit_code)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@pytest.mark.parametrize("entry", SAMPLES, ids=lambda entry: entry.name)
def test_pinned_output(entry: Sample) -> None:
    result = run(entry)
    assert (result.original_tokens, result.kept_tokens, digest(result.text)) == PINNED[entry.name]


@pytest.mark.parametrize("entry", SAMPLES, ids=lambda entry: entry.name)
@pytest.mark.parametrize("cap", [400, CAP, 6000])
def test_every_sample_is_clean_and_within_the_cap(entry: Sample, cap: int) -> None:
    data = entry.data()
    result = run(entry, cap)
    assert result == run(entry, cap)
    assert result.kept_tokens <= cap
    assert result.kept_tokens <= result.original_tokens
    assert CONTROL.search(result.text) is None
    assert result.binary == entry.binary
    assert result.original_bytes == len(data)
    assert result.spill_path == ".agent/logs/out/01JDK2Z9QXTOOLCALL.log"
    if result.truncated:
        assert result.spill_path in result.text.split("\n")[-1]


def test_corpus_as_a_whole_shrinks_by_two_orders_of_magnitude() -> None:
    results = [run(entry) for entry in SAMPLES]
    before = sum(result.original_tokens for result in results)
    after = sum(result.kept_tokens for result in results)
    assert before > 1_000_000
    assert after < before // 50
    assert after <= CAP * len(SAMPLES)


def test_real_pip_install() -> None:
    result = run(sample("pip_install_real"))
    assert result.text.split("\n") == [
        "Collecting numpy",
        "  Downloading numpy-2.5.5-cp312-cp312-win_amd64.whl.metadata (6.6 kB)",
        "Collecting requests",
        "  Downloading requests-2.34.2-py3-none-any.whl.metadata (4.8 kB)",
        "Collecting charset_normalizer<4,>=2 (from requests)",
        "  Downloading charset_normalizer-3.5.3-cp312-cp312-win_amd64.whl.metadata (44 kB)",
        "Collecting idna<4,>=2.5 (from requests)",
        "  Downloading idna-3.20-py3-none-any.whl.metadata (7.2 kB)",
        "Collecting urllib3<3,>=1.26 (from requests)",
        "  Downloading urllib3-2.8.0-py3-none-any.whl.metadata (7.4 kB)",
        "Collecting certifi>=2023.5.7 (from requests)",
        "  Downloading certifi-2026.11.20-py3-none-any.whl.metadata (2.5 kB)",
        "Downloading numpy-2.5.5-cp312-cp312-win_amd64.whl (12.6 MB)",
        "   ---------------------------------------- 12.6/12.6 MB 98.5 MB/s  0:00:00",
        "Downloading requests-2.34.2-py3-none-any.whl (73 kB)",
        "Downloading charset_normalizer-3.5.3-cp312-cp312-win_amd64.whl (214 kB)",
        "Downloading idna-3.20-py3-none-any.whl (69 kB)",
        "Downloading urllib3-2.8.0-py3-none-any.whl (135 kB)",
        "Downloading certifi-2026.11.20-py3-none-any.whl (127 kB)",
        "Installing collected packages: urllib3, numpy, idna, charset_normalizer, certifi,"
        " requests",
        "   ---------------------------------------- 6/6 [requests]",
        "Successfully installed certifi-2026.11.20 charset_normalizer-3.5.3 idna-3.20 numpy-2.5.5"
        " requests-2.34.2 urllib3-2.8.0",
    ]
    assert not result.truncated
    assert result.original_lines == 22
    # The capture really contains what the cleaning is for.
    raw = sample("pip_install_real").data()
    assert raw.count(b"\r\n") == 22
    assert raw.count(b"\r") - raw.count(b"\r\n") > 30


def test_real_pip_failure_is_untouched() -> None:
    result = run(sample("pip_missing_real"))
    assert result.text == (
        "ERROR: Could not find a version that satisfies the requirement"
        " thispackagedoesnotexist-atrox==9.9 (from versions: none)\n"
        "ERROR: No matching distribution found for thispackagedoesnotexist-atrox==9.9"
    )
    assert result.error_lines == ()


def test_progress_bars_leave_their_final_state() -> None:
    result = run(sample("pip_progress"))
    bars = [line for line in result.text.split("\n") if "━" in line]
    assert bars
    assert all(
        re.fullmatch(r"   ━{40} (\d+\.\d)/\1 MB \d+\.\d MB/s eta 0:00:00", bar) for bar in bars
    )
    clone = run(sample("git_clone_progress"))
    assert clone.text.split("\n") == [
        "Cloning into 'linux'...",
        "remote: Enumerating objects: 10482113, done.",
        "remote: Counting objects: 100% (4096/4096), done.",
        "remote: Compressing objects: 100% (3811/3811), done.",
        "Receiving objects: 100% (10482113/10482113), 3.15 GiB | 24.31 MiB/s, done.",
        "Resolving deltas: 100% (8611200/8611200), done.",
        "Updating files: 100% (88412/88412), done.",
    ]
    assert not clone.truncated


def test_progress_lines_without_redraws_collapse() -> None:
    result = run(sample("pip_no_tty"), cap=8000)
    assert not result.truncated
    assert result.similar_collapsed == 40 * 23
    assert result.text.count("similar lines omitted") == 40
    assert result.text.count("Collecting ") == 40
    yes = run(sample("yes_spam"))
    assert yes.text == (
        "Waiting for database at db:5432 ... (repeated 20000x)\n"
        "Timed out waiting for database\n"
        "exit status 1"
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("pytest_failure", ["E       assert 500 == 201", "ZeroDivisionError: division by zero"]),
        ("npm_install_error", ["npm ERR! code ERESOLVE", "npm ERR! Could not resolve dependency:"]),
        ("cargo_build_errors", ["error[E0308]: mismatched types"]),
        ("gcc_make_errors", ["error: 'tok' undeclared (first use in this function)"]),
    ],
)
def test_failures_surface_their_error_lines(name: str, expected: list[str]) -> None:
    entry = sample(name)
    result = run(entry)
    assert result.truncated
    assert result.error_lines
    raw_lines = entry.data().decode().split("\n")
    for text in expected:
        quoted = [line for line in result.text.split("\n") if line.endswith(text)]
        assert quoted, text
        number = int(quoted[0].split(":", 1)[0])
        assert number in result.error_lines
        assert text.split()[-1] in raw_lines[number - 1]
    # The end of the output, where tools summarise, is always there.
    assert raw_lines[-2].replace("\x1b[1;31m", "").replace("\x1b[0m", "") in result.text


def test_without_the_failure_flag_the_same_output_has_no_quotes() -> None:
    entry = sample("pytest_failure")
    pipeline = OutputPipeline(ContextConfig(), MemoryOutputSink())
    result = pipeline.process("id", entry.data(), exit_code=0)
    assert result.error_lines == ()
    assert "ZeroDivisionError" not in result.text


def test_mixed_encodings_survive() -> None:
    result = run(sample("mixed_encoding"))
    lines = result.text.split("\n")
    assert lines[0] == "résumé.txt: 你好世界 🚀 done ✅"
    assert lines[1] == "caf\N{REPLACEMENT CHARACTER} au lait"
    assert lines[3] == "nulbyte and bell and form feed"
    assert not result.binary


# --- against a real tokenizer (opt-in) ----------------------------------------------


def real_tokens(client: httpx.Client, model: str, text: str) -> int:
    response = client.post(
        "/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 1},
    )
    response.raise_for_status()
    return int(response.json()["usage"]["prompt_tokens"])


@pytest.mark.llm
def test_estimates_are_not_below_the_models_own_count() -> None:
    """The estimate of what is kept must not be below what the model's tokenizer counts.

    Uses ``usage.prompt_tokens`` of a one-token completion, minus the same for an
    empty message (the chat template).
    """
    base_url = os.environ.get("ATROX_TEST_BASE_URL", "http://localhost:1234/v1")
    with httpx.Client(base_url=base_url, timeout=300) as client:
        models = [entry["id"] for entry in client.get("/models").json()["data"]]
        model = os.environ.get("ATROX_TEST_MODEL") or next(m for m in models if "embed" not in m)
        template = real_tokens(client, model, "a") - 1
        for entry in SAMPLES:
            result = run(entry)
            real = real_tokens(client, model, result.text) - template
            assert real <= result.kept_tokens, entry.name
