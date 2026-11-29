"""``garden``: clean-up proposals as a diff, never applied on their own."""

from datetime import timedelta
from pathlib import Path

import pytest
from memory_fixtures import SESSION, START, agent_file, draft, make_store, read

from atrox.memory import MemoryConflictError, MemoryStore, apply_report, garden


def snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted((root / ".agent").rglob("*"))
        if path.is_file()
    }


def edit_file(root: Path, name: str, old: str, new: str) -> None:
    path = agent_file(root, name)
    text = path.read_bytes().decode()
    assert old in text
    path.write_bytes(text.replace(old, new).encode())


def messy(tmp_path: Path) -> MemoryStore:
    """A store with one of everything ``garden`` looks for."""
    store, clock = make_store(tmp_path)
    store.write(
        draft("dup-old", title="Tabs", body="Indent with  tabs.", tags=("style",)), session=SESSION
    )
    store.write(draft("lonely", body="An old guess.", tags=("guess",)), session=SESSION)
    store.write(draft("checked", body="An old fact.", verified="ran it"), session=SESSION)
    store.write(draft("from-user", body="An old wish.", source="user"), session=SESSION)
    store.write(draft("orig", body="Version one."), session=SESSION)
    clock.advance(120 * 86400)
    store.write(
        draft("dup-new", title="Tabs again", body="indent with tabs.", tags=("tabs",)),
        session=SESSION,
    )
    store.write(draft("next", body="Version two.", supersedes="orig"), session=SESSION)
    store.write(draft("dangling", body="Points nowhere."), session=SESSION)
    # A crash between the two writes of a supersession: `orig` was never marked.
    edit_file(
        tmp_path,
        "notes/orig.md",
        "status: superseded\nsuperseded_by: next",
        "status: active\nsuperseded_by:",
    )
    edit_file(tmp_path, "notes/dangling.md", "supersedes:", "supersedes: no-such-note")
    agent_file(tmp_path, "notes/junk.md").write_text("not a note\n", encoding="utf-8")
    return store


def test_a_tidy_memory_needs_no_clean_up(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    store.write(draft("a"), session=SESSION)
    store.write(draft("b", supersedes="a"), session=SESSION)

    report = garden(store, START)

    assert report.proposals == ()
    assert report.diff() == ""
    assert report.summary() == "Memory clean-up proposal: nothing to clean up."


def test_garden_finds_every_kind_of_problem(tmp_path: Path) -> None:
    store = messy(tmp_path)

    report = garden(store, START + timedelta(days=121))

    assert [(p.kind, p.notes) for p in report.proposals] == [
        ("superseded", ("orig", "next")),
        ("dangling", ("dangling",)),
        ("duplicate", ("dup-new", "dup-old")),
        ("stale", ("lonely",)),
        ("invalid", (".agent/notes/junk.md",)),
    ]
    assert [edit.path for edit in report.edits] == [
        ".agent/notes/dangling.md",
        ".agent/notes/dup-new.md",
        ".agent/notes/dup-old.md",
        ".agent/notes/lonely.md",
        ".agent/notes/orig.md",
    ]
    assert report.summary().split("\n") == [
        "Memory clean-up proposal (5 findings, 5 files):",
        "- superseded: [orig] is superseded by [next] but not marked so",
        "- dangling: [dangling] supersedes [no-such-note], which does not exist",
        "- duplicate: [dup-old] say the same as [dup-new] (the newest); keep that one",
        "- stale: [lonely] is unverified and was not updated for 121 days",
        "- invalid: .agent/notes/junk.md is not a valid note: the file does not start with a "
        "`---` frontmatter block",
    ]


def test_the_proposal_is_a_unified_diff_and_changes_nothing(tmp_path: Path) -> None:
    store = messy(tmp_path)
    before = snapshot(tmp_path)

    report = garden(store, START + timedelta(days=121))
    diff = report.diff()

    assert snapshot(tmp_path) == before
    assert diff == garden(store, START + timedelta(days=121)).diff()
    assert diff.count("--- a/.agent/notes/") == 5
    assert (
        "--- a/.agent/notes/orig.md\n"
        "+++ b/.agent/notes/orig.md\n"
        "@@ -9,7 +9,7 @@\n"
        " updated: 2026-11-28T12:00:00Z\n"
        " verified:\n"
        " supersedes:\n"
        "-status: active\n"
        "-superseded_by:\n"
        "+status: superseded\n"
        "+superseded_by: next\n"
        " ---\n"
        " Version one.\n"
    ) in diff
    assert "-tags: [tabs]\n+tags: [style, tabs]\n" in diff
    assert "-supersedes: no-such-note\n+supersedes:\n" in diff
    assert "-status: active\n+status: stale\n" in diff


def test_applying_an_approved_report_edits_the_notes_and_the_index(tmp_path: Path) -> None:
    store = messy(tmp_path)
    report = garden(store, START + timedelta(days=121))

    changed = apply_report(store, report)

    assert changed == 5
    notes = store.scan().by_id()
    assert (notes["orig"].status, notes["orig"].superseded_by) == ("superseded", "next")
    assert (notes["dup-old"].status, notes["dup-old"].superseded_by) == ("superseded", "dup-new")
    assert notes["dup-new"].tags == ("style", "tabs")
    assert notes["dangling"].supersedes == ""
    assert notes["lonely"].status == "stale"
    listed = [
        line.split("]")[0][3:]
        for line in read(tmp_path, "MEMORY.md").split("\n")
        if line.startswith("- [")
    ]
    assert sorted(listed) == ["checked", "dangling", "dup-new", "from-user", "next"]
    # Only the invalid file, which needs a person, is left to report.
    assert [p.kind for p in garden(store, START + timedelta(days=121)).proposals] == ["invalid"]


def test_a_report_is_not_applied_to_files_that_changed_since(tmp_path: Path) -> None:
    store = messy(tmp_path)
    report = garden(store, START + timedelta(days=121))
    store.write(draft("lonely", body="Checked again today."), session=SESSION)
    before = snapshot(tmp_path)

    with pytest.raises(MemoryConflictError, match="changed since the clean-up was proposed"):
        apply_report(store, report)

    assert snapshot(tmp_path) == before


def test_notes_that_are_young_verified_or_from_the_user_are_not_stale(tmp_path: Path) -> None:
    store = messy(tmp_path)

    young = garden(store, START + timedelta(days=121 + 0))
    early = garden(store, START + timedelta(days=89))

    assert [p.notes for p in young.proposals if p.kind == "stale"] == [("lonely",)]
    assert [p for p in early.proposals if p.kind == "stale"] == []


def test_rival_supersessions_are_reported_for_a_person_to_decide(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    store.write(draft("base"), session=SESSION)
    store.write(draft("left", body="Left says."), session=SESSION)
    store.write(draft("right", body="Right says.", supersedes="base"), session=SESSION)
    edit_file(tmp_path, "notes/left.md", "supersedes:", "supersedes: base")

    report = garden(store, START)

    (conflict,) = report.proposals
    assert (conflict.kind, conflict.notes, conflict.edits) == (
        "conflict",
        ("base", "left", "right"),
        (),
    )
    assert "[left], [right] all supersede [base]" in conflict.reason
    assert report.diff() == ""


def test_a_note_is_changed_by_at_most_one_rule(tmp_path: Path) -> None:
    store, clock = make_store(tmp_path)
    store.write(draft("a", title="Same", body="Same body."), session=SESSION)
    store.write(draft("b", title="Same", body="Same body."), session=SESSION)
    store.write(draft("c", title="Same", body="Other body."), session=SESSION)
    clock.advance(200 * 86400)

    report = garden(store, clock.now())

    paths = [edit.path for edit in report.edits]
    assert len(paths) == len(set(paths))
    kinds = [(p.kind, p.notes) for p in report.proposals]
    assert kinds == [("duplicate", ("a", "b", "c"))] or kinds[0][0] == "duplicate"
    apply_report(store, report)
    assert [p.kind for p in garden(store, clock.now()).proposals] in ([], ["stale"])
