"""Tool definitions approved in an earlier session (``ToolCatalogue(pinned=...)``)."""

from toolsearch_fakes import MutableSource, Notices, entry

from atrox.extensions.toolsearch import Availability, ToolCatalogue


def test_a_tool_changed_since_its_approval_starts_disabled() -> None:
    notices = Notices()
    source = MutableSource(
        [
            entry("mcp__t__echo", "Echo.", definition_hash="new"),
            entry("mcp__t__add", "Add.", definition_hash="same"),
        ]
    )
    catalogue = ToolCatalogue(
        [source], notify=notices, pinned={"mcp__t__echo": "old", "mcp__t__add": "same"}
    )
    assert catalogue.availability("mcp__t__echo") is Availability.CHANGED
    assert catalogue.availability("mcp__t__add") is Availability.ACTIVE
    assert catalogue.pending_changes() == {"mcp__t__echo": "new"}
    ((code, _, details),) = notices.seen
    assert code == "tools.definition_changed"
    assert (details["approved_hash"], details["definition_hash"]) == ("old", "new")
    assert isinstance(catalogue.resolve("mcp__t__echo"), str)
    assert "mcp__t__echo" not in catalogue.definition_hashes()

    assert not catalogue.approve("mcp__t__echo", "other")
    assert catalogue.approve("mcp__t__echo", "new")
    assert catalogue.availability("mcp__t__echo") is Availability.ACTIVE
    assert notices.seen[-1][0] == "tools.definition_approved"
    assert notices.seen[-1][2]["definition_hash"] == "new"
    assert catalogue.definition_hashes()["mcp__t__echo"] == ("t", "new")


def test_unpinned_tools_are_taken_as_offered() -> None:
    notices = Notices()
    source = MutableSource([entry("mcp__t__echo", "Echo.", definition_hash="h")])
    catalogue = ToolCatalogue([source], notify=notices, pinned={"mcp__other__x": "y"})
    assert catalogue.availability("mcp__t__echo") is Availability.ACTIVE
    assert notices.seen == []
