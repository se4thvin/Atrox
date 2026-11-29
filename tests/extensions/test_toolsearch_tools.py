"""Search ranking, ``tool_search`` results, ``select:`` and ``call_tool`` routing."""

from typing import Any

from toolsearch_fakes import ISSUE_SCHEMA, FakeTool, MutableSource, entry, github

from atrox.context import PINNED_METADATA_KEY as CONTEXT_PINNED_KEY
from atrox.core import ContextConfig, canonical_json
from atrox.extensions.skills.tool import PINNED_METADATA_KEY as SKILLS_PINNED_KEY
from atrox.extensions.toolsearch import (
    PINNED_METADATA_KEY,
    CallTool,
    ToolCatalogue,
    ToolEntry,
    ToolSearch,
    ToolSearchSettings,
    parameter_names,
    rank,
    render_definition,
    words,
)
from atrox.providers.tokens import estimate_text_tokens

# --- ranking ------------------------------------------------------------------------


def ranked(entries: list[ToolEntry], query: str) -> list[str]:
    return [match.entry.name for match in rank(entries, query)]


def test_words_split_names_and_drop_plurals() -> None:
    assert words("mcp__github__createIssue") == ("mcp", "github", "create", "issue")
    assert words("List the Issues, issues!") == ("list", "the", "issue")
    assert words("") == ()


def test_parameter_names_include_nested_ones() -> None:
    schema = {
        "type": "object",
        "properties": {
            "repo": {"type": "string"},
            "filter": {"type": "object", "properties": {"assignee": {"type": "string"}}},
            "items": {"type": "array", "items": {"properties": {"sku": {"type": "string"}}}},
        },
    }
    assert parameter_names(schema) == ("repo", "filter", "assignee", "items", "sku")
    assert parameter_names({"type": "object"}) == ()


def test_ranking_prefers_name_over_parameter_over_description() -> None:
    entries = [
        entry("mcp__a__alpha", "Handles a webhook delivery."),
        entry("mcp__a__beta", "Other.", {"type": "object", "properties": {"webhook": {}}}),
        entry("mcp__a__webhook", "Other."),
        entry("mcp__a__unrelated", "Nothing to see."),
    ]
    assert ranked(entries, "webhook") == ["mcp__a__webhook", "mcp__a__beta", "mcp__a__alpha"]


def test_ranking_keywords_fuzzy_and_ties() -> None:
    entries = [*github(6), entry("mcp__jira__create_issue", "Create a Jira issue.")]
    assert ranked(entries, "create an issue")[:2] == [
        "mcp__github__create_issue",
        "mcp__jira__create_issue",
    ]
    # A typo and a plural still find the tool; a full match beats a partial one.
    assert ranked(entries, "creat isues")[0] == "mcp__github__create_issue"
    assert ranked(entries, "pull request merge")[0] == "mcp__github__merge_pull_request"
    # Part of a word, and a source name, match the name.
    assert ranked(entries, "jira") == ["mcp__jira__create_issue"]
    assert set(ranked(entries, "branch")) == {"mcp__github__create_branch"}
    # The exact name always comes first.
    assert ranked(entries, "mcp__github__list_issues")[0] == "mcp__github__list_issues"
    assert ranked(entries, "kubernetes") == []
    assert ranked(entries, "") == []
    # Only stop words: they are searched as given instead of matching nothing.
    assert ranked([entry("mcp__a__to_do", "x")], "to") == ["mcp__a__to_do"]


def test_ranking_matches_word_starts_not_any_substring() -> None:
    entries = [
        entry("mcp__browser__click", "Click an element."),
        entry("mcp__browser__open_tab", "Open a tab."),
        entry("mcp__postgres__execute", "Run SQL, e.g. to insert rows or update them."),
        entry("mcp__postgres__rowcount", "Count the rows of a table."),
    ]
    # `row` is inside `browser`, which is not a match; `rows` and `rowcount` are.
    assert ranked(entries, "insert rows") == ["mcp__postgres__execute"]
    assert ranked(entries, "row") == ["mcp__postgres__rowcount", "mcp__postgres__execute"]
    assert ranked(entries, "brow") == ["mcp__browser__click", "mcp__browser__open_tab"]


def test_ranking_knows_a_few_synonyms() -> None:
    entries = [
        *github(6),
        entry("mcp__browser__navigate", "Go to a URL."),
        entry("mcp__browser__get_page_text", "Return the text of the current page."),
        entry("mcp__slack__post_message", "Post a message to a channel."),
    ]
    assert ranked(entries, "file a bug")[0] == "mcp__github__create_issue"
    assert ranked(entries, "open web page")[0] in {
        "mcp__browser__navigate",
        "mcp__browser__get_page_text",
    }
    assert ranked(entries, "download a webpage") == ["mcp__browser__get_page_text"]
    assert ranked(entries, "send chat")[0] == "mcp__slack__post_message"
    # A word that matches as written is not replaced by a synonym.
    assert ranked(entries, "create")[0].startswith("mcp__github__create_")
    assert "mcp__browser__navigate" not in ranked(entries, "create")


def test_ranking_leaves_out_weak_matches() -> None:
    entries = [*github(6), entry("mcp__jira__create_issue", "Create a Jira issue.")]
    # `list_issues`, `create_branch` share one word each: under half the best score.
    assert ranked(entries, "create issue") == [
        "mcp__github__create_issue",
        "mcp__jira__create_issue",
    ]
    # Equal matches are all kept.
    assert len(ranked(entries, "github")) == 6


def test_ranking_is_deterministic_and_stable_under_reordering() -> None:
    entries = [entry(f"mcp__s__read_{n}", "Read a thing.") for n in (3, 1, 2)]
    assert ranked(entries, "read") == ["mcp__s__read_1", "mcp__s__read_2", "mcp__s__read_3"]
    assert ranked(list(reversed(entries)), "read") == ranked(entries, "read")


# --- tool_search ----------------------------------------------------------------------


def search_tool(
    entries: list[ToolEntry], **settings: Any
) -> tuple[ToolSearch, ToolCatalogue, MutableSource]:
    source = MutableSource(entries)
    catalogue = ToolCatalogue([source], ToolSearchSettings(**settings))
    return ToolSearch(catalogue), catalogue, source


async def test_tool_search_returns_full_definitions_best_first() -> None:
    tool, _, _ = search_tool(github(5))
    result = await tool.run({"query": "create issue"})
    assert not result.is_error
    assert result.metadata["matches"][0] == "mcp__github__create_issue"
    assert result.content.startswith(
        "1 tool matches 'create issue', best first. Run one with call_tool: {\"name\": "
    )
    assert (
        "### mcp__github__create_issue (MCP server `github`)\n"
        "Create a new issue in a repository. Needs write access.\n"
        f"Arguments (JSON Schema): {canonical_json(ISSUE_SCHEMA)}"
    ) in result.content
    assert tool.read_only
    assert not tool.is_outward_facing
    assert tool.touches_paths({"query": "x"}) == []


async def test_tool_search_limits_results_and_names_the_rest() -> None:
    tool, _, _ = search_tool(github(6))
    one = await tool.run({"query": "github", "max_results": 1})
    assert one.metadata["matches"] == ["mcp__github__create_branch"]
    assert "Also matching (definitions not shown; get one with select:<name>): " in one.content
    assert "mcp__github__search_code" in one.content.rsplit("Also matching", 1)[1]
    # Above the limit the value is lowered; text numbers are accepted.
    many = await tool.run({"query": "github", "max_results": "10"})
    assert len(many.metadata["matches"]) == 6
    default = await search_tool(github(6), max_results=2)[0].run({"query": "github"})
    assert len(default.metadata["matches"]) == 2


async def test_tool_search_result_fits_the_output_cap() -> None:
    big_schema = {
        "type": "object",
        "properties": {
            f"field_{n}": {"type": "string", "description": "A long explanation. " * 6}
            for n in range(40)
        },
        "required": ["field_0"],
    }
    entries = [entry(f"mcp__big__thing_{n}", "Thing. " * 200, big_schema) for n in range(6)]
    tool, catalogue, _ = search_tool(entries)
    assert catalogue.settings.result_max_tokens < ContextConfig().tool_output_cap_tokens
    result = await tool.run({"query": "thing"})
    # The first definition is shortened instead of dropped; the rest are named.
    assert result.metadata["matches"] == ["mcp__big__thing_0"]
    assert "Arguments (shortened; the full schema is too large):" in result.content
    assert '- field_0 ("string", required): A long explanation.' in result.content
    assert "mcp__big__thing_5" in result.content
    assert estimate_text_tokens(result.content) <= ContextConfig().tool_output_cap_tokens

    small = [entry(f"mcp__s__thing_{n}", "Thing.", ISSUE_SCHEMA) for n in range(6)]
    tight, _, _ = search_tool(small, result_max_tokens=250)
    partial = await tight.run({"query": "thing", "max_results": 6})
    assert 1 <= len(partial.metadata["matches"]) < 6
    assert "Arguments (JSON Schema)" in partial.content
    assert estimate_text_tokens(partial.content) <= 250 + 150


async def test_tool_search_without_matches_and_with_bad_arguments() -> None:
    tool, _, _ = search_tool(github(5))
    nothing = await tool.run({"query": "kubernetes"})
    assert not nothing.is_error
    assert nothing.content.startswith("No deferred tool matches 'kubernetes'.")
    assert nothing.metadata["matches"] == []
    for bad in ({}, {"query": 3, "max_results": "many"}, {"query": "  "}, {"query": "select: , "}):
        result = await tool.run(bad)
        assert result.is_error
        assert result.metadata["error_kind"] == "invalid_arguments"


async def test_select_loads_exact_tools() -> None:
    entries = [*github(5), entry("mcp__time__now")]
    tool, _, source = search_tool(entries)
    result = await tool.run(
        {"query": "select:mcp__github__list_issues, mcp__github__create_issue,nope,mcp__time__now"}
    )
    assert result.metadata["matches"] == ["mcp__github__list_issues", "mcp__github__create_issue"]
    assert "### mcp__github__list_issues" in result.content
    assert "There is no tool named `nope`." in result.content
    assert "`mcp__time__now` is already in your tool list; call it directly." in result.content
    assert result.content.startswith("Run one with call_tool: ")

    missing = await tool.run({"query": "select:nope"})
    assert missing.is_error
    assert missing.metadata["error_kind"] == "tool_unavailable"

    # A tool that appeared after the session started can be selected and searched.
    source.set([*entries, entry("mcp__jira__search", "Search Jira.")])
    selected = await tool.run({"query": "SELECT:mcp__jira__search"})
    assert selected.metadata["matches"] == ["mcp__jira__search"]
    assert (await tool.run({"query": "jira"})).metadata["matches"] == ["mcp__jira__search"]
    # ... and one that was removed is reported, and no longer found.
    source.set(entries[1:])
    gone = await tool.run({"query": "select:mcp__github__create_issue"})
    assert gone.is_error
    assert "no longer available" in gone.content
    found = (await tool.run({"query": "issue"})).metadata["matches"]
    assert found == ["mcp__github__list_issues"]


async def test_results_with_definitions_are_pinned_up_to_a_session_total() -> None:
    assert PINNED_METADATA_KEY == CONTEXT_PINNED_KEY == SKILLS_PINNED_KEY
    tool, _, _ = search_tool(github(6))
    first = await tool.run({"query": "create issue"})
    assert first.metadata[PINNED_METADATA_KEY] is True
    # Nothing to keep: no pin for an empty result or an error.
    assert PINNED_METADATA_KEY not in (await tool.run({"query": "kubernetes"})).metadata
    assert PINNED_METADATA_KEY not in (await tool.run({"query": "select:nope"})).metadata

    # The same definitions again: nothing new to keep, so the repeat can be masked.
    assert PINNED_METADATA_KEY not in (await tool.run({"query": "create issue"})).metadata
    again = await tool.run({"query": "select:mcp__github__create_issue"})
    assert PINNED_METADATA_KEY not in again.metadata

    async def pinned(search: ToolSearch, name: str) -> bool:
        result = await search.run({"query": f"select:{name}"})
        return result.metadata.get(PINNED_METADATA_KEY) is True

    simple = [item.name for item in github(6)[1:]]  # five tools with the same small schema
    cost = estimate_text_tokens((await tool.run({"query": f"select:{simple[0]}"})).content)
    capped, _, _ = search_tool(github(6), pinned_max_tokens=2 * cost + cost // 2)
    pins = [await pinned(capped, name) for name in simple[:4]]
    assert pins == [True, True, False, False]  # the total is a bound for the session

    off, _, _ = search_tool(github(6), pinned_max_tokens=0)
    assert PINNED_METADATA_KEY not in (await off.run({"query": "create issue"})).metadata


def test_catalogue_is_part_of_the_tool_search_description() -> None:
    tool, catalogue, source = search_tool(github(5))
    before = tool.spec
    assert catalogue.text
    assert before.description.endswith(catalogue.text)
    source.set(github(6))
    catalogue.refresh()
    assert tool.spec is before
    assert ToolSearch(catalogue).spec == before  # built again mid-session: the same bytes


# --- call_tool ------------------------------------------------------------------------


def call_tool(entries: list[ToolEntry]) -> tuple[CallTool, ToolCatalogue, MutableSource]:
    source = MutableSource(entries)
    catalogue = ToolCatalogue([source])
    return CallTool(catalogue), catalogue, source


def test_route_returns_the_real_tool_and_checked_arguments() -> None:
    entries = github(5)
    tool, _, _ = call_tool(entries)
    routed = tool.route(
        {"name": " mcp__github__create_issue ", "arguments": {"repo": "a/b", "title": 7}}
    )
    assert routed.error is None
    assert routed.tool is entries[0].tool
    assert routed.arguments == {"repo": "a/b", "title": "7"}  # the harmless slip is repaired
    # Arguments written as a JSON string, and no arguments at all.
    as_text = tool.route(
        {"name": "mcp__github__create_issue", "arguments": '{"repo": "a/b", "title": "t"}'}
    )
    assert as_text.arguments == {"repo": "a/b", "title": "t"}
    assert tool.route({"name": "mcp__github__list_issues"}).arguments == {}
    assert not tool.read_only
    assert tool.is_outward_facing


def test_route_refuses_with_feedback_the_model_can_act_on() -> None:
    tool, _, source = call_tool(github(5))
    bad = tool.route({"name": "mcp__github__create_issue", "arguments": {"repo": "a/b"}})
    assert bad.tool is None
    assert bad.malformed
    assert bad.error is not None
    assert bad.error.startswith("Invalid arguments for mcp__github__create_issue: ")
    assert f"Arguments (JSON Schema): {canonical_json(ISSUE_SCHEMA)}" in bad.error

    unknown = tool.route({"name": "create_issue", "arguments": {}})
    assert unknown.error is not None
    assert "Did you mean: mcp__github__create_issue?" in unknown.error
    assert unknown.malformed
    assert tool.route({"arguments": {}}).error is not None
    assert tool.route({"name": "x", "arguments": 3}).error is not None
    for own in ("tool_search", "call_tool"):
        assert tool.route({"name": own}).error == (
            f"`{own}` is in your tool list; call it directly, not through call_tool."
        )
    flat = tool.route({"name": "mcp__github__create_issue", "repo": "a/b", "title": "t"})
    assert flat.error is not None
    assert "Put the tool's own arguments inside `arguments`, not next to `name`." in flat.error

    source.set(github(5)[1:])
    removed = tool.route({"name": "mcp__github__create_issue", "arguments": {}})
    assert removed.error is not None
    assert "no longer available" in removed.error
    assert not removed.malformed  # not the model's mistake: no malformed-call recovery


def test_route_names_the_tool_and_rechecks_it_before_it_runs() -> None:
    entries = [*github(5), entry("mcp__time__now")]
    tool, catalogue, source = call_tool(entries)
    routed = tool.route({"name": "mcp__github__list_issues"})
    assert routed.name == "mcp__github__list_issues"
    assert routed.stale() is None

    # Same definition from a new tool object (a reconnect): still fine.
    source.set([*github(5), entry("mcp__time__now")])
    assert routed.stale() is None

    changed = entry("mcp__github__list_issues", "List issues. And more.")
    source.set([github(5)[0], changed, *github(5)[2:], entry("mcp__time__now")])
    reason = routed.stale()
    assert reason is not None
    assert "changed its definition during this session" in reason
    assert reason.endswith("This call was approved, but it was not run.")
    # Approved in between: what was routed is still not what would run now.
    assert catalogue.approve("mcp__github__list_issues")
    reason = routed.stale()
    assert reason is not None
    assert reason.startswith("The tool `mcp__github__list_issues` changed after this call")
    assert tool.route({"name": "mcp__github__list_issues"}).stale() is None

    source.set([entry("mcp__time__now")])
    reason = routed.stale()
    assert reason is not None
    assert "no longer available" in reason

    # What cannot be routed names the tool only when the catalogue knows it.
    assert tool.route({"name": "mcp__github__list_issues"}).name == "mcp__github__list_issues"
    assert tool.route({"name": "nope"}).name is None
    assert tool.route({"name": "nope"}).stale() is None
    loaded = tool.route({"name": "mcp__time__now"})
    assert loaded.tool is None
    assert loaded.error == (
        "`mcp__time__now` is in your tool list; call it directly, not through call_tool."
    )


def test_hint_only_for_deferred_tools() -> None:
    tool, _, source = call_tool([*github(5), entry("mcp__time__now")])
    hint = tool.hint("mcp__github__list_issues")
    assert hint is not None
    assert 'call_tool: {"name": "mcp__github__list_issues", "arguments": {...}}' in hint
    assert tool.hint("mcp__time__now") is None  # loaded: it is called directly
    assert tool.hint("bash") is None
    source.set([*github(5), entry("mcp__time__now"), entry("mcp__jira__search")])
    assert tool.hint("mcp__jira__search") is not None


async def test_run_routes_and_runs_for_callers_that_do_not_route() -> None:
    entries = github(5)
    tool, _, _ = call_tool(entries)
    result = await tool.run({"name": "mcp__github__list_issues", "arguments": {}})
    assert result.content == "mcp__github__list_issues ran"
    target = entries[1].tool
    assert isinstance(target, FakeTool)
    assert target.runs == [{}]
    refused = await tool.run({"name": "nope"})
    assert refused.is_error
    assert refused.metadata["error_kind"] == "invalid_arguments"


def test_render_definition_is_stable() -> None:
    first, second = github(1)[0], github(1)[0]
    assert render_definition(first) == render_definition(second)
    assert render_definition(first, compact=True).splitlines()[-3:] == [
        '- repo ("string", required): owner/name',
        '- title ("string", required)',
        '- labels ("array")',
    ]
