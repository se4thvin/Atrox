"""The policy engine behind the command line: headless denials, the master switch, modes."""

import json
from pathlib import Path
from typing import Any

from cli_fixtures import Cli, call

from atrox.app.testing import fake_wiring
from atrox.cli.headless import EXIT_OK, EXIT_STOPPED
from atrox.core import FakeClock
from atrox.providers.fake import response
from atrox.safety import AuditLog, AuditRecord


def of_type(cli: Cli, kind: str) -> list[dict[str, Any]]:
    return [event for event in cli.events() if event["type"] == kind]


def audit(cli: Cli) -> list[AuditRecord]:
    return list(AuditLog(cli.home / "audit", clock=FakeClock()).records())


def push_then_done() -> Any:
    return fake_wiring(
        response(tool_calls=[call("bash", command="git push origin main")]), response("Done.")
    )


def test_headless_denies_what_needs_a_person_and_says_so(tmp_path: Path) -> None:
    fakes = push_then_done()
    cli = Cli(tmp_path, wiring=fakes.wiring)

    assert cli("-p", "ship it") == EXIT_OK

    assert fakes.sandbox.backend.calls == []
    (requested,) = of_type(cli, "approval.requested")
    assert requested["payload"] == {
        "name": "bash",
        "arguments": {"command": "git push origin main"},
        "rule": "builtin.git-remote-write",
        "reason": "git push",
    }
    (resolved,) = of_type(cli, "approval.resolved")
    assert (resolved["decision"], resolved["by"]) == ("denied", "unattended")
    (denied,) = of_type(cli, "tool.denied")
    assert denied["rule"] == "builtin.git-remote-write"
    assert "nobody can be asked in this unattended run" in denied["reason"]
    types = cli.event_types()
    assert types[0] == "session.started"
    assert types.index("policy.mode_changed") < types.index("tool.denied")
    (mode,) = of_type(cli, "policy.mode_changed")
    assert (mode["mode"], mode["guardrails"], mode["by"]) == ("accept-edits", "on", "config")
    decisions = [r for r in audit(cli) if r.action == "policy.decision"]
    assert [(r.decision.value, r.approver) for r in decisions] == [
        ("ask", None),
        ("deny", "unattended"),
    ]


def test_ordinary_shell_commands_run_without_a_question(tmp_path: Path) -> None:
    fakes = fake_wiring(response(tool_calls=[call("bash", command="ls")]), response("Done."))
    cli = Cli(tmp_path, wiring=fakes.wiring)

    assert cli("-p", "look") == EXIT_OK

    (approved,) = of_type(cli, "tool.approved")
    assert (approved["by"], approved["rule"]) == ("policy", "default.shell-in-sandbox")
    assert [c.cmd for c in fakes.sandbox.backend.calls] == ["ls"]


def test_three_denials_in_a_row_stop_a_headless_run(tmp_path: Path) -> None:
    pushes = [
        response(tool_calls=[call("bash", command=f"git push origin b{n}")]) for n in range(5)
    ]
    cli = Cli(tmp_path, wiring=fake_wiring(*pushes).wiring)

    assert cli("-p", "push everything") == EXIT_STOPPED

    (ended,) = of_type(cli, "turn.ended")
    assert ended["reason"] == "denial_limit"
    assert "3 tool calls in a row were denied" in ended["detail"]
    assert len(of_type(cli, "tool.denied")) == 3


def test_no_guardrails_turns_the_master_switch_and_announces_it(tmp_path: Path) -> None:
    fakes = push_then_done()
    cli = Cli(tmp_path, wiring=fakes.wiring)

    assert cli("-p", "ship it", "--no-guardrails") == EXIT_OK

    assert [c.cmd for c in fakes.sandbox.backend.calls] == ["git push origin main"]
    assert of_type(cli, "approval.requested") == []
    (approved,) = of_type(cli, "tool.approved")
    assert (approved["by"], approved["rule"]) == ("guardrails_off", "guardrails.off")
    (mode,) = of_type(cli, "policy.mode_changed")
    assert (mode["guardrails"], mode["previous"]) == ("off", None)
    assert [w["code"] for w in of_type(cli, "warning")] == ["guardrails.off"]
    assert "GUARDRAILS OFF" in cli.err
    records = audit(cli)
    assert [(r.action, r.rule_id) for r in records] == [
        ("policy.mode", None),
        ("policy.decision", "guardrails.off"),
    ]
    assert records[0].details["guardrails"] == "off"


def test_permission_mode_flag(tmp_path: Path) -> None:
    write = response(tool_calls=[call("write", path="a.txt", content="x")])
    planned = fake_wiring(write, response("Here is the plan."))
    cli = Cli(tmp_path, wiring=planned.wiring)

    assert cli("-p", "plan", "--permission-mode", "plan") == EXIT_OK
    (denied,) = of_type(cli, "tool.denied")
    assert denied["rule"] == "mode.plan"
    assert "/workspace/a.txt" not in planned.sandbox.backend.files

    default = fake_wiring(write, response("Could not write."))
    cli.wiring = default.wiring
    assert cli("-p", "write", "--permission-mode", "default") == EXIT_OK
    assert of_type(cli, "tool.denied")[0]["rule"] == "mode.default.edit"

    # (One more answer: after an edit nothing checked, the engine asks once more.)
    edits = fake_wiring(write, response("Written."), response("Written and checked."))
    cli.wiring = edits.wiring
    assert cli("-p", "write", "--permission-mode", "accept-edits") == EXIT_OK
    assert of_type(cli, "tool.approved")[0]["rule"] == "mode.accept-edits"
    assert edits.sandbox.text("a.txt") == "x"


def test_a_headless_run_accepts_edits_unless_a_mode_was_chosen(tmp_path: Path) -> None:
    script = (
        response(
            tool_calls=[
                call("write", path="a.txt", content="x"),
                call("write", path=".envrc", content="export X=1"),
                call("bash", command="git push"),
            ]
        ),
        response("Done."),
        response("Done and checked."),
    )
    cli = Cli(tmp_path, wiring=fake_wiring(*script).wiring)

    # No mode anywhere: workspace edits run; what always asks is still denied.
    assert cli("-p", "go") == EXIT_OK
    assert [e["rule"] for e in of_type(cli, "tool.approved")] == ["mode.accept-edits"]
    assert [(e["by"], e["rule"]) for e in of_type(cli, "tool.denied")] == [
        ("unattended", "builtin.host-executed-file"),
        ("unattended", "builtin.git-remote-write"),
    ]
    assert of_type(cli, "policy.mode_changed")[0]["mode"] == "accept-edits"

    # A mode the user chose is respected, also an explicit `default`.
    for source in ("user", "env", "flag"):
        chosen = Cli(tmp_path / source, wiring=fake_wiring(*script).wiring)
        argv = ["-p", "go"]
        if source == "user":
            chosen.write_user_config('[permissions]\nmode = "default"\n')
        elif source == "env":
            chosen.env["ATROX_PERMISSIONS__MODE"] = "default"
        else:
            argv += ["--permission-mode", "default"]
        (tmp_path / source).mkdir(exist_ok=True)
        # All three calls are denied: three in a row end the run.
        assert chosen(*argv) == EXIT_STOPPED, source
        assert of_type(chosen, "tool.approved") == [], source
        assert of_type(chosen, "tool.denied")[0]["rule"] == "mode.default.edit", source

    # Other commands show the configuration as it is: the default is a headless matter.
    assert cli("config", "show", "--json") == 0
    assert json.loads(cli.out)["config"]["permissions"]["mode"] == "default"

    assert cli("config", "show", "--json", "--permission-mode", "plan") == 0
    assert json.loads(cli.out)["config"]["permissions"]["mode"] == "plan"


def test_user_rules_and_the_unattended_answer_come_from_the_user_config(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_user_config(
        '[permissions]\ndeny = ["bash(rm:*)"]\nunattended = "allow"\nallow = ["write"]\n'
    )
    fakes = fake_wiring(
        response(
            tool_calls=[
                call("bash", command="rm -rf build"),
                call("bash", command="git push"),
                call("write", path="a.txt", content="x"),
            ]
        ),
        response("Done."),
        response("Done and checked."),
    )
    cli.wiring = fakes.wiring

    assert cli("-p", "go") == EXIT_OK

    (denied,) = of_type(cli, "tool.denied")
    assert (denied["by"], denied["rule"]) == ("policy", "user.deny.1")
    approved = [(e["by"], e["rule"]) for e in of_type(cli, "tool.approved")]
    assert approved == [("unattended", "builtin.git-remote-write"), ("policy", "user.allow.1")]
    assert [c.cmd for c in fakes.sandbox.backend.calls if isinstance(c.cmd, str)] == ["git push"]


def test_a_trusted_projects_rules_are_added_but_cannot_relax(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    cli.write_project_config(
        '[permissions]\ndeny = ["bash(make deploy:*)"]\nallow = ["bash", "bash(git push:*)"]\n'
    )
    script = (
        response(
            tool_calls=[call("bash", command="make deploy"), call("bash", command="git push")]
        ),
        response("Done."),
    )

    # Untrusted: the project's rules are ignored, with a warning.
    cli.wiring = fake_wiring(*script).wiring
    assert cli("-p", "go") == EXIT_OK
    assert [e["rule"] for e in of_type(cli, "tool.approved")] == ["default.shell-in-sandbox"]
    ignored = [w["details"]["key"] for w in of_type(cli, "warning")]
    assert ignored == ["permissions.allow", "permissions.deny"]

    # Trusted: its deny applies, and its allow still does not lift the built-in ask.
    assert cli("trust") == 0
    cli.wiring = fake_wiring(*script).wiring
    assert cli("-p", "go") == EXIT_OK
    assert [(e["by"], e["rule"]) for e in of_type(cli, "tool.denied")] == [
        ("policy", "project.deny.1"),
        ("unattended", "builtin.git-remote-write"),
    ]


def test_a_bad_permission_rule_fails_the_start_with_its_reason(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=fake_wiring(response("Hi.")).wiring)
    cli.write_user_config('[permissions]\nallow = ["bash(a && b)"]\n')

    assert cli("-p", "hello", "--format", "text") != EXIT_OK
    assert "permission rule 'bash(a && b)'" in cli.err


def test_an_untrusted_workspace_starts_tainted_until_the_user_trusts_it(tmp_path: Path) -> None:
    cli = Cli(tmp_path, wiring=push_then_done().wiring)
    cli.env["ATROX_PERMISSIONS__WORKSPACE"] = "auto"
    cli.write_user_config('[permissions]\nunattended = "allow"\n')

    assert cli("-p", "ship it") == EXIT_OK
    assert "atrox trust" in cli.err
    (tainted,) = of_type(cli, "session.tainted")
    assert tainted["source_kind"] == "workspace"
    warnings = [e["code"] for e in of_type(cli, "warning")]
    assert "taint.untrusted_workspace" in warnings
    # unattended = "allow" does not answer for a person in a tainted session.
    (denied,) = of_type(cli, "tool.denied")
    assert "untrusted content" in denied["reason"]

    # `atrox trust` works for a project without a config file too.
    assert cli("trust") == 0
    cli.wiring = push_then_done().wiring
    assert cli("-p", "ship it") == EXIT_OK
    assert "atrox trust" not in cli.err
    assert of_type(cli, "session.tainted") == []
    assert of_type(cli, "tool.denied") == []
