# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backport regressions at the Git worktree and inference transport boundaries."""

import importlib.util
import io
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("resolver", Path(__file__).with_name("resolve_backport_conflicts.py"))
resolver = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(resolver)


@pytest.fixture
def conflict(tmp_path, monkeypatch):
    """Make a real cherry-pick conflict with release-only coverage outside the conflict."""
    monkeypatch.chdir(tmp_path)

    def git(*args, check=True):
        return subprocess.run(["git", *args], check=check, capture_output=True, text=True).stdout.strip()

    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    git("config", "commit.gpgsign", "false")
    git("config", "core.hooksPath", "/dev/null")
    path = tmp_path / "example.py"
    initial = 'def value():\n    return "base"\n' + "\n# Separate unchanged code\n" * 20
    path.write_text(initial)
    git("add", ".")
    git("commit", "-m", "Baseline")
    base = git("rev-parse", "HEAD")
    path.write_text(initial.replace('"base"', '"source"'))
    git("commit", "-am", "Fix the value without changing other behavior")
    source = git("rev-parse", "HEAD")
    git("checkout", "-b", "release", base)
    retained = "\ndef test_release_only():\n    assert value() is not None\n"
    path.write_text(initial.replace('"base"', '"release"') + retained)
    git("commit", "-am", "Release behavior and coverage")
    target = git("rev-parse", "HEAD")
    git("cherry-pick", source, check=False)
    context = resolver.collect_conflict_context(base, source, target, source)
    return context, path, git, retained


def _proposal(content='    return "source"\n'):
    return {"resolutions": [{"path": "example.py", "hunks": [{"id": 0, "content": content}]}]}


def test_hunk_resolution_preserves_release_coverage_and_stages_only_the_conflict(conflict):
    context, path, git, retained = conflict
    resolutions = resolver.validate_resolutions(_proposal(), context)
    resolver.apply_resolutions(resolutions, context)
    namespace = {}
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    assert namespace["value"]() == "source"
    namespace["test_release_only"]()
    assert path.read_text().endswith(retained)
    assert git("diff", "--name-only", "--diff-filter=U") == ""
    assert git("diff", "--cached", "--name-only") == "example.py"
    assert git("rev-parse", "CHERRY_PICK_HEAD") == context["source_commit"]


def test_whole_file_replacement_cannot_drop_release_only_tests(conflict):
    context, path, git, retained = conflict
    before = path.read_bytes()
    destructive = {
        "resolutions": [{"path": "example.py", "action": "write", "content": 'def value():\n    return "source"\n'}]
    }
    with pytest.raises(resolver.ConflictResolutionError):
        resolver.validate_resolutions(destructive, context)
    assert path.read_bytes() == before
    assert git("diff", "--name-only", "--diff-filter=U") == "example.py"


@pytest.mark.parametrize("source_removes_test", [False, True])
def test_large_conflict_keeps_release_tests_unless_source_explicitly_removed_them(conflict, source_removes_test):
    context, path, _, retained = conflict
    metadata = context["conflicted_files"][0]
    before = path.read_bytes()
    metadata["current_conflict"]["content"] = (
        "<<<<<<< HEAD\n"
        + metadata["target_before"]["content"]
        + "=======\n"
        + metadata["source_after"]["content"]
        + ">>>>>>> source\n"
    )
    if source_removes_test:
        metadata["source_before"]["content"] += retained
        result = resolver.validate_resolutions(_proposal(metadata["source_after"]["content"]), context)
        assert result[0]["content"] == metadata["source_after"]["content"]
    else:
        with pytest.raises(resolver.ConflictResolutionError, match="drops release tests"):
            resolver.validate_resolutions(_proposal(metadata["source_after"]["content"]), context)
    assert path.read_bytes() == before


@pytest.mark.parametrize("content", ["    return (\n", "<<<<<<< unresolved\n", '    return "source"'])
def test_invalid_hunk_is_rejected_before_writing(conflict, content):
    context, path, _, _ = conflict
    before = path.read_bytes()
    with pytest.raises(resolver.ConflictResolutionError):
        resolver.validate_resolutions(_proposal(content), context)
    assert path.read_bytes() == before


def test_invalid_proposal_gets_one_repair_before_staging(conflict, monkeypatch):
    context, path, _, retained = conflict
    responses = iter([_proposal("    return (\n"), _proposal()])

    def complete(payload, api_key):
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(next(responses))}}]}

    monkeypatch.setattr(resolver, "_request_json", complete)
    resolutions = resolver.request_resolutions(context, "test-key", ("test-model",))
    resolver.apply_resolutions(resolutions, context)
    assert path.read_text().endswith(retained)
    assert 'return "source"' in path.read_text()


def test_multiple_hunks_are_reassembled_by_id_without_touching_the_gap(conflict):
    context, _, _, _ = conflict
    metadata = context["conflicted_files"][0]
    gap = "\n# Release-only context between conflicts\n"
    metadata["current_conflict"]["content"] += gap + "<<<<<<< HEAD\nx = 1\n=======\nx = 2\n>>>>>>> source\n"
    proposal = _proposal()
    proposal["resolutions"][0]["hunks"].insert(0, {"id": 1, "content": "x = 2\n"})
    content = resolver.validate_resolutions(proposal, context)[0]["content"]
    assert content.endswith(gap + "x = 2\n")
    assert 'return "source"' in content


def test_modify_delete_conflict_requires_manual_resolution(conflict):
    context, _, git, _ = conflict
    git("cherry-pick", "--abort")
    git("checkout", "-b", "delete", context["source_parent"])
    git("rm", "example.py")
    git("commit", "-m", "Remove example")
    source = git("rev-parse", "HEAD")
    git("checkout", "release")
    git("cherry-pick", source, check=False)
    with pytest.raises(resolver.ConflictResolutionError, match="structural conflict"):
        resolver.collect_conflict_context(context["source_parent"], source, context["release_base"], source)
    assert git("diff", "--name-only", "--diff-filter=U") == "example.py"


def test_gateway_html_403_reports_access_failure_without_exposing_response(monkeypatch):
    def denied(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://inference-api.nvidia.com",
            403,
            "Forbidden",
            {"Content-Type": "text/html"},
            io.BytesIO(b"<html>sensitive gateway details</html>"),
        )

    monkeypatch.setattr(resolver.urllib.request, "urlopen", denied)
    with pytest.raises(resolver.ConflictResolutionError, match="gateway.*HTML HTTP 403") as error:
        resolver._request_json({}, "test-key")
    assert "sensitive gateway details" not in str(error.value)
    assert "test-key" not in str(error.value)


def test_truncated_completion_is_not_accepted_even_with_valid_json():
    with pytest.raises(resolver.ConflictResolutionError, match="did not complete"):
        resolver._extract_completion_output(
            {"choices": [{"finish_reason": "length", "message": {"content": '{"resolutions": []}'}}]}
        )
