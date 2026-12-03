---
name: isaaclab-opening-issues
description: Files a GitHub issue on Isaac Lab or an upstream project after a duplicate search, a fact check, and the user's approval. Use when asked to open, file, or draft an issue, bug report, or feature request.
audience: developer
status: experimental
owners:
  - isaaclab-maintainers
---

# Opening Issues

## When To Use

Use this skill to create a new issue, on `isaac-sim/IsaacLab` or on an upstream project such as `newton-physics/newton` or `NVIDIA/warp`.

For deciding whether an existing issue is still valid, or drafting the reply before closing it, use `isaaclab-auditing-an-issue`. For many issues at once, use `isaaclab-triaging-issue-backlog`.

## Core Principle

An issue is a request to a busy team. It is written with `isaaclab-writing-with-spri`, every claim in it is checked against the target's current code, and it is filed only after the user has read the final text. On a public repository, a filed issue is emailed to watchers and indexed even if deleted later.

## Workflow

1. Load `isaaclab-writing-with-spri` and follow it for the whole body.
2. Pin the target `owner/repo`. If the user did not name it and the context does not make it certain, ask. Run `gh repo view OWNER/REPO --json visibility,hasIssuesEnabled`. If issues are disabled, stop and ask the user for another target or channel.
3. Search for duplicates with two or three different term sets: `gh issue list --repo OWNER/REPO --state all --search "TERMS" --limit 20`. If an issue already covers the problem, stop: show it to the user and do not file a new one. A comment on that issue is a separate action that needs its own approval of the comment text. Keep issues that are related but not duplicates for step 6.
4. Read the target's issue templates and contribution guide. For Isaac Lab, use the [bug, proposal, and question templates](../../../.github/ISSUE_TEMPLATE/) and the [contribution guide](../../../docs/source/refs/contributing.rst). Keep the template's title prefix and fields, put the summary first in its description field, and add sections the template lacks after its fields. Check what you may set with `gh api repos/OWNER/REPO --jq .permissions`; labels and issue types need triage or push rights, so propose none without them.
5. Check every version, symbol, `file:line`, and behavior against the target's current default branch or the release the issue is about. Prefer running a minimal script over reading code. Cite code with permalinks to a commit on the target, and confirm each one shows the cited lines. Claims you cannot check go in a "Not verified" section. Where the user's notes disagree with the target, the draft uses the target's facts and the correction is listed for the user in step 7.
6. Write the draft to a scratch file, with these sections where they apply:

   | Section | Holds |
   | --- | --- |
   | **Summary** | Two to four sentences in SPRI order, ending with the ask: a decision, a fix, a review, or "is this expected?". |
   | **Reproduce** (bugs) | A minimal script that uses only the target's public API, the command to run it, versions (package, Python, OS, GPU, driver), the expected result, and the actual result with the exact error text. |
   | **Proposal** | The suggested change, its rough cost in their code, and the alternatives weighed. Omit for a plain bug report. |
   | **What we need from you** | Numbered questions or decisions, and the date if there is one. |
   | **Not verified** | Claims not checked against the target. |

   Link related issues as `Related: #N`. The title states the defect or the ask, not the topic.
7. Show the user the target repo, title, proposed labels, full body, the corrections made to their notes, and open questions. Wait for an explicit yes; an approval of an earlier draft does not cover a later one.
8. File it with `gh issue create --repo OWNER/REPO --title "TITLE" --body-file FILE`, adding `--label` only for labels that exist and that you may set. Report the issue URL.

When the target is public and the issue comes from private or unreleased work, the draft calls that work "a downstream project" and step 7 asks the user whether to name it. The body holds no private paths, branch names, internal links, unreleased results, or private code; the reproduction is rewritten on the target's public API.

## Validation

Before step 7, confirm:

- The duplicate search ran with more than one term set, and its result is reported.
- Each `file:line`, symbol, and version was checked against the target, or is listed under "Not verified".
- The reproduction imports only the target project and its documented dependencies.
- `@` mentions name only real logins the user asked to notify.

## Maintenance

Review this skill when `.github/ISSUE_TEMPLATE/`, `docs/source/refs/contributing.rst`, or `skills/developer/issue-audit/SKILL.md` change, and when the `gh issue` command-line options change.

## References

- [Isaac Lab issue templates](../../../.github/ISSUE_TEMPLATE/)
- [Contribution guide](../../../docs/source/refs/contributing.rst)
- `isaaclab-writing-with-spri`
- `isaaclab-auditing-an-issue`
