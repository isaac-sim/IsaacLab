---
name: isaaclab-listing-review-todo
description: Lists the Isaac Lab pull requests waiting on the signed-in GitHub user, as a daily review checklist with overdue items first. Use when a developer asks what they need to review, for their review queue or daily review todo, which of their PRs need action, or to set up a scheduled daily review digest.
audience: developer
status: experimental
owners:
  - isaaclab-maintainers
---

# Listing the Review Todo

## When To Use

Use this skill when a developer wants to know what is waiting on them in review today: PRs to review, PRs to re-review after new commits, and their own PRs that need an action. Also use it to set up a scheduled daily run of the same list.

The list follows the team's review rules: each PR's assignee is its shepherd, the person who moves it to merge and requests its reviewers. Each review has a response target in business days by priority (P0: 1, P1: 2, P2: 5). Priority comes from a `priority:P0`, `priority:P1` or `priority:P2` label on the PR, then from the review bot's `priority:proposed:P<n>` label, and defaults to P1.

## Workflow

1. Run `skills/developer/review-todo/review_todo.py`. It needs a logged-in GitHub CLI; if it reports an authentication error, ask the developer to run `gh auth login`.

   ```bash
   python3 skills/developer/review-todo/review_todo.py
   ```

   It scans `isaac-sim/IsaacLab` by default. Pass `--repo OWNER/NAME`, once per repository, to scan others.

   Add `--include-team` to also list PRs requested only from a team the developer belongs to, which means round-robin has not picked a reviewer yet. Add `--json` for machine-readable output.

2. Present the result as returned: a checklist with four sections.

   | Section | Meaning |
   |---|---|
   | Reviews to give | The developer is a requested reviewer. |
   | Re-reviews after new commits | The developer commented or requested changes, and the author pushed since. |
   | PRs you shepherd that need you | Ready PRs assigned to the developer as shepherd (their own, or an external PR they were round-robined onto) that have no reviewers, have changes requested, fail CI, are approved and ready to merge, or wait on reviewers past the target. |
   | Team requests with no reviewer yet | Only with `--include-team`. |

   Lead with one line that says how many items are overdue. Keep the order: overdue first, then by priority and waiting time. Do not drop items or reorder by your own judgment.

3. Offer the next step, and act only on the developer's choice: open a PR with `gh pr view NUMBER --repo OWNER/NAME --web`, check it out with `gh pr checkout NUMBER --repo OWNER/NAME`, or start a review with the repository's review workflow.

   Post review feedback as a GitHub review, never as a plain PR comment: `gh pr review NUMBER --repo OWNER/NAME --comment --body "..."`, or `--approve` and `--request-changes`. A plain comment from `gh pr comment` counts as review activity and as a first response, but only a submitted review clears the review request and records an approval or requested changes. Bot commands such as `run-ci` count as neither.

## Scheduled Runs

The script is the same for interactive and scheduled use, so any scheduler can run it.

- **Any agent or none.** A cron entry writes the list to a file each weekday morning, and any agent can read that file. Use absolute paths, since cron starts with a minimal environment and `gh` must be on its `PATH`:

  ```cron
  0 8 * * 1-5 /usr/bin/python3 /path/to/IsaacLab/skills/developer/review-todo/review_todo.py --output $HOME/review-todo.md
  ```

- **Claude Code.** Run it headless from cron with `claude -p "Use the isaaclab-listing-review-todo skill and give me today's review list"`, or schedule the same prompt with the app's scheduled tasks.
- **Codex.** Run it headless from cron with `codex exec "Use the isaaclab-listing-review-todo skill and give me today's review list"`.
- **Other agents.** Point the agent at the file written by cron, or ask it to run the script directly.

Run the agent from an Isaac Lab checkout so it discovers this skill. A scheduled run only reads GitHub; it never comments, approves or assigns.

## Validation

Run the script once interactively and check that the PRs it lists match the developer's review requests on GitHub:

```bash
python3 skills/developer/review-todo/review_todo.py --json
gh search prs --review-requested @me --state open --repo isaac-sim/IsaacLab
```

If skills changed, run:

```bash
uv run --no-project python tools/skills/cli.py check
```

## Maintenance

Keep the response targets and the priority default in `skills/developer/review-todo/review_todo.py` in line with the team's review policy.

The script reads plain pull request data today. When the review project goes live, switch each input below to the project and update the When To Use section:

| Input | Read today from | Read once the project exists |
|---|---|---|
| Priority | A `priority:P<n>` label, then `priority:proposed:P<n>`, default P1 | The project's priority field |
| Shepherd and reviewers | The assignee is the shepherd; review requests are the reviewers | Unchanged, unless the project adds reviewer fields |
| Due date | Request time plus the target for the priority | The project's review due field |
| Unassigned PRs | Team-only review requests | The project's triage view |

Reading project fields needs a token with the `read:project` scope (`gh auth refresh -s read:project`).

## References

- [Review todo script](review_todo.py)
- [PR workflow skill](../pr-workflow/SKILL.md)
- [Contributing guide](../../../docs/source/refs/contributing.rst)
