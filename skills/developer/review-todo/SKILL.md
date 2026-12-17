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

Use this skill when an Isaac Lab core-team member wants to know what is waiting on them in review today: PRs to review, PRs to re-review after new commits, and the PRs they shepherd that need an action. Also use it to set up a scheduled daily run of the same list.

It is a core-team tool and follows the core team's review rules, which are written down here until the team publishes them: each PR's assignee is its shepherd, the person who moves it to merge and requests its reviewers. Each review has a response target by priority (P0: 1, P1: 2, P2: 5 business days, counted on UTC weekdays). Priority comes from a `priority:P0`, `priority:P1` or `priority:P2` label on the PR, then from the review bot's `priority:proposed:P<n>` label, and defaults to P1.

## Workflow

1. Run `skills/developer/review-todo/review_todo.py`. It needs a logged-in GitHub CLI; if it reports an authentication error, ask the developer to run `gh auth login`.

   ```bash
   uv run --no-project python skills/developer/review-todo/review_todo.py
   ```

2. Present the result as returned: a checklist with three sections.

   | Section | Meaning |
   |---|---|
   | Reviews to give | The developer is a requested reviewer. The clock starts at the later of the request and the PR becoming ready. |
   | Re-reviews after new commits | The developer submitted a review with comments or requested changes, and new commits arrived since. GitHub records no push time, so the clock starts at the later of that review and the head commit's date. An approval, even one followed by a comment review, or a dismissed review ends the loop. |
   | PRs you shepherd | Ready PRs assigned to the developer as shepherd (their own, or an external PR they were round-robined onto), and their own ready PRs with no assignee yet. Each needs one action: request reviewers when nobody is pending and the PR is not approved, address feedback or ask the reviewers to look again after a fix, fix failing CI, check that an approved PR with passing CI merges cleanly, or nudge the named reviewers who are past their own target. Only that last action carries a clock. |

   Lead with one line that says how many items are overdue. Keep the order: overdue first, then by priority and waiting time. Do not drop items or reorder by your own judgment.

3. Offer the next step, and act only on the developer's choice: open a PR with `gh pr view NUMBER --repo isaac-sim/IsaacLab --web`, or check it out with `gh pr checkout NUMBER --repo isaac-sim/IsaacLab`.

   Post review feedback as a GitHub review, never as a plain PR comment: `gh pr review NUMBER --repo isaac-sim/IsaacLab --comment --body "..."`, or `--approve` and `--request-changes`. Only a submitted review clears the review request, so a PR answered with a plain `gh pr comment` stays on the list.

## Scheduled Runs

The script is the same for interactive and scheduled use, so any scheduler can run it.

- **Cron.** A cron entry writes the list to a file each weekday morning. Cron starts with `PATH=/usr/bin:/bin`, so set a `PATH` that contains `gh` and use absolute paths:

  ```cron
  PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
  0 8 * * 1-5 python3 /path/to/IsaacLab/skills/developer/review-todo/review_todo.py --output $HOME/review-todo.md
  ```

- **Agents.** Point any agent at the file cron writes. To have the agent run the list itself, start it from an Isaac Lab checkout so it discovers this skill, for example with a scheduled task in the Claude Code app.

A scheduled run only reads GitHub; it never comments, approves or assigns.

## Validation

Run the script once interactively and check that its "Reviews to give" section lists the same PRs as GitHub's search for personal review requests on ready PRs:

```bash
uv run --no-project python skills/developer/review-todo/review_todo.py
gh search prs "user-review-requested:@me" --repo isaac-sim/IsaacLab --state open --draft=false --limit 100
```

If skills changed, run:

```bash
uv run --no-project python tools/skills/cli.py check
```

## Maintenance

Keep the response targets and the priority default in `skills/developer/review-todo/review_todo.py` in line with the review rules in When To Use.

## References

- [Review todo script](review_todo.py)
- [PR workflow skill](../pr-workflow/SKILL.md)
- [Contributing guide](../../../docs/source/refs/contributing.rst)
