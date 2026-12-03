---
name: isaaclab-writing-with-spri
description: Orders issues, PR descriptions, and requests to other teams so the point comes first. Use when writing an issue, a PR description, a design note, or a message asking another team for a decision.
audience: developer
status: experimental
owners:
  - isaaclab-maintainers
---

# Writing with SPRI

## When To Use

Use this skill for issues, PR descriptions, design notes, and requests to other teams (Isaac Sim, Newton, Warp). It is not for commit messages, review comments, or chat replies.

For filing an issue, use `isaaclab-opening-issues`, which applies this skill. For what a PR description must contain, follow [Writing the pull request description](../../../docs/source/refs/contributing.rst#writing-the-pull-request-description).

## Core Principle

SPRI is Louis Timbal-Duclaux's writing method (Situation, Problème, Résolution, Information). It orders text the way a reader thinks: what is true now, what is wrong with it, what this changes, then the evidence. The reader gets the point from the opening and reads on only for what they need.

## Workflow

1. Name the reader and what you need from them: a decision, a fix, a review, or only awareness.
2. Collect the source facts. Every fact, number, date, and name in the text comes from them or from a check you ran. When something is missing (a deadline, an owner, a measurement), write that it is missing or ask the user. Inferences count as invented facts: a test's assertions guessed from its name, a side effect guessed from the diff, or a list of checks "not run" that the facts do not state.
3. Write the opening, in this order:
   - **Situation:** what is true now, in terms the reader already accepts.
   - **Problem:** what is wrong or missing, and what it costs the reader or their users.
   - **Resolution:** what this change or request does about it.
   - **Information:** the ask, if there is one, then a pointer to the evidence.

   Keep the code names and numbers that are the point ("2.6 ms to 0.75 ms per substep", "`is_identity_pose` rejects `[0, 0, 0, -1]`"). For a performance change, the number is in the first sentence or summary bullet. Leave out the rest, such as lists of helpers the diff already shows.
4. Size the text to the change:
   - **Small change** (a fix, a dependency bump): two to four sentences in SPRI order, then the validation. A table if there are numbers. No headings.
   - **Larger change or issue:** a `## Summary` of two to four sentences or bullets in SPRI order, then sections for the details and the evidence, named by what they hold ("Performance", "Tests", "What we need from you").
   - **Long document** (design note, cross-team brief): as above, and each long section opens with two or three sentences that give its own point before its details.
5. When a template applies (the [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md), an issue template), keep its fields and put the summary first in its description field.

See [examples](examples.md) for merged PR descriptions that follow this order at three sizes.

## Validation

- Read only the summary, or the first two sentences of a small change. They say what was true, what was wrong, and what changes.
- The text is no longer than the change needs. Each point is made once, and no section restates the diff (lists of new helpers, renames, or signatures).
- Every number, date, owner, and `file:line` traces to the source facts or a check you ran.
- An agent-written opening that starts with history ("We noticed X, then tried Y") is rewritten to start from the current situation.

## Maintenance

Review this skill when `.github/PULL_REQUEST_TEMPLATE.md`, the issue templates in `.github/ISSUE_TEMPLATE/`, or the PR description section of `docs/source/refs/contributing.rst` change. Replace an example when a better merged PR description shows the same size of change.

## References

- [Examples](examples.md)
- [Writing the pull request description](../../../docs/source/refs/contributing.rst#writing-the-pull-request-description)
- [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md)
- Louis Timbal-Duclaux, the SPRI plan (Situation, Problème, Résolution, Information) from his work on written technical communication.
