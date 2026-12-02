---
name: isaaclab-writing-with-spri
description: Structures written communication with the SPRI method (Situation, Problem, Resolution, Information). Use when writing anything another person or team will read to understand a problem or act on it, such as an issue, a PR description, a design note, a status update, or a message asking another team for a decision, or when asked for a write-up someone can follow in 30 seconds.
audience: developer
status: experimental
owners:
  - isaaclab-maintainers
---

# Writing with SPRI

## When To Use

Use this skill for any text written for a reader who has to understand a problem or act on it: issues, PR descriptions, design notes, review summaries, status updates, and requests to other teams (Isaac Sim, Newton, Warp).

For filing an issue, use `isaaclab-opening-issues`, which applies this skill. For replying to an existing issue before closing it, use `isaaclab-auditing-an-issue`.

## Core Principle

SPRI is Louis Timbal-Duclaux's writing method (Situation, Problème, Résolution, Information). It orders a message the way a reader thinks: what we agree on, what is wrong, what to do about it, then the details. A busy reader gets the whole point from the first four sentences and reads on only for what they need. The problem and its answer come before any history, evidence, or detail.

## Workflow

1. Name the reader and what you need from them: a decision, a fix, a review, or only awareness.
2. Collect the source facts. Every fact, number, date, and name in the text comes from them. When a part has nothing to stand on (no deadline, no owner, no cost), write that it is missing or ask the user; do not fill it.
3. Write the four parts in order:

   | Part | What it is | Test |
   | --- | --- | --- |
   | **Situation** | Facts the reader already knows or accepts at once, just enough for the problem to make sense. | The reader nods. Nothing they could dispute, no jargon they would need defined. |
   | **Problem** | What changed, broke, or is missing, and why it matters to this reader: the stake, the cost of doing nothing, the deadline. | The reader now wants the answer. It is their problem, not only ours. |
   | **Resolution** | The answer to that problem: the fix, the proposal, the decision. | One or two sentences the reader could repeat to someone else. |
   | **Information** | What the reader needs to act on or trust the Resolution: the ask (who does what, by when), evidence, options and trade-offs, cost, references. | Every item serves the Resolution or the ask. The rest is cut or linked. |

   The ask always appears in the opening, inside Resolution or right after it, even if Information details it again.
4. Pick the shape by length:
   - **Short message** (comment, chat, email, status update): four short paragraphs or sentences, S then P then R then I, no headings. The first sentence is the Situation. When the reader needs the point before opening the message, put the Resolution or the ask in the subject line.
   - **Document** (issue, PR description, design note): a title that states the Resolution or the ask; an opening called "In 30 seconds" with one bullet for each of S, P, R, I, each a single plain sentence of about 20 words, with no code names, numbers, or parentheses unless the reader cannot follow without them; then one section per part, each opening with its own two-to-four-sentence SPRI before its details. Name sections by what they carry ("Why the reset drifts", "What we need from you") rather than by the bare labels. Long evidence (tables, logs, measurements) goes in Information or behind a link.
5. When a template applies (the [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md), an issue template), keep its fields and put the 30-second SPRI in its summary or description field.

See [examples](examples.md) for a short message and the opening of an issue written from the same notes.

## Validation

Before sending, check:

- Read only the first four sentences, or the "In 30 seconds" block. They state the situation, the problem, the answer, and the ask.
- Each "In 30 seconds" bullet is one sentence a reader takes in at a glance. Detail that makes a bullet long moves to the sections below.
- The first sentence is something the reader already accepts, not a headline of the problem and not the start of a chronology.
- The Problem says what it costs the reader or their users.
- Every number, date, owner, and `file:line` traces to the source facts or to a check you ran.
- Each document section opens with its own short SPRI rather than a bare list of facts.

Common mistakes:

| Mistake | Fix |
| --- | --- |
| Opening with what happened, in order | Start from the shared Situation; history goes in Information, if at all. |
| Situation uses internal names or a claim the reader could debate | Rewrite it in the reader's terms; move anything debatable to Problem. |
| Resolution hedged or split across paragraphs | One direct answer; open questions go in Information. |
| A 30-second opening packed with names, figures, and clauses | One plain sentence per part; the details go in the sections. |
| The ask only at the end | Put it in the opening, then detail it in Information. |
| A made-up deadline, owner, or figure so the opening looks complete | State that it is missing, or ask the user. |

## Maintenance

This skill has no code dependency. Review it when `.github/PULL_REQUEST_TEMPLATE.md`, the issue templates in `.github/ISSUE_TEMPLATE/`, or the contribution guide in `docs/source/refs/contributing.rst` change the structure they require.

## References

- [Examples](examples.md)
- [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md)
- Louis Timbal-Duclaux, the SPRI plan (Situation, Problème, Résolution, Information) from his work on written technical communication.
