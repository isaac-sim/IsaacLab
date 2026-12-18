# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""List the Isaac Lab pull requests waiting on the signed-in GitHub user.

Needs a logged-in GitHub CLI (``gh auth login``) and only the standard library.

Examples::

    uv run --no-project python skills/developer/review-todo/review_todo.py
    uv run --no-project python skills/developer/review-todo/review_todo.py --output ~/review-todo.md
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = "isaac-sim/IsaacLab"
# Business days allowed for a first response or re-review, by priority.
TARGET_DAYS = {0: 1, 1: 2, 2: 5}
DEFAULT_PRIORITY = 1
PRIORITY_RE = re.compile(r"^priority:(proposed:)?P([0-2])$", re.IGNORECASE)
FAILING = {"FAILURE", "ERROR"}

SEARCH = """
query($q: String!, $cursor: String) {
  search(query: $q, type: ISSUE, first: 25, after: $cursor) {
    pageInfo { hasNextPage endCursor }
    nodes { ... on PullRequest {
      number title url createdAt additions deletions reviewDecision
      author { login }
      labels(first: 20) { nodes { name } }
      reviewRequests(first: 20) { nodes { requestedReviewer { ... on User { login } } } }
      latestReviews(first: 30) { nodes { author { login __typename } state submittedAt commit { oid } } }
      latestOpinionatedReviews(first: 30) { nodes { author { login } state commit { oid } } }
      commits(last: 1) { nodes { commit { oid committedDate statusCheckRollup { state } } } }
      timelineItems(last: 30, itemTypes: [REVIEW_REQUESTED_EVENT, READY_FOR_REVIEW_EVENT]) {
        nodes {
          __typename
          ... on ReviewRequestedEvent { createdAt requestedReviewer { ... on User { login } } }
          ... on ReadyForReviewEvent { createdAt }
        }
      }
    } }
  }
}
"""


def gh(args: list[str]) -> str:
    try:
        result = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=120)
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        sys.exit(f"gh {' '.join(args[:2])} failed: {error}")
    if result.returncode:
        sys.exit(f"gh {' '.join(args[:2])} failed: {result.stderr.strip()}")
    return result.stdout


def search(query: str) -> list[dict]:
    prs, cursor = [], None
    while True:
        args = ["api", "graphql", "-f", f"query={SEARCH}", "-f", f"q=is:pr is:open draft:false repo:{REPO} {query}"]
        if cursor:
            args += ["-f", f"cursor={cursor}"]
        reply = json.loads(gh(args))
        if reply.get("errors"):
            sys.exit(f"GitHub search failed: {reply['errors'][0].get('message')}")
        found = reply["data"]["search"]
        prs += [node for node in found["nodes"] if node]
        if not found["pageInfo"]["hasNextPage"]:
            return prs
        cursor = found["pageInfo"]["endCursor"]


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def business_days(start: datetime, end: datetime) -> float:
    total, cursor = 0.0, start
    while cursor < end:
        step = min(end, (cursor + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0))
        if cursor.weekday() < 5:
            total += (step - cursor).total_seconds() / 86400
        cursor = step
    return total


def priority(pr: dict) -> int:
    # A confirmed priority:PN label wins over the review bot's priority:proposed:PN.
    found = [
        (int(bool(m.group(1))), int(m.group(2)))
        for label in pr["labels"]["nodes"]
        if (m := PRIORITY_RE.match(label["name"]))
    ]
    return min(found)[1] if found else DEFAULT_PRIORITY


def head(pr: dict) -> dict:
    nodes = pr["commits"]["nodes"]
    return nodes[0]["commit"] if nodes else {"committedDate": pr["createdAt"]}


def human_reviews(pr: dict) -> list[dict]:
    return [
        r for r in pr["latestReviews"]["nodes"] if r["submittedAt"] and (r["author"] or {}).get("__typename") == "User"
    ]


def waiting_since(pr: dict, reviewer: str | None = None) -> datetime:
    """Later of the latest review request to ``reviewer`` (anyone if None) and the PR becoming ready."""
    events = pr["timelineItems"]["nodes"]
    requested = [
        e["createdAt"]
        for e in events
        if e["__typename"] == "ReviewRequestedEvent"
        and (reviewer is None or (e.get("requestedReviewer") or {}).get("login") == reviewer)
    ]
    ready = [e["createdAt"] for e in events if e["__typename"] == "ReadyForReviewEvent"]
    return parse_time(max([max(requested, default=pr["createdAt"]), *ready]))


def entry(pr: dict, since: datetime | None, now: datetime, action: str = "") -> dict:
    prio = priority(pr)
    waited = round(business_days(since, now), 1) if since else None
    return {
        "number": pr["number"],
        "title": pr["title"],
        "url": pr["url"],
        "author": (pr["author"] or {}).get("login", "ghost"),
        "priority": prio,
        "waited": waited,
        "overdue": waited is not None and waited > TARGET_DAYS[prio],
        "size": pr["additions"] + pr["deletions"],
        "ci": (head(pr).get("statusCheckRollup") or {}).get("state"),
        "action": action,
    }


def collect(me: str, now: datetime) -> dict[str, list[dict]]:
    review = [entry(pr, waiting_since(pr, me), now) for pr in search("user-review-requested:@me")]
    seen = {e["url"] for e in review}

    rereview = []
    for pr in search("reviewed-by:@me -author:@me"):
        mine = [r for r in human_reviews(pr) if r["author"]["login"] == me]
        last = max(mine, key=lambda r: r["submittedAt"], default=None)
        opinion = {r["author"]["login"]: r["state"] for r in pr["latestOpinionatedReviews"]["nodes"] if r["author"]}
        # An approval stays GitHub's opinion even when a later comment review becomes the latest review.
        if pr["url"] in seen or not last or last["state"] == "DISMISSED" or opinion.get(me) == "APPROVED":
            continue
        if (last["commit"] or {}).get("oid") == head(pr).get("oid"):
            continue
        # A commit can be dated before the review and pushed after it, so the wait starts at the later of the two.
        pushed = max(parse_time(head(pr)["committedDate"]), parse_time(last["submittedAt"]))
        rereview.append(entry(pr, pushed, now, "new commits since your review"))

    shepherd = []
    for pr in search("assignee:@me") + search("author:@me no:assignee"):
        pending = [
            n["requestedReviewer"]["login"]
            for n in pr["reviewRequests"]["nodes"]
            if (n["requestedReviewer"] or {}).get("login") not in (None, me)
        ]
        # Each pending reviewer is late against their own request, not the PR's newest one.
        late = {login: entry(pr, waiting_since(pr, login), now) for login in pending}
        late = {login: e for login, e in late.items() if e["overdue"]}
        # Opinionated reviews keep a changes-requested review after a re-request or a later comment.
        changes = [r for r in pr["latestOpinionatedReviews"]["nodes"] if r["state"] == "CHANGES_REQUESTED"]
        fixed = changes and all((r["commit"] or {}).get("oid") != head(pr).get("oid") for r in changes)
        ask = [r["author"]["login"] for r in changes if r["author"] and r["author"]["login"] not in pending]
        item = entry(pr, None, now)
        if not pending and pr["reviewDecision"] not in ("APPROVED", "CHANGES_REQUESTED"):
            item["action"] = "request reviewers"
        elif pr["reviewDecision"] == "CHANGES_REQUESTED" and not fixed:
            item["action"] = "address review feedback"
        elif pr["reviewDecision"] == "CHANGES_REQUESTED" and ask:
            item["action"] = (
                f"new commits since changes were requested, ask {', '.join('@' + a for a in ask)} to re-review"
            )
        elif item["ci"] in FAILING:
            item["action"] = "fix failing CI"
        elif pr["reviewDecision"] == "APPROVED" and item["ci"] == "SUCCESS":
            item["action"] = "approved with passing CI, check that it merges cleanly"
        elif late:
            item = max(late.values(), key=lambda e: e["waited"])
            item["action"] = f"{', '.join('@' + login for login in late)} past the target, nudge or reassign"
        else:
            continue
        shepherd.append(item)

    for items in (review, rereview, shepherd):
        items.sort(key=lambda e: (not e["overdue"], e["priority"], -(e["waited"] or 0)))
    return {"Reviews to give": review, "Re-reviews after new commits": rereview, "PRs you shepherd": shepherd}


def line(e: dict) -> str:
    flags = [f"P{e['priority']}"]
    if e["waited"] is not None:
        flags.append(f"waiting {e['waited']:.1f} of {TARGET_DAYS[e['priority']]} business days")
    if e["overdue"]:
        flags.insert(0, "OVERDUE")
    if e["ci"] in FAILING:
        flags.append("CI failing")
    flags.append(f"{e['size']} lines")
    text = f"- [ ] [#{e['number']}]({e['url']}) {e['title']} (@{e['author']}): {', '.join(flags)}"
    return f"{text}. {e['action'][0].upper()}{e['action'][1:]}." if e["action"] else text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="Write the list to this file instead of standard output.")
    args = parser.parse_args()
    me = json.loads(gh(["api", "user"]))["login"]
    now = datetime.now(timezone.utc)
    out = [f"# Review todo for @{me}", "", f"{REPO}, generated {now:%Y-%m-%d %H:%M} UTC"]
    for title, items in collect(me, now).items():
        out += ["", f"## {title} ({len(items)})", ""]
        out += [line(e) for e in items] or ["Nothing waiting."]
    text = "\n".join(out) + "\n"
    if args.output:
        args.output.expanduser().parent.mkdir(parents=True, exist_ok=True)
        args.output.expanduser().write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
