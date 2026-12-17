# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""List the pull requests waiting on the signed-in GitHub user.

Groups open PRs into reviews to give, re-reviews after new commits, and PRs the user shepherds that need an action.
Needs a logged-in GitHub CLI (``gh auth login``) and only the standard library.

Examples::

    python3 review_todo.py
    python3 review_todo.py --repo isaac-sim/IsaacLab --include-team
    python3 review_todo.py --json
    python3 review_todo.py --output ~/review-todo.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_REPOS = ("isaac-sim/IsaacLab",)
REPOS_ENV = "REVIEW_TODO_REPOS"
# Business days allowed for a first response or re-review, by priority.
TARGET_DAYS = {0: 1, 1: 2, 2: 5}
DEFAULT_PRIORITY = 1
PRIORITY_RE = re.compile(r"(?i)(?:^|[^a-z0-9])p([0-2])(?:$|[^a-z0-9])")
FAILING = {"FAILURE", "ERROR"}
# Bot commands such as "run-ci" or "/ok-to-test" are not review work.
COMMAND_RE = re.compile(r"^\s*(/\S.*|[a-z]+(-[a-z]+)+)\s*$", re.DOTALL)

PR_FIELDS = """
number title url isDraft createdAt additions deletions reviewDecision
author { login }
repository { nameWithOwner }
labels(first: 20) { nodes { name } }
assignees(first: 10) { nodes { login } }
reviewRequests(first: 20) { nodes { requestedReviewer { ... on User { login } ... on Team { slug } } } }
latestReviews(first: 30) { nodes { author { login __typename } state submittedAt } }
comments(last: 50) { nodes { author { login __typename } createdAt bodyText } }
commits(last: 1) { nodes { commit { committedDate statusCheckRollup { state } } } }
timelineItems(last: 30, itemTypes: [REVIEW_REQUESTED_EVENT, READY_FOR_REVIEW_EVENT]) {
  nodes {
    __typename
    ... on ReviewRequestedEvent { createdAt requestedReviewer { ... on User { login } } }
    ... on ReadyForReviewEvent { createdAt }
  }
}
"""
SEARCH = (
    "query($q: String!, $cursor: String) {\n"
    "  search(query: $q, type: ISSUE, first: 25, after: $cursor) {\n"
    "    pageInfo { hasNextPage endCursor }\n"
    "    nodes { ... on PullRequest { " + PR_FIELDS + " } }\n"
    "  }\n"
    "}\n"
)


def gh(args: list[str]) -> str:
    """Run the GitHub CLI and return its standard output, retrying GitHub's transient 5xx errors."""
    attempt = 0
    while True:
        try:
            result = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=120)
        except FileNotFoundError:
            sys.exit(
                "The GitHub CLI (gh) is not installed. Install it from https://cli.github.com, then run gh auth login."
            )
        if not result.returncode:
            return result.stdout
        if attempt == 3 or not re.search(r"HTTP 50[234]", result.stderr):
            sys.exit(f"gh {' '.join(args[:2])} failed: {result.stderr.strip()}")
        time.sleep(2**attempt)
        attempt += 1


def search(query: str) -> list[dict]:
    """Return every pull request matching a GitHub search query."""
    prs, cursor = [], None
    while True:
        args = ["api", "graphql", "-f", f"query={SEARCH}", "-f", f"q={query}"]
        if cursor:
            args += ["-f", f"cursor={cursor}"]
        found = json.loads(gh(args))["data"]["search"]
        prs += [node for node in found["nodes"] if node]
        if not found["pageInfo"]["hasNextPage"]:
            return prs
        cursor = found["pageInfo"]["endCursor"]


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def business_days(start: datetime, end: datetime) -> float:
    """Weekday time between two instants, in days."""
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
        (int("proposed" in name.lower()), int(m.group(1)))
        for name in (x["name"] for x in pr["labels"]["nodes"])
        if (m := PRIORITY_RE.search(name))
    ]
    return min(found)[1] if found else DEFAULT_PRIORITY


def ci_state(pr: dict) -> str | None:
    commit = pr["commits"]["nodes"][0]["commit"] if pr["commits"]["nodes"] else {}
    return (commit.get("statusCheckRollup") or {}).get("state")


def head_time(pr: dict) -> datetime:
    nodes = pr["commits"]["nodes"]
    return parse_time(nodes[0]["commit"]["committedDate"]) if nodes else parse_time(pr["createdAt"])


def is_review_comment(comment: dict) -> bool:
    """A human comment that is not a bot command."""
    return is_human(comment) and not COMMAND_RE.match(comment.get("bodyText", ""))


def is_human(review: dict) -> bool:
    author = review["author"] or {}
    return author.get("__typename") == "User" and not author.get("login", "").endswith(("bot", "[bot]"))


def commented_after(pr: dict, when: datetime, login: str | None = None) -> bool:
    """Whether ``login`` (any human but the author if None) commented on the PR after ``when``."""
    author = (pr["author"] or {}).get("login")
    return any(
        is_review_comment(c)
        and parse_time(c["createdAt"]) > when
        and (c["author"]["login"] == login if login else c["author"]["login"] != author)
        for c in pr["comments"]["nodes"]
    )


def my_latest_review(pr: dict, me: str) -> dict | None:
    mine = [r for r in pr["latestReviews"]["nodes"] if (r["author"] or {}).get("login") == me and r["submittedAt"]]
    return max(mine, key=lambda r: r["submittedAt"]) if mine else None


def waiting_since(pr: dict, reviewer: str | None) -> datetime:
    """Latest request to ``reviewer`` (any reviewer if None), else when the PR became ready."""
    requested = [
        parse_time(e["createdAt"])
        for e in pr["timelineItems"]["nodes"]
        if e["__typename"] == "ReviewRequestedEvent"
        and (reviewer is None or (e.get("requestedReviewer") or {}).get("login") == reviewer)
    ]
    if requested:
        return max(requested)
    ready = [
        parse_time(e["createdAt"]) for e in pr["timelineItems"]["nodes"] if e["__typename"] == "ReadyForReviewEvent"
    ]
    return max(ready) if ready else parse_time(pr["createdAt"])


def entry(pr: dict, since: datetime, now: datetime, action: str) -> dict:
    prio = priority(pr)
    waited = business_days(since, now)
    return {
        "repo": pr["repository"]["nameWithOwner"],
        "number": pr["number"],
        "title": pr["title"],
        "url": pr["url"],
        "author": (pr["author"] or {}).get("login", "ghost"),
        "priority": f"P{prio}",
        "waiting_business_days": round(waited, 1),
        "target_business_days": TARGET_DAYS[prio],
        "overdue": waited > TARGET_DAYS[prio],
        "size": pr["additions"] + pr["deletions"],
        "ci": ci_state(pr),
        "action": action,
    }


def collect(repos: list[str], include_team: bool, now: datetime) -> dict:
    me = json.loads(gh(["api", "user"]))["login"]
    scope = " ".join(f"repo:{repo}" for repo in repos)
    base = f"is:pr is:open draft:false {scope}"
    seen: set[str] = set()
    todo: dict = {"user": me, "repos": repos, "generated_at": now.isoformat(timespec="seconds")}

    review = []
    for pr in search(f"{base} user-review-requested:@me"):
        if pr["url"] in seen:
            continue
        last = my_latest_review(pr, me)
        requested = any((n["requestedReviewer"] or {}).get("login") == me for n in pr["reviewRequests"]["nodes"])
        if requested or last is None or parse_time(last["submittedAt"]) < head_time(pr):
            seen.add(pr["url"])
            since = waiting_since(pr, me)
            item = entry(pr, since, now, "review")
            if commented_after(pr, since, me):
                # A comment is a first response; only a submitted review clears the request.
                item["overdue"] = False
                item["action"] = "you commented, submit a review to clear the request"
            review.append(item)
    todo["review"] = review

    rereview = []
    for pr in search(f"{base} reviewed-by:@me -author:@me"):
        last = my_latest_review(pr, me)
        if pr["url"] in seen or last is None or last["state"] == "APPROVED":
            continue
        if head_time(pr) > parse_time(last["submittedAt"]) and not commented_after(pr, head_time(pr), me):
            seen.add(pr["url"])
            rereview.append(
                entry(
                    pr, head_time(pr), now, f"new commits since your {last['state'].lower().replace('_', ' ')} review"
                )
            )
    todo["rereview"] = rereview

    mine, shepherded = [], set()
    for pr in search(f"{base} assignee:@me") + search(f"{base} author:@me no:assignee"):
        if pr["url"] in shepherded:
            continue
        shepherded.add(pr["url"])
        author = (pr["author"] or {}).get("login")
        others = [n for n in pr["reviewRequests"]["nodes"] if (n["requestedReviewer"] or {}).get("login") != me]
        has_reviewers = others or any(
            is_human(r) and r["author"]["login"] != author for r in pr["latestReviews"]["nodes"]
        )
        since = waiting_since(pr, None)
        item = entry(pr, since, now, "")
        reviewed_since = commented_after(pr, since) or any(
            is_human(r) and r["submittedAt"] and parse_time(r["submittedAt"]) >= since
            for r in pr["latestReviews"]["nodes"]
        )
        if not has_reviewers:
            item["action"] = "request reviewers"
        elif pr["reviewDecision"] == "CHANGES_REQUESTED":
            item["action"] = "address review feedback"
        elif ci_state(pr) in FAILING:
            item["action"] = "fix failing CI"
        elif pr["reviewDecision"] == "APPROVED":
            item["action"] = "approved, ready to merge"
        elif item["overdue"] and not reviewed_since:
            item["action"] = "reviewers are past the target, nudge or reassign them"
        else:
            continue
        mine.append(item)
    todo["mine"] = mine

    team = []
    if include_team:
        for pr in search(f"{base} review-requested:@me -user-review-requested:@me"):
            if pr["url"] not in seen:
                team.append(entry(pr, waiting_since(pr, me), now, "team request, no reviewer assigned"))
    todo["team"] = team
    for key in ("review", "rereview", "team"):
        todo[key].sort(key=lambda e: (not e["overdue"], e["priority"], -e["waiting_business_days"]))
    return todo


def line(e: dict, multi_repo: bool, show_wait: bool = True) -> str:
    ref = f"{e['repo']}#{e['number']}" if multi_repo else f"#{e['number']}"
    flags = [e["priority"]]
    if show_wait:
        flags.append(f"waiting {e['waiting_business_days']:.1f} of {e['target_business_days']} business days")
        if e["overdue"]:
            flags.insert(0, "OVERDUE")
    if e["ci"] in FAILING:
        flags.append("CI failing")
    flags.append(f"{e['size']} lines")
    text = f"- [ ] [{ref}]({e['url']}) {e['title']} (@{e['author']}): {', '.join(flags)}"
    return text if e["action"] == "review" else f"{text}. {e['action'].capitalize()}."


def markdown(todo: dict) -> str:
    multi = len(todo["repos"]) > 1
    sections = [
        ("Reviews to give", todo["review"], True),
        ("Re-reviews after new commits", todo["rereview"], True),
        ("PRs you shepherd that need you", todo["mine"], False),
        ("Team requests with no reviewer yet", todo["team"], True),
    ]
    out = [f"# Review todo for @{todo['user']}", "", f"{', '.join(todo['repos'])}, generated {todo['generated_at']}"]
    for title, items, show_wait in sections:
        if not items and title.startswith("Team"):
            continue
        out += ["", f"## {title} ({len(items)})", ""]
        out += [line(e, multi, show_wait) for e in items] or ["Nothing waiting."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="List the pull requests waiting on you.")
    parser.add_argument(
        "--repo", action="append", help=f"owner/name to scan; repeatable. Default: ${REPOS_ENV} or {DEFAULT_REPOS[0]}."
    )
    parser.add_argument("--include-team", action="store_true", help="Also list PRs requested from your teams only.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a markdown checklist.")
    parser.add_argument("--output", type=Path, help="Write the result to this file instead of standard output.")
    args = parser.parse_args(argv)
    repos = (
        args.repo or [r for r in os.environ.get(REPOS_ENV, "").replace(",", " ").split() if r] or list(DEFAULT_REPOS)
    )
    todo = collect(repos, args.include_team, datetime.now(timezone.utc))
    text = json.dumps(todo, indent=2) + "\n" if args.json else markdown(todo)
    if args.output:
        args.output.expanduser().write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
