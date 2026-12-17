# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build a static review dashboard for one repository: who shepherds, reviews and waits on what.

Collects open pull requests and recent review activity from the GitHub GraphQL API, then writes a single
self-contained HTML page with the data embedded, so the page can be hosted anywhere or opened locally.
Needs only the Python standard library and a token: GH_TOKEN or GITHUB_TOKEN, else the GitHub CLI's login.

Examples::

    python3 .github/scripts/review_dashboard.py --output review-dashboard.html
    python3 .github/scripts/review_dashboard.py --json --output review-dashboard.json
"""

from __future__ import annotations

import argparse
import functools
import html
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_REPO = "isaac-sim/IsaacLab"
GRAPHQL_URL = "https://api.github.com/graphql"
DEFAULT_ALLOWLIST = Path(__file__).resolve().parent.parent / "review-shepherds.txt"
DEFAULT_CORE = Path(__file__).resolve().parent.parent / "review-core-team.txt"
# Business days allowed for a first response or re-review, by priority.
TARGET_DAYS = {0: 1, 1: 2, 2: 5}
DEFAULT_PRIORITY = 1
PRIORITY_RE = re.compile(r"(?i)(?:^|[^a-z0-9])p([0-2])(?:$|[^a-z0-9])")
ACTIVITY_DAYS = 14
LATENCY_DAYS = 30
TREND_DAYS = 60
FAILING = {"FAILURE", "ERROR"}
# Bot commands such as "run-ci" or "/ok-to-test" are not review work.
COMMAND_RE = re.compile(r"^\s*(/\S.*|[a-z]+(-[a-z]+)+)\s*$", re.DOTALL)

OPEN_FIELDS = """
number title url isDraft createdAt updatedAt additions deletions reviewDecision authorAssociation
author { login __typename }
labels(first: 20) { nodes { name } }
assignees(first: 10) { nodes { login } }
reviewRequests(first: 20) { nodes { requestedReviewer { __typename ... on User { login } ... on Team { slug } } } }
latestReviews(first: 30) { nodes { author { login __typename } state submittedAt } }
comments(last: 50) { nodes { author { login __typename } createdAt bodyText } }
commits(last: 1) { nodes { commit { committedDate statusCheckRollup { state } } } }
timelineItems(last: 40, itemTypes: [REVIEW_REQUESTED_EVENT, READY_FOR_REVIEW_EVENT]) {
  nodes {
    __typename
    ... on ReviewRequestedEvent { createdAt requestedReviewer { ... on User { login } } }
    ... on ReadyForReviewEvent { createdAt }
  }
}
"""
ISSUE_FIELDS = """
number url title state createdAt closedAt milestone { title dueOn } author { login __typename }
labels(first: 10) { nodes { name } }
assignees { totalCount } comments(first: 20) { nodes { author { login __typename } createdAt bodyText } }
"""
ACTIVITY_FIELDS = """
number url createdAt mergedAt closedAt isDraft author { login __typename }
reviews(first: 60) { nodes { author { login __typename } state submittedAt } }
comments(last: 100) { nodes { author { login __typename } createdAt bodyText } }
timelineItems(first: 5, itemTypes: [READY_FOR_REVIEW_EVENT]) { nodes { ... on ReadyForReviewEvent { createdAt } } }
"""


def list_query(kind: str, fields: str, states: str, page: int) -> str:
    return (
        "query($owner: String!, $name: String!, $cursor: String) {\n"
        "  repository(owner: $owner, name: $name) {\n"
        f"    {kind}(states: [{states}], first: {page}, after: $cursor,"
        " orderBy: {field: UPDATED_AT, direction: DESC}) {\n"
        "      pageInfo { hasNextPage endCursor }\n"
        "      nodes { updatedAt " + fields + " }\n"
        "    }\n"
        "  }\n"
        "}\n"
    )


@functools.cache
def token() -> str:
    """A GitHub token from GH_TOKEN or GITHUB_TOKEN, else from a logged-in GitHub CLI."""
    found = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if found:
        return found
    try:
        return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        sys.exit("Set GH_TOKEN to a GitHub token, or install the GitHub CLI and run gh auth login.")


def graphql(document: str, variables: dict, partial: bool = False) -> dict:
    """Run one GraphQL query against GitHub, retrying its transient 5xx errors.

    With ``partial``, errors such as an unknown login in a batch return what did resolve instead of exiting.
    """
    body = json.dumps({"query": document, "variables": variables}).encode()
    headers = {
        "Authorization": f"bearer {token()}",
        "Content-Type": "application/json",
        "User-Agent": "review-dashboard",
    }
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(GRAPHQL_URL, body, headers), timeout=180) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            if attempt == 4 or error.code not in (502, 503, 504):
                sys.exit(f"GitHub GraphQL request failed: HTTP {error.code} {error.read().decode(errors='replace')}")
            time.sleep(2**attempt)
            continue
        if result.get("errors") and not (partial and result.get("data")):
            sys.exit(f"GitHub GraphQL errors: {result['errors']}")
        return result["data"]
    raise AssertionError("unreachable")


def pull_requests(
    repo: str, fields: str, states: str, since: datetime | None = None, page: int = 25, kind: str = "pullRequests"
) -> list[dict]:
    """Pull requests (or issues, with ``kind="issues"``), most recently updated first, stopping at ``since`` if given.

    Lists the repository directly rather than searching: an enterprise can filter fine-grained tokens out of
    search results while still letting them read the repository.
    """
    owner, name = repo.split("/")
    prs, cursor, document = [], None, list_query(kind, fields, states, page)
    while True:
        found = graphql(document, {"owner": owner, "name": name, "cursor": cursor})["repository"]
        if found is None:
            sys.exit(f"The token cannot see {repo}.")
        for node in found[kind]["nodes"]:
            if since and parse_time(node["updatedAt"]) < since:
                return prs
            prs.append(node)
        if not found[kind]["pageInfo"]["hasNextPage"]:
            return prs
        cursor = found[kind]["pageInfo"]["endCursor"]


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


def is_review_comment(comment: dict) -> bool:
    """A human comment that is not a bot command."""
    return is_human(comment["author"]) and not COMMAND_RE.match(comment.get("bodyText", ""))


def is_human(actor: dict | None) -> bool:
    actor = actor or {}
    return actor.get("__typename") == "User" and not actor.get("login", "").endswith(("bot", "[bot]"))


def label_priorities(item: dict) -> tuple[int | None, int | None]:
    """The confirmed priority:PN and the review bot's priority:proposed:PN of a PR or issue, each None if absent."""
    confirmed, proposed = [], []
    for name in (x["name"] for x in item["labels"]["nodes"]):
        if m := PRIORITY_RE.search(name):
            (proposed if "proposed" in name.lower() else confirmed).append(int(m.group(1)))
    return min(confirmed, default=None), min(proposed, default=None)


def priority(item: dict) -> int:
    """A confirmed priority label wins over a proposed one; neither means the default."""
    confirmed, proposed = label_priorities(item)
    return confirmed if confirmed is not None else proposed if proposed is not None else DEFAULT_PRIORITY


def load_allowlist(path: Path) -> set[str]:
    if not path.exists():
        return set()
    lines = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {line.lower() for line in lines if line}


def ready_time(pr: dict) -> datetime:
    ready = [
        parse_time(e["createdAt"]) for e in pr["timelineItems"]["nodes"] if e["__typename"] == "ReadyForReviewEvent"
    ]
    return max(ready) if ready else parse_time(pr["createdAt"])


def open_pr_record(pr: dict, now: datetime, internal: set[str]) -> dict:
    """Flatten one open PR into the fields the dashboard shows."""
    author = (pr["author"] or {}).get("login", "ghost")
    prio = priority(pr)
    confirmed, proposed = label_priorities(pr)
    head = pr["commits"]["nodes"][0]["commit"] if pr["commits"]["nodes"] else {}
    head_at = parse_time(head["committedDate"]) if head else parse_time(pr["createdAt"])
    human_reviews = [r for r in pr["latestReviews"]["nodes"] if is_human(r["author"]) and r["submittedAt"]]
    requested_at: dict[str, datetime] = {}
    for event in pr["timelineItems"]["nodes"]:
        login = (event.get("requestedReviewer") or {}).get("login")
        if event["__typename"] == "ReviewRequestedEvent" and login:
            requested_at[login] = max(
                requested_at.get(login, parse_time(event["createdAt"])), parse_time(event["createdAt"])
            )
    commented_at: dict[str, datetime] = {}
    for comment in pr["comments"]["nodes"]:
        if is_review_comment(comment):
            login, at = comment["author"]["login"], parse_time(comment["createdAt"])
            commented_at[login] = max(commented_at.get(login, at), at)
    ready_at = ready_time(pr)
    waits = []
    for node in pr["reviewRequests"]["nodes"]:
        reviewer = node["requestedReviewer"] or {}
        if reviewer.get("__typename") != "User":
            continue
        since = requested_at.get(reviewer["login"], ready_at)
        waited = business_days(since, now)
        # A comment after the request is a first response, even before a formal review.
        commented = commented_at.get(reviewer["login"], since) > since
        waits.append(
            {
                "reviewer": reviewer["login"],
                "since": since.isoformat(),
                "waiting": round(waited, 1),
                "commented": commented,
                "overdue": not pr["isDraft"] and not commented and waited > TARGET_DAYS[prio],
            }
        )
    rereviews = []
    for review in human_reviews:
        login = review["author"]["login"]
        if (
            review["state"] in {"CHANGES_REQUESTED", "COMMENTED"}
            and login != author
            and head_at > parse_time(review["submittedAt"])
        ):
            if login not in {w["reviewer"] for w in waits} and commented_at.get(login, head_at) <= head_at:
                waited = business_days(head_at, now)
                rereviews.append(
                    {"reviewer": login, "waiting": round(waited, 1), "overdue": waited > TARGET_DAYS[prio]}
                )
    others = [r for r in human_reviews if r["author"]["login"] != author]
    changes_at = [parse_time(r["submittedAt"]) for r in others if r["state"] == "CHANGES_REQUESTED"]
    waiting_reason = None
    if not pr["isDraft"] and pr["reviewDecision"] != "APPROVED":
        if not others:
            waiting_reason = "no review yet"
        elif pr["reviewDecision"] == "CHANGES_REQUESTED":
            # Changes requested: the reviewer's turn only once the author pushed again.
            if changes_at and head_at > max(changes_at):
                waiting_reason = "new commits since changes were requested"
        else:
            waiting_reason = "awaiting approval"
    waiting_since = max([ready_at, head_at, *requested_at.values()])
    return {
        "number": pr["number"],
        "title": pr["title"],
        "url": pr["url"],
        "author": author,
        "internal": author.lower() in internal
        if internal
        else pr["authorAssociation"] in {"MEMBER", "OWNER", "COLLABORATOR"},
        "draft": pr["isDraft"],
        "age_days": round(business_days(ready_at, now), 1),
        "updated": pr["updatedAt"],
        "priority": f"P{prio}",
        "priority_set": confirmed is not None,
        "proposed": None if proposed is None else f"P{proposed}",
        "target": TARGET_DAYS[prio],
        "size": pr["additions"] + pr["deletions"],
        "ci": (head.get("statusCheckRollup") or {}).get("state"),
        "decision": pr["reviewDecision"],
        "shepherds": [a["login"] for a in pr["assignees"]["nodes"]],
        "requested": waits,
        "team_requests": [
            (n["requestedReviewer"] or {}).get("slug")
            for n in pr["reviewRequests"]["nodes"]
            if (n["requestedReviewer"] or {}).get("__typename") == "Team"
        ],
        "rereviews": rereviews,
        "reviewers_done": sorted({r["author"]["login"] for r in human_reviews if r["author"]["login"] != author}),
        "commenters": sorted(set(commented_at) - {author}),
        "never_reviewed": not any(r["author"]["login"] != author for r in human_reviews),
        "never_responded": not any(r["author"]["login"] != author for r in human_reviews)
        and not set(commented_at) - {author},
        "waiting_reason": waiting_reason,
        "waiting_days": round(business_days(waiting_since, now), 1),
    }


def review_events(prs: list[dict]):
    """Yield (kind, login, time) for human reviews and comments on PRs the person did not author.

    Each person counts once per PR and day for each kind, so a thread of replies is one unit of work.
    """
    for pr in prs:
        author = (pr["author"] or {}).get("login")
        for kind, items, stamp in (
            ("reviews", pr["reviews"]["nodes"], "submittedAt"),
            ("comments", pr["comments"]["nodes"], "createdAt"),
        ):
            seen = set()
            for item in items:
                counted = is_review_comment(item) if kind == "comments" else is_human(item["author"])
                if not counted or not item[stamp] or item["author"]["login"] == author:
                    continue
                at = parse_time(item[stamp])
                key = (item["author"]["login"], at.date())
                if key not in seen:
                    seen.add(key)
                    yield kind, key[0], at


def activity(prs: list[dict], since: datetime) -> dict[str, dict[str, int]]:
    """Reviews and comments since a date, per person."""
    counts: dict[str, dict[str, int]] = {}
    for kind, login, at in review_events(prs):
        if at >= since:
            counts.setdefault(login, {"reviews": 0, "comments": 0})[kind] += 1
    return counts


def daily(prs: list[dict], now: datetime, days: int) -> list[dict]:
    """Reviews, comments, and human PRs opened, merged and closed unmerged per day (UTC) over the last ``days`` days."""
    first = (now - timedelta(days=days - 1)).date()
    series = {
        first + timedelta(days=i): {"reviews": 0, "comments": 0, "opened": 0, "merged": 0, "closed": 0}
        for i in range(days)
    }
    for kind, _, at in review_events(prs):
        if at.date() in series:
            series[at.date()][kind] += 1
    for pr in prs:
        if not is_human(pr["author"]):
            continue
        opened = parse_time(pr["createdAt"]).date()
        if opened in series:
            series[opened]["opened"] += 1
        if pr.get("mergedAt"):
            merged = parse_time(pr["mergedAt"]).date()
            if merged in series:
                series[merged]["merged"] += 1
        elif pr.get("closedAt"):
            closed = parse_time(pr["closedAt"]).date()
            if closed in series:
                series[closed]["closed"] += 1
    return [{"date": day.isoformat(), **counts} for day, counts in series.items()]


def first_review_hours(prs: list[dict], since: datetime) -> list[float]:
    """Hours from ready to first human review for non-draft PRs that became ready after a date."""
    hours = []
    for pr in prs:
        author = (pr["author"] or {}).get("login")
        if pr["isDraft"] or not is_human(pr["author"]):
            continue
        ready = [parse_time(e["createdAt"]) for e in pr["timelineItems"]["nodes"] if e.get("createdAt")]
        start = min(ready) if ready else parse_time(pr["createdAt"])
        if start < since:
            continue
        times = [
            parse_time(r["submittedAt"])
            for r in pr["reviews"]["nodes"]
            if is_human(r["author"]) and r["submittedAt"] and r["author"]["login"] != author
        ]
        if times:
            hours.append(max(0.0, (min(times) - start).total_seconds() / 3600))
    return hours


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(fraction * len(ordered)))], 1)


def issue_open_on(issue: dict, end: datetime) -> bool:
    """Whether an issue was open at ``end``; a reopened issue counts as open since it was created."""
    if parse_time(issue["createdAt"]) >= end:
        return False
    return issue["state"] == "OPEN" or not issue["closedAt"] or parse_time(issue["closedAt"]) >= end


def responded(issue: dict) -> bool:
    """Someone other than the author has commented."""
    author = (issue["author"] or {}).get("login")
    return any(is_review_comment(c) and c["author"]["login"] != author for c in issue["comments"]["nodes"])


def issue_summary(open_issues: list[dict], issues: list[dict], now: datetime, days: int) -> dict:
    """Open issue counts today, and issues opened and closed per day (UTC) over the last ``days`` days."""
    first = (now - timedelta(days=days - 1)).date()
    series = {first + timedelta(days=i): {"opened": 0, "closed": 0} for i in range(days)}
    for issue in issues:
        opened = parse_time(issue["createdAt"]).date()
        if opened in series:
            series[opened]["opened"] += 1
        if issue["state"] == "CLOSED" and issue["closedAt"]:
            closed = parse_time(issue["closedAt"]).date()
            if closed in series:
                series[closed]["closed"] += 1
    return {
        "open": len(open_issues),
        "no_response": sum(not responded(i) for i in open_issues),
        "unlabeled": sum(not i["labels"]["nodes"] for i in open_issues),
        "unassigned": sum(not i["assignees"]["totalCount"] for i in open_issues),
        "daily": [{"date": day.isoformat(), **counts} for day, counts in series.items()],
    }


def issue_record(issue: dict) -> dict:
    """Flatten one open issue into what the Triage tab shows."""
    confirmed, proposed = label_priorities(issue)
    return {
        "number": issue["number"],
        "title": issue["title"],
        "url": issue["url"],
        "author": (issue["author"] or {}).get("login", "ghost"),
        "created": issue["createdAt"],
        "labels": [x["name"] for x in issue["labels"]["nodes"] if not PRIORITY_RE.search(x["name"])],
        "priority": None if confirmed is None else f"P{confirmed}",
        "proposed": None if proposed is None else f"P{proposed}",
        "milestone": (issue["milestone"] or {}).get("title"),
        "due": (issue["milestone"] or {}).get("dueOn"),
        "assignees": issue["assignees"]["totalCount"],
        "responded": responded(issue),
    }


def planning(repo: str) -> dict:
    """Open milestones (delivery targets) and which priority labels exist, for the Triage tab's commands."""
    owner, name = repo.split("/")
    found = graphql(
        "query($owner: String!, $name: String!) { repository(owner: $owner, name: $name) {"
        " milestones(states: OPEN, first: 50, orderBy: {field: DUE_DATE, direction: ASC}) { nodes { title dueOn } }"
        ' labels(first: 20, query: "priority") { nodes { name } } } }',
        {"owner": owner, "name": name},
    )["repository"]
    return {
        "milestones": [{"title": m["title"], "due": m["dueOn"]} for m in found["milestones"]["nodes"]],
        "priority_labels": sorted(x["name"] for x in found["labels"]["nodes"]),
    }


def fill_issue_history(history: list[dict], issues: list[dict]) -> None:
    """Add open-issue counts to history rows that lack them, rebuilt from issue timestamps."""
    for row in history:
        if "issues_open" not in row:
            day = datetime.fromisoformat(row["date"]).replace(tzinfo=timezone.utc) + timedelta(days=1)
            row["issues_open"] = sum(issue_open_on(i, day) for i in issues)


def snapshot(records: list[dict], now: datetime) -> dict:
    """Today's queue counts and per-person pending reviews, as the page computes them."""
    ready = [r for r in records if not r["draft"]]
    people: dict[str, list[int]] = {}
    for r in ready:
        for wait in r["requested"] + r["rereviews"]:
            counts = people.setdefault(wait["reviewer"], [0, 0])
            counts[0] += 1
            counts[1] += bool(wait["overdue"])
    return {
        "date": now.date().isoformat(),
        "open": len(records),
        "ready": len(ready),
        "waiting": sum(bool(r["waiting_reason"]) for r in ready),
        "unreviewed": sum(r["waiting_reason"] == "no review yet" for r in ready),
        "late": sum(any(w["overdue"] for w in r["requested"] + r["rereviews"]) for r in ready),
        "noshepherd": sum(not r["shepherds"] for r in ready),
        "people": people,
    }


def backfill(prs: list[dict], now: datetime, days: int) -> list[dict]:
    """Approximate open, ready and never-reviewed PR counts for past days, rebuilt from PR timestamps.

    Draft state is inferred from ready-for-review events, so the counts are close but not exact.
    """
    rows = []
    for back in range(days, 0, -1):
        day = (now - timedelta(days=back)).date()
        end = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(days=1)
        row = {"date": day.isoformat(), "approx": True, "open": 0, "ready": 0, "unreviewed": 0}
        for pr in prs:
            closed = pr.get("closedAt") or pr.get("mergedAt")
            if parse_time(pr["createdAt"]) >= end or (closed and parse_time(closed) < end):
                continue
            row["open"] += 1
            ready_at = [parse_time(n["createdAt"]) for n in pr["timelineItems"]["nodes"] if is_ready_event(n)]
            if all(t >= end for t in ready_at) if ready_at else pr["isDraft"]:
                continue
            row["ready"] += 1
            author = (pr["author"] or {}).get("login")
            reviews = (pr.get("reviews") or pr.get("latestReviews"))["nodes"]
            if not any(
                is_human(r["author"])
                and r["author"]["login"] != author
                and r["submittedAt"]
                and parse_time(r["submittedAt"]) < end
                for r in reviews
            ):
                row["unreviewed"] += 1
        rows.append(row)
    return rows


def is_ready_event(node: dict) -> bool:
    return node.get("__typename", "ReadyForReviewEvent") == "ReadyForReviewEvent" and "createdAt" in node


def load_sso_map(source: str | None) -> dict[str, str]:
    """GitHub login (lowercase) to NVIDIA alias, from the SSO mapping's index.json; empty if unset or unreadable.

    The mapping only helps: when it cannot be read, the dashboard falls back to the allowlist alone.
    """
    if not source:
        return {}
    try:
        if source.startswith(("http://", "https://")):
            with urllib.request.urlopen(source, timeout=60) as response:
                raw = json.load(response)
        else:
            raw = json.loads(Path(source).read_text(encoding="utf-8"))
        return {login.lower(): user["sso_id"].split("@")[0] for login, user in raw["users"].items()}
    except (OSError, ValueError, KeyError) as error:
        print(f"Could not read the SSO map at {source} ({error}); using the allowlist alone.")
        return {}


def profile_names(logins: list[str], batch: int = 50) -> dict[str, str]:
    """Full names from GitHub profiles, where people set one."""
    names = {}
    for start in range(0, len(logins), batch):
        chunk = logins[start : start + batch]
        fields = " ".join(f"u{i}: user(login: {json.dumps(login)}) {{ login name }}" for i, login in enumerate(chunk))
        found = graphql(f"query {{ {fields} }}", {}, partial=True)
        names.update({u["login"]: u["name"] for u in found.values() if u and u.get("name")})
    return names


def people_in(data: dict) -> set[str]:
    """Every login the page shows: authors, shepherds, reviewers, commenters and active reviewers."""
    logins = set(data["activity"])
    for pr in data["prs"]:
        logins |= {pr["author"], *pr["shepherds"], *pr["reviewers_done"], *pr["commenters"]}
        logins |= {w["reviewer"] for w in pr["requested"] + pr["rereviews"]}
    for row in data["history"]:
        logins |= set(row.get("people", {}))
    return logins


def load_history(source: str | None) -> list[dict]:
    """Earlier daily snapshots from a file or URL; a missing file or a 404 starts a new history.

    A URL request sends CI_JOB_TOKEN as JOB-TOKEN when it is set, so a GitLab job can read its previous artifacts.
    """
    if not source:
        return []
    if not source.startswith(("http://", "https://")):
        path = Path(source)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    headers = {"JOB-TOKEN": os.environ["CI_JOB_TOKEN"]} if os.environ.get("CI_JOB_TOKEN") else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(source, headers=headers), timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            print(f"No history at {source}; starting a new one.")
            return []
        sys.exit(f"Could not read the history at {source}: HTTP {error.code}. Not overwriting it.")


def collect(
    repo: str, allowlist: Path, core: Path, now: datetime, history: list[dict] | None = None, sso: dict | None = None
) -> dict:
    """Collect everything the page shows. Internal authors are those on the allowlist or in the SSO map."""
    listed = load_allowlist(allowlist)
    sso = sso or {}
    internal = listed | set(sso)
    open_prs = [p for p in pull_requests(repo, OPEN_FIELDS, "OPEN") if is_human(p["author"])]
    records = [open_pr_record(pr, now, internal) for pr in open_prs]
    since = now - timedelta(days=max(TREND_DAYS, ACTIVITY_DAYS, LATENCY_DAYS))
    # A PR updated while the pages are read can come back twice; keep one copy.
    recent = list(
        {pr["url"]: pr for pr in pull_requests(repo, ACTIVITY_FIELDS, "OPEN, CLOSED, MERGED", since)}.values()
    )
    latency = first_review_hours(recent, now - timedelta(days=LATENCY_DAYS))
    open_issues = pull_requests(repo, ISSUE_FIELDS, "OPEN", kind="issues", page=50)
    issues = list(
        {i["url"]: i for i in open_issues + pull_requests(repo, ISSUE_FIELDS, "CLOSED", since, 50, "issues")}.values()
    )
    issue_stats = issue_summary(open_issues, issues, now, TREND_DAYS)
    today = snapshot(records, now)
    today |= {"issues_open": issue_stats["open"], "issues_no_response": issue_stats["no_response"]}
    # Rows with no open PRs come from a run that could not read the repository; rebuild over them.
    history = [h for h in history or [] if h.get("open")]
    if not history:
        by_url = {pr["url"]: pr for pr in open_prs} | {pr["url"]: pr for pr in recent if is_human(pr["author"])}
        history = backfill(list(by_url.values()), now, TREND_DAYS)
    history = sorted([h for h in history if h["date"] != today["date"]] + [today], key=lambda h: h["date"])
    fill_issue_history(history, issues)
    data = {
        "repo": repo,
        "generated_at": now.isoformat(timespec="seconds"),
        "targets": {f"P{k}": v for k, v in TARGET_DAYS.items()},
        "internal": sorted(listed),
        "core": sorted(load_allowlist(core)),
        "prs": records,
        "activity_days": ACTIVITY_DAYS,
        "activity": activity(recent, now - timedelta(days=ACTIVITY_DAYS)),
        "daily": daily(recent, now, TREND_DAYS),
        "latency": {
            "days": LATENCY_DAYS,
            "count": len(latency),
            "median_hours": round(statistics.median(latency), 1) if latency else None,
            "p90_hours": percentile(latency, 0.9),
        },
        "history": history,
        "issues": issue_stats,
        "open_issues": [issue_record(i) for i in open_issues],
        "planning": planning(repo),
    }
    # Hover labels: GitHub profile name and NVIDIA alias, only for people the page shows.
    shown = sorted(people_in(data))
    names = profile_names(shown)
    data["who"] = {
        login: [names.get(login, ""), sso.get(login.lower(), "")]
        for login in shown
        if names.get(login) or login.lower() in sso
    }
    return data


def render(data: dict) -> str:
    template = (Path(__file__).resolve().parent / "review_dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    title = f"{data.get('name') or data['repo'].split('/')[1]} reviews"
    return template.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the static review dashboard.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"owner/name to scan (default {DEFAULT_REPO}).")
    parser.add_argument(
        "--allowlist", type=Path, default=DEFAULT_ALLOWLIST, help="Internal authors, one login per line."
    )
    parser.add_argument("--core", type=Path, default=DEFAULT_CORE, help="Core reviewers, one login per line.")
    parser.add_argument("--name", help="Project name for the page title (default: the repository name).")
    parser.add_argument("--json", action="store_true", help="Write the collected data as JSON instead of HTML.")
    parser.add_argument("--from-json", type=Path, help="Render previously collected JSON instead of querying GitHub.")
    parser.add_argument("--output", type=Path, required=True, help="File to write.")
    parser.add_argument(
        "--history", type=Path, help="Daily snapshots file: read if it exists, then rewritten with today's row."
    )
    parser.add_argument("--history-from", help="Read earlier snapshots from this file or URL instead of --history.")
    parser.add_argument(
        "--sso-map",
        help="GitHub-to-SSO mapping (index.json, file or URL): its users count as internal and get an alias on hover.",
    )
    args = parser.parse_args(argv)
    if args.from_json:
        data = json.loads(args.from_json.read_text(encoding="utf-8"))
    else:
        history = load_history(args.history_from or (str(args.history) if args.history else None))
        sso = load_sso_map(args.sso_map)
        data = collect(args.repo, args.allowlist, args.core, datetime.now(timezone.utc), history, sso)
        if args.history:
            args.history.parent.mkdir(parents=True, exist_ok=True)
            args.history.write_text(json.dumps(data["history"], separators=(",", ":")) + "\n", encoding="utf-8")
    if args.name:
        data["name"] = args.name
    text = json.dumps(data, indent=2) + "\n" if args.json else render(data)
    args.output.expanduser().write_text(text, encoding="utf-8")
    print(f"Wrote {args.output} with {len(data['prs'])} open PRs.")


if __name__ == "__main__":
    main()
