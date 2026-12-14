# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Browser tests for the searchable task picker of the docs (``docs/source/_static/css/select-picker*``).

They drive the Environments page of a docs build in headless Chromium on a desktop window, and on a phone screen where
a phone takes another path (taps, layout). They use the installed Google Chrome, else Playwright's Chromium
(``uv run --no-project --with playwright playwright install chromium``). Run them with::

    uv run --no-project --with playwright --with pytest \
        python -m pytest --noconftest tools/test/test_docs_select_picker.py

They need ``docs/_build/current`` (``make current-docs``), or ``ISAACLAB_DOCS_BUILD`` pointing at a build, and skip
without one.
"""

from __future__ import annotations

import functools
import http.server
import os
import re
import threading
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_BUILD = Path(os.environ.get("ISAACLAB_DOCS_BUILD", REPO_ROOT / "docs" / "_build" / "current"))
ENVIRONMENTS = "source/isaaclab/environments.html"
PICKER = ".environment-task-field .select-picker"
LIST = "[role=listbox]:visible"
COMMAND = "[data-command-output]"
SCREENS = {
    "desktop": {"viewport": {"width": 1280, "height": 900}},
    "phone": {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True},
}


@pytest.fixture(scope="module")
def docs_site():
    """The docs build, served locally."""
    if not (DOCS_BUILD / "index.html").is_file():
        pytest.skip(f"no docs build at {DOCS_BUILD}")
    quiet = type("Handler", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *args: None})
    handler = functools.partial(quiet, directory=str(DOCS_BUILD))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        # The installed Chrome, as on the CI runners, so CI downloads no browser; else Playwright's own.
        try:
            browser = playwright.chromium.launch(channel="chrome")
        except sync_api.Error:
            browser = playwright.chromium.launch()
        yield browser
        browser.close()


# Runs a test on both screens; the others run on the desktop window only.
ON_BOTH_SCREENS = pytest.mark.parametrize("page", SCREENS, indirect=True)


@pytest.fixture
def page(request, browser, docs_site):
    """The Environments page on one screen; fails the test on an error raised in the picker's scripts."""
    screen = getattr(request, "param", "desktop")
    page = browser.new_context(**SCREENS[screen]).new_page()
    page.screen = screen
    errors = []
    page.on("pageerror", lambda error: errors.append(error.stack or error.message))
    # Only the build is under test: a slow CDN script (twemoji, MathJax) must not hold up the page.
    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(docs_site) else route.abort())
    page.goto(f"{docs_site}/{ENVIRONMENTS}")
    page.wait_for_selector(PICKER)
    yield page
    page.context.close()
    assert [error for error in errors if "select-picker" in error] == []


def open_and_search(page, query: str):
    control = page.locator(PICKER)
    control.tap(position={"x": 40, "y": 12}) if page.screen == "phone" else control.click(position={"x": 40, "y": 12})
    sync_api.expect(page.locator(LIST)).to_be_visible()
    # The list fits the screen, so the page neither scrolls nor widens sideways.
    box = page.locator(LIST).bounding_box()
    assert page.evaluate("window.scrollX") == 0
    assert box["x"] >= 0 and box["x"] + box["width"] <= page.viewport_size["width"]
    # On a phone the box moves to the top, so the list under it shows above the on-screen keyboard, and the list
    # spans the whole row, from the label on.
    if page.screen == "phone":
        picker = page.locator(PICKER).bounding_box()
        assert picker["y"] < page.viewport_size["height"] / 4 and box["x"] < picker["x"]
    page.keyboard.type(query)


def choose(page, label: str):
    """Chooses the entry named ``label``, the best match: Enter with a keyboard, a tap on a phone."""
    sync_api.expect(page.locator(f"{LIST} [role=option] .select-picker-label").first).to_have_text(label)
    if page.screen == "phone":
        page.locator(f"{LIST} [role=option]").filter(has_text=re.compile(f"^{re.escape(label)}")).first.tap()
    else:
        page.keyboard.press("Enter")
    sync_api.expect(page.locator(COMMAND)).to_contain_text(re.compile(rf"--task {re.escape(label)}\b"))


def wait_until_shown(page, task: str):
    sync_api.expect(page.locator(f"{PICKER} input")).to_have_value(task)


@ON_BOTH_SCREENS
def test_search_lists_matching_tasks_with_details_and_feeds_the_command(page):
    open_and_search(page, "anymal rough")
    entries = page.locator(f"{LIST} [role=option]")
    sync_api.expect(entries.locator(".select-picker-label").first).to_have_text("Isaac-Velocity-Rough-AnymalD")
    # The entry sits in its category's group, named for a screen reader.
    sync_api.expect(page.get_by_role("group", name="Locomotion")).to_be_visible()
    # The entry shows the details and the image the page gives the option, whatever they are for this task.
    option = page.locator("select[data-environment-field=task] option[value='Isaac-Velocity-Rough-AnymalD']")
    image, detail = option.get_attribute("data-image"), option.get_attribute("data-description")
    sync_api.expect(entries.first.locator(".select-picker-detail")).to_have_text(detail)
    thumb = entries.first.locator(".select-picker-thumb")
    sync_api.expect(thumb).to_have_count(1 if image else 0)
    if image:
        sync_api.expect(thumb).to_have_attribute("src", image)
    choose(page, "Isaac-Velocity-Rough-AnymalD")
    sync_api.expect(page.locator(LIST)).to_have_count(0)
    wait_until_shown(page, "Isaac-Velocity-Rough-AnymalD")


def test_best_match_comes_first(page):
    # A name with one typo, and a name typed in full over the longer names that contain it.
    for query, label in [("carpole direct", "Isaac-Cartpole-Direct"), ("Isaac-Lift-Franka", "Isaac-Lift-Franka")]:
        open_and_search(page, query)
        choose(page, label)
        page.locator(".environment-command-prefix").first.click()


def test_task_browser_searches_like_the_picker(page):
    # A typo, a renderer, which the entries show on their second line, and the browser's word for no renderer presets.
    for query in ["carpole", "ovrtx", "default"]:
        open_and_search(page, query)
        shown = page.locator(f"{LIST} [role=option]").count()
        page.locator("[data-task-search]").fill(query)
        sync_api.expect(page.locator("[data-task-count]")).to_have_text(f"{shown} tasks")


def test_picker_follows_the_page_scripts(page):
    page.locator("[data-task-scope=contrib]").click()
    task = page.locator("select[data-environment-field=task]").evaluate("s => s.selectedOptions[0].text")
    assert task.startswith("IsaacContrib-")
    wait_until_shown(page, task)


def test_open_list_scrolls_to_its_last_entry_and_moves_with_the_page(page):
    open_and_search(page, "")
    listbox = page.locator(LIST)
    control = page.locator(PICKER).bounding_box()
    gap = listbox.bounding_box()["y"] - (control["y"] + control["height"])
    page.evaluate("window.scrollBy(0, 200)")
    page.wait_for_timeout(100)
    moved = page.locator(PICKER).bounding_box()
    assert moved["y"] < control["y"]
    assert abs(listbox.bounding_box()["y"] - (moved["y"] + moved["height"]) - gap) <= 2
    listbox.evaluate("l => { l.scrollTop = l.scrollHeight; }")
    sync_api.expect(page.locator(f"{LIST} [role=option]").last).to_be_in_viewport()


@ON_BOTH_SCREENS
def test_escape_and_a_click_outside_close_the_list(page):
    open_and_search(page, "franka")
    page.keyboard.press("Escape")
    sync_api.expect(page.locator(LIST)).to_have_count(0)
    # Typing into the closed box opens the list again and keeps every letter.
    page.keyboard.type("cart")
    sync_api.expect(page.locator(f"{PICKER} input")).to_have_value("cart")
    page.locator(".environment-command-prefix").first.click()
    sync_api.expect(page.locator(LIST)).to_have_count(0)


def test_only_pages_with_a_picker_load_it():
    if not (DOCS_BUILD / ENVIRONMENTS).is_file():
        pytest.skip(f"no docs build at {DOCS_BUILD}")
    assert "css/select-picker.js" in (DOCS_BUILD / ENVIRONMENTS).read_text()
    assert "css/select-picker.js" not in (DOCS_BUILD / "source/isaaclab/demos.html").read_text()
