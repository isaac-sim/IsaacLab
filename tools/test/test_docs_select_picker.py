# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Browser tests for the docs dropdown (``docs/source/_static/css/select-picker*``).

The dropdown's placement depends on real layout, so these tests drive it in headless Chromium. Run them with::

    uv run --no-project --with playwright playwright install chromium
    uv run --no-project --with playwright --with pytest \
        python -m pytest --noconftest tools/test/test_docs_select_picker.py

The tests of the built pages, last in this file, run when ``docs/_build/current`` exists (``make current-docs``) or
``ISAACLAB_DOCS_BUILD`` points at a build; they skip otherwise.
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
STATIC_DIR = REPO_ROOT / "docs" / "source" / "_static" / "css"
DOCS_BUILD = Path(os.environ.get("ISAACLAB_DOCS_BUILD", REPO_ROOT / "docs" / "_build" / "current"))
PANEL = ".select-picker-panel:visible"

TASKS = """
<optgroup label="Classic">
  <option selected>Isaac-Ant</option>
  <option>Isaac-Art</option>
  <option>Isaac-Cartpole</option>
  <option>Isaac-Cartpole-Direct</option>
  <option>Isaac-Humanoid</option>
</optgroup>
<optgroup label="Manipulation">
  <option>Isaac-Peach-Picker</option>
  <option>Isaac-Reach-Franka</option>
  <option data-description="Shadow hand, rsl_rl">Isaac-Repose-Cube-Shadow</option>
  <option disabled title="Needs Newton">Isaac-Stack-Cube</option>
  <option>IsaacContrib-Lift-Teddy-Bear-Galbot-Left-Arm-Visuomotor-Joint-Position</option>
</optgroup>
<optgroup label="Locomotion">
  <option>Isaac-Velocity-Flat-AnymalD</option>
  <option>Isaac-Velocity-Rough-AnymalD</option>
</optgroup>
"""

PAGE = f"""<!DOCTYPE html>
<html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body {{ margin: 0; font: 16px sans-serif; }}
  main {{ display: flex; gap: 2rem; padding: 2rem; }}
  .sidebar {{ position: sticky; top: 0; width: 16rem; height: 22rem; overflow-y: auto; }}
  .content {{ flex: 1; }}
  .tall {{ height: 1400px; }}
  dialog {{ width: 14rem; }}
</style></head>
<body>
<main>
  <nav class="sidebar"><div style="height: 8rem"></div>
    <label>Version
      <select id="version" data-select-picker><option>main</option><option>develop</option></select></label>
    <div class="tall"></div></nav>
  <div class="content">
    <div id="above"></div>
    <label>Task <select id="task" data-select-picker>{TASKS}</select></label>
    <div class="tall"></div>
    <label>Bottom <select id="bottom" data-select-picker>{TASKS}</select></label>
    <div class="tall"></div>
  </div>
</main>
<dialog id="modal"><label>In a dialog <select id="in-dialog" data-select-picker>{TASKS}</select></label></dialog>
<div id="parked" style="visibility: hidden"></div>
<script>
  // Like the theme's narrow-screen sidebar: its content moves into the dialog when it opens and back into the hidden
  // desktop sidebar when it closes, and the dialog closes on any Escape that reaches it and on any click outside its
  // box.
  window.openModal = () => {{
    modal.append(...parked.childNodes);
    modal.showModal();
  }};
  modal.addEventListener("close", () => parked.append(...modal.childNodes));
  modal.addEventListener("keydown", (event) => event.key === "Escape" && modal.close());
  modal.addEventListener("click", ({{clientX: x, clientY: y}}) => {{
    const box = modal.getBoundingClientRect();
    if (x < box.left || x > box.right || y < box.top || y > box.bottom) modal.close();
  }});
</script>
</body></html>
"""


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        yield browser
        browser.close()


def open_page(browser, **context):
    """A page with the fixture markup and the dropdown script, without motion so geometry reads are final."""
    page = browser.new_context(reduced_motion="reduce", **context).new_page()
    page.set_content(PAGE)
    page.add_style_tag(path=str(STATIC_DIR / "select-picker.css"))
    page.add_script_tag(path=str(STATIC_DIR / "select-picker.js"))
    return page


@pytest.fixture
def page(browser):
    page = open_page(browser, viewport={"width": 1280, "height": 720})
    yield page
    page.context.close()


def control(select_id: str) -> str:
    return f"label:has(#{select_id}) .select-picker-control"


def open_list(page, select_id: str):
    page.click(control(select_id))
    page.wait_for_selector(PANEL)


def listed(page) -> list[str]:
    return page.locator(f"{PANEL} .select-picker-option .select-picker-label").all_inner_texts()


def gap(page, select_id: str) -> float:
    """Distance from the bottom of the control to the top of its open list."""
    return page.evaluate(
        """([control, panel]) => document.querySelector(panel).getBoundingClientRect().top
            - document.querySelector(control).getBoundingClientRect().bottom""",
        [control(select_id), ".select-picker-panel:not([hidden])"],
    )


def next_frames(page):
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # A dropped, swapped or extra letter still finds the entry.
        ("carpole", ["Isaac-Cartpole", "Isaac-Cartpole-Direct"]),
        ("cartploe", ["Isaac-Cartpole", "Isaac-Cartpole-Direct"]),
        ("anymla rough", ["Isaac-Velocity-Rough-AnymalD"]),
        # A task name typed in full is matched word by word, typos included.
        ("isaac-cartploe", ["Isaac-Cartpole", "Isaac-Cartpole-Direct"]),
        # Exact matches come before one-letter-off ones within a group.
        ("reach", ["Isaac-Reach-Franka", "Isaac-Peach-Picker"]),
        # Short terms must match as typed: "ant" does not find "Art".
        ("ant", ["Isaac-Ant"]),
        # The description line is searched too; disabled entries are listed.
        ("rsl_rl", ["Isaac-Repose-Cube-Shadow"]),
        ("stack", ["Isaac-Stack-Cube"]),
        ("carpools", []),
    ],
)
def test_search_tolerates_one_typo_per_term(page, query, expected):
    open_list(page, "task")
    page.fill(f"{PANEL} .select-picker-search", query)
    assert listed(page) == expected
    status = f"{len(expected)} result{'s' if len(expected) > 1 else ''}" if expected else "No matches"
    sync_api.expect(page.locator(f"{PANEL} .select-picker-status")).to_have_text(status)


def test_a_name_typed_in_full_is_chosen_from_any_group(page):
    # A longer name with the same words, listed first in an earlier group, does not take Enter.
    page.evaluate(
        """() => document.querySelector(".content").insertAdjacentHTML("afterbegin", `<label>Cross
            <select id="cross" data-select-picker data-select-picker-search="on">
              <optgroup label="Earlier"><option>Isaac-Lift-Cable-Franka</option></optgroup>
              <optgroup label="Later"><option>Isaac-Lift-Franka</option></optgroup>
            </select></label>`)"""
    )
    open_list(page, "cross")
    page.keyboard.type("Isaac-Lift-Franka")
    page.keyboard.press("Enter")
    assert page.evaluate("() => cross.value") == "Isaac-Lift-Franka"


def test_result_count_is_read_out_after_the_list_opens(page):
    open_list(page, "task")
    status = page.locator(f"{PANEL} .select-picker-status")
    # A status region is read out when its text changes.
    sync_api.expect(status).to_have_attribute("role", "status")
    sync_api.expect(status).to_have_text("12 results")


def test_native_select_stays_the_source_of_truth(page):
    page.evaluate("() => { window.changes = 0; task.addEventListener('change', () => (window.changes += 1)); }")
    open_list(page, "task")
    page.fill(f"{PANEL} .select-picker-search", "flat")
    page.keyboard.press("Enter")
    assert page.evaluate("() => [task.value, window.changes]") == ["Isaac-Velocity-Flat-AnymalD", 1]
    assert page.inner_text(control("task")) == "Isaac-Velocity-Flat-AnymalD"
    # Page scripts write the select directly, which fires no event; the control follows.
    page.evaluate("() => { task.value = 'Isaac-Humanoid'; }")
    page.wait_for_function(
        "() => document.querySelector('label:has(#task) .select-picker-value').textContent === 'Isaac-Humanoid'"
    )
    page.evaluate("() => { task.innerHTML = '<option>Isaac-Lift-Cube</option>'; }")
    page.wait_for_function(
        "() => document.querySelector('label:has(#task) .select-picker-value').textContent === 'Isaac-Lift-Cube'"
    )


@pytest.mark.parametrize(("key", "lands_on"), [("Tab", "bottom"), ("Shift+Tab", "version")])
def test_tab_leaves_the_open_list_for_the_next_control(page, key, lands_on):
    open_list(page, "task")
    page.keyboard.press(key)
    assert page.locator(PANEL).count() == 0
    assert page.evaluate("() => document.activeElement.closest('label').querySelector('select').id") == lands_on


def test_space_chooses_in_a_list_and_types_in_the_search_box(page):
    # A short list has no search box, so the list has the keys, as in a native select.
    page.focus(control("version"))
    page.keyboard.press("Space")
    page.wait_for_selector(PANEL)
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Space")
    assert page.locator(PANEL).count() == 0
    assert page.evaluate("() => version.value") == "develop"
    open_list(page, "task")
    page.keyboard.type("anymal rough")
    assert listed(page) == ["Isaac-Velocity-Rough-AnymalD"]


@pytest.mark.parametrize("key", ["Enter", "Escape"])
def test_keys_during_an_input_method_composition_stay_with_the_input_method(page, key):
    # In the dialog like the theme's sidebar, which closes on an Escape that reaches it.
    page.evaluate("() => openModal()")
    open_list(page, "in-dialog")
    page.fill(f"{PANEL} .select-picker-search", "cart")
    prevented = page.evaluate(
        """([search, key]) => {
            const init = {key, isComposing: true, bubbles: true, cancelable: true};
            const event = new KeyboardEvent("keydown", init);
            document.querySelector(search).dispatchEvent(event);
            return event.defaultPrevented;
        }""",
        [".select-picker-panel:not([hidden]) .select-picker-search", key],
    )
    assert not prevented
    assert page.locator(PANEL).count() == 1
    assert page.evaluate("() => [document.querySelector('#in-dialog').value, modal.open]") == ["Isaac-Ant", True]


@pytest.mark.parametrize(
    ("select_id", "scrolled", "move"),
    [
        ("task", 0, "() => window.scrollBy(0, 20)"),
        # Content above the control growing moves it without any scroll or resize event.
        ("task", 0, "() => { above.style.height = '120px'; }"),
        # Scrolled down, the browser scrolls the page to keep the control in place instead (scroll anchoring).
        ("task", 40, "() => { above.style.height = '120px'; }"),
        # The control sits in a sticky sidebar that scrolls on its own.
        ("version", 0, "() => { document.querySelector('.sidebar').scrollTop = 60; }"),
    ],
    ids=["page-scroll", "content-above-grows", "content-above-grows-while-scrolled", "sidebar-scroll"],
)
def test_open_list_stays_against_its_control(page, select_id, scrolled, move):
    where = f"() => [document.querySelector('{control(select_id)}').getBoundingClientRect().top, window.scrollY]"
    page.evaluate(f"() => window.scrollTo(0, {scrolled})")
    open_list(page, select_id)
    before = gap(page, select_id)
    start = page.evaluate(where)
    page.evaluate(move)
    next_frames(page)
    assert page.evaluate(where) != start, "the scenario moved neither the control nor the page"
    assert gap(page, select_id) == pytest.approx(before, abs=1)


@pytest.mark.parametrize(
    ("select_id", "hide"),
    [
        # The theme hides the desktop sidebar this way when the window narrows.
        ("version", "() => { document.querySelector('.sidebar').style.visibility = 'hidden'; }"),
        ("task", "() => window.scrollTo(0, 400)"),
        ("version", "() => { document.querySelector('.sidebar').scrollTop = 300; }"),
    ],
    ids=["sidebar-hidden", "scrolled-out-of-the-page", "scrolled-out-of-the-sidebar"],
)
def test_open_list_closes_when_its_control_is_out_of_sight(page, select_id, hide):
    open_list(page, select_id)
    page.evaluate(hide)
    sync_api.expect(page.locator(PANEL)).to_have_count(0)
    assert page.get_attribute(control(select_id), "aria-expanded") == "false"


def test_list_opened_from_the_keyboard_while_its_control_is_out_of_sight_closes_cleanly(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(error.message))
    page.focus(control("task"))
    page.evaluate("() => window.scrollTo(0, 400)")
    page.keyboard.press("Enter")
    next_frames(page)
    assert errors == []
    assert page.locator(PANEL).count() == 0
    assert page.get_attribute(control("task"), "aria-expanded") == "false"
    # Back in sight, the same control opens its list.
    page.evaluate("() => window.scrollTo(0, 0)")
    page.keyboard.press("Enter")
    page.wait_for_selector(PANEL)


def test_open_list_moves_above_when_its_control_is_pushed_down(page):
    open_list(page, "task")
    page.evaluate("() => { above.style.height = '520px'; }")
    next_frames(page)
    panel = page.locator(PANEL).bounding_box()
    assert panel["y"] >= 0
    assert panel["y"] + panel["height"] <= page.locator(control("task")).bounding_box()["y"]


@pytest.mark.parametrize("search_cleared", [False, True], ids=["opened", "search-cleared"])
def test_open_list_fits_a_short_window(browser, search_cleared):
    page = open_page(browser, viewport={"width": 900, "height": 300})
    try:
        page.locator(control("task")).evaluate("(node) => node.scrollIntoView({block: 'center'})")
        if search_cleared:
            # Typing on the control opens the list already filtered; clearing the search then fills it.
            page.focus(control("task"))
            page.keyboard.press("z")
            page.wait_for_selector(PANEL)
            page.fill(f"{PANEL} .select-picker-search", "")
        else:
            open_list(page, "task")
        next_frames(page)
        panel = page.locator(PANEL).bounding_box()
        assert panel["y"] >= 0 and panel["y"] + panel["height"] <= 300
    finally:
        page.context.close()


def test_list_opens_above_a_control_near_the_bottom(page):
    page.locator("label:has(#bottom)").evaluate("(label) => label.scrollIntoView({block: 'end'})")
    open_list(page, "bottom")
    panel = page.locator(PANEL).bounding_box()
    assert panel["y"] >= 0
    assert panel["y"] + panel["height"] <= page.locator(control("bottom")).bounding_box()["y"]


def test_list_in_a_modal_dialog_can_be_used_and_escape_closes_only_the_list(page):
    page.evaluate("() => openModal()")
    open_list(page, "in-dialog")
    # A click on the list's own padding leaves the keys with the list.
    row = page.locator(f"{PANEL} .select-picker-search-row").bounding_box()
    page.mouse.click(row["x"] + 2, row["y"] + 2)
    page.keyboard.press("Escape")
    assert page.locator(PANEL).count() == 0
    assert page.evaluate("() => modal.open")
    # So does a click on what is not an entry, such as "No matches": typing still reaches the search box.
    open_list(page, "in-dialog")
    page.keyboard.type("zz")
    page.click(f"{PANEL} .select-picker-empty")
    page.keyboard.type("z")
    assert page.input_value(f"{PANEL} .select-picker-search") == "zzz"
    page.keyboard.press("Escape")
    # The rest of the page is inert under a modal dialog, so the list must live inside it to take a click.
    open_list(page, "in-dialog")
    page.locator(f"{PANEL} .select-picker-option", has_text="Isaac-Humanoid").click()
    assert page.evaluate("() => [document.querySelector('#in-dialog').value, modal.open]") == ["Isaac-Humanoid", True]


def test_narrow_screen_shows_a_bottom_sheet_that_a_tap_outside_closes(browser):
    page = open_page(browser, viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    try:
        page.tap(control("task"))
        page.wait_for_selector(PANEL)
        panel = page.locator(PANEL).bounding_box()
        assert (panel["x"], panel["width"]) == (0, 390)
        assert panel["y"] + panel["height"] == pytest.approx(844, abs=1)
        # Names that share a long prefix differ only at the end, so none is cut short.
        assert page.eval_on_selector_all(
            f"{PANEL} .select-picker-label",
            "(labels) => labels.every((label) => label.scrollWidth <= label.clientWidth)",
        )
        page.tap(".select-picker-backdrop", position={"x": 20, "y": 20})
        assert page.locator(PANEL).count() == 0
        # The focus goes back to the control, so Tab moves on from there.
        assert page.evaluate("() => document.activeElement.matches('label:has(#task) .select-picker-control')")
    finally:
        page.context.close()


def test_sheet_in_a_page_wider_than_the_screen_ends_at_the_screen_bottom(browser):
    # A phone browser widens the window to fit such a page, and the window's height grows with it, past the screen.
    page = open_page(browser, viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    try:
        page.evaluate("() => { above.style.width = '440px'; }")
        next_frames(page)
        assert page.evaluate("() => innerHeight > visualViewport.height"), "the page did not widen the window"
        page.tap(control("task"))
        page.wait_for_selector(PANEL)
        next_frames(page)
        bottom, visible_bottom = page.evaluate(
            """(panel) => [document.querySelector(panel).getBoundingClientRect().bottom,
                visualViewport.offsetTop + visualViewport.height]""",
            ".select-picker-panel:not([hidden])",
        )
        assert bottom == pytest.approx(visible_bottom, abs=1)
    finally:
        page.context.close()


@pytest.mark.parametrize(
    ("height", "zoom", "entries_fit"),
    [
        (844, 2, True),
        # Below the search box there is room for part of the list.
        (390, 4, True),
        # There is room for the search box only.
        (280, 5, False),
    ],
    ids=["zoomed", "list-under-the-search-box", "search-box-only"],
)
def test_sheet_stays_in_the_visible_part_of_a_zoomed_page(browser, height, zoom, entries_fit):
    # An on-screen keyboard shrinks the visible part of the page the same way, but cannot be emulated.
    page = open_page(browser, viewport={"width": 390, "height": height}, has_touch=True, is_mobile=True)
    try:
        page.context.new_cdp_session(page).send("Emulation.setPageScaleFactor", {"pageScaleFactor": zoom})
        page.locator(control("task")).evaluate("(node) => node.click()")
        page.wait_for_selector(PANEL)
        next_frames(page)
        top, bottom, list_bottom, visible_top, visible_bottom = page.evaluate(
            """(panel) => {
                const box = document.querySelector(panel).getBoundingClientRect();
                const list = document.querySelector(`${panel} .select-picker-list`).getBoundingClientRect();
                const {offsetTop, height} = visualViewport;
                return [box.top, box.bottom, list.bottom, offsetTop, offsetTop + height];
            }""",
            ".select-picker-panel:not([hidden])",
        )
        assert visible_bottom < height, "the zoom did not shrink the visible part of the page"
        assert top >= visible_top - 1 and bottom == pytest.approx(visible_bottom, abs=1)
        if entries_fit:
            # The sheet does not cut the list off, so its last entries can be scrolled into view.
            assert list_bottom == pytest.approx(visible_bottom, abs=1)
    finally:
        page.context.close()


def test_dropdown_in_a_zoomed_page_fits_its_visible_part_until_its_control_is_panned_away(browser):
    page = open_page(browser, viewport={"width": 820, "height": 820}, has_touch=True, is_mobile=True)
    try:
        cdp = page.context.new_cdp_session(page)
        cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": 2})
        # The control sits near the bottom of the visible part, with the rest of the window below it.
        page.evaluate("() => { above.style.height = '320px'; }")
        page.locator(control("task")).evaluate("(node) => node.click()")
        page.wait_for_selector(PANEL)
        next_frames(page)
        box, visible = page.evaluate(
            """(panel) => {
                const box = document.querySelector(panel).getBoundingClientRect();
                const {offsetLeft, offsetTop, width, height} = visualViewport;
                return [[box.left, box.top, box.right, box.bottom],
                    [offsetLeft, offsetTop, offsetLeft + width, offsetTop + height]];
            }""",
            ".select-picker-panel:not([hidden])",
        )
        assert visible[3] < 820, "the zoom did not shrink the visible part of the page"
        assert box[0] >= visible[0] - 1 and box[1] >= visible[1] - 1
        assert box[2] <= visible[2] + 1 and box[3] <= visible[3] + 1
        # A finger drag on the search row pans the zoomed page within the window (a touch outside the list would close
        # it anyway): the control leaves the visible part but stays in the window, so only the visible part tells that
        # it is gone. The list goes too.
        row_top = page.evaluate("() => document.querySelector('.select-picker-search-row').getBoundingClientRect().y")
        start = round(row_top) + 4
        cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": 300, "y": start}]})
        for y in [*range(start - 5, start - 406, -5), *[start - 405] * 10]:  # the held finger stops a fling
            cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": 300, "y": y}]})
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        next_frames(page)
        assert page.evaluate(
            """(control) => {
                const rect = document.querySelector(control).getBoundingClientRect();
                return scrollY === 0 && rect.top >= 0 && rect.bottom < visualViewport.offsetTop;
            }""",
            control("task"),
        ), "the pan did not move only the visible part past the control"
        sync_api.expect(page.locator(PANEL)).to_have_count(0)
    finally:
        page.context.close()


def test_list_opened_from_a_keyboard_on_a_touch_screen_gets_the_search_box(browser):
    page = open_page(browser, viewport={"width": 1024, "height": 768}, has_touch=True, is_mobile=True)
    try:
        page.focus(control("task"))
        page.keyboard.press("Enter")
        page.wait_for_selector(PANEL)
        assert page.evaluate("() => document.activeElement.matches('.select-picker-search')")
    finally:
        page.context.close()


def test_focus_and_the_option_reached_with_the_arrow_keys_stand_out_in_forced_colors(page):
    page.emulate_media(forced_colors="active")
    # Forced colors drop the control's focus shadow, so the focused control is outlined.
    outline = f"() => getComputedStyle(document.querySelector('{control('task')}')).outlineStyle"
    assert page.evaluate(outline) == "none"
    page.focus(control("version"))
    page.keyboard.press("Tab")
    assert page.evaluate(outline) == "solid"
    open_list(page, "task")
    page.keyboard.press("ArrowDown")
    looks = page.eval_on_selector_all(
        f"{PANEL} .select-picker-option:not(.selected)",
        """(options) => options.map((option) => {
            const style = getComputedStyle(option);
            return [option.classList.contains("active"),
                `${style.backgroundColor} ${style.outlineStyle} ${style.outlineColor}`];
        })""",
    )
    active = {look for is_active, look in looks if is_active}
    assert len(active) == 1 and not active & {look for is_active, look in looks if not is_active}


def test_taps_in_a_sheet_wider_than_its_dialog_leave_the_dialog_open(browser):
    page = open_page(browser, viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    try:
        page.evaluate("() => openModal()")
        page.tap(control("in-dialog"))
        page.wait_for_selector(PANEL)
        # The sheet spans the screen; tap its search box to the right of the dialog's box.
        right = page.evaluate("() => modal.getBoundingClientRect().right")
        search = page.locator(f"{PANEL} .select-picker-search").bounding_box()
        page.tap(f"{PANEL} .select-picker-search", position={"x": right + 10 - search["x"], "y": search["height"] / 2})
        assert page.evaluate("() => modal.open") and page.locator(PANEL).count() == 1
        # A tap on the dimmed page closes the sheet only.
        page.tap(".select-picker-backdrop:not([hidden])", position={"x": 20, "y": 20})
        assert page.evaluate("() => modal.open") and page.locator(PANEL).count() == 0
        # A dialog closed under an open list takes the list with it.
        page.tap(control("in-dialog"))
        page.wait_for_selector(PANEL)
        page.evaluate("() => modal.close()")
        next_frames(page)
        page.evaluate("() => openModal()")
        assert page.locator(PANEL).count() == 0
        assert page.locator(".select-picker-backdrop:not([hidden])").count() == 0
        assert page.get_attribute(control("in-dialog"), "aria-expanded") == "false"
    finally:
        page.context.close()


@pytest.fixture(scope="module")
def docs_site():
    """The docs build, served locally; the tests below skip without one."""
    if not (DOCS_BUILD / "index.html").is_file():
        pytest.skip(f"no docs build at {DOCS_BUILD}")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DOCS_BUILD))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def open_built_page(browser, origin: str, path: str):
    """Open a page of the build, and collect the errors raised in the dropdown's scripts."""
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(error.stack or error.message))
    # Only the build is under test: a slow CDN script (twemoji, MathJax) must not hold up the page. Without them the
    # pages' own calls into them fail, so only errors raised in the dropdown's scripts count.
    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin) else route.abort())
    page.goto(f"{origin}/{path}")
    return page, errors


@pytest.mark.parametrize(
    "path",
    [
        "source/isaaclab/environments.html",
        "source/isaaclab/demos.html",
        "source/experimental-features/foveated_camera.html",
    ],
)
def test_built_pages_replace_every_select(browser, docs_site, path):
    page, errors = open_built_page(browser, docs_site, path)
    try:
        # Some pages build their selects from script after load.
        page.wait_for_function("() => document.querySelectorAll('select').length > 0")
        page.wait_for_function(
            """() => [...document.querySelectorAll("select")].every((select) =>
                getComputedStyle(select).display === "none"
                && select.previousElementSibling?.querySelector("[role=combobox]"))"""
        )
        assert [error for error in errors if "select-picker" in error] == []
    finally:
        page.close()


def test_environment_browser_task_list_feeds_the_command(browser, docs_site):
    page, _ = open_built_page(browser, docs_site, "source/isaaclab/environments.html")
    try:
        page.click(".environment-task-field .select-picker-control")
        # A task previewed by a video has no image of its own, so no thumbnail.
        page.fill(f"{PANEL} .select-picker-search", "Isaac-Velocity-Flat-H2")
        video_task = page.locator(f"{PANEL} .select-picker-option").filter(has_text="Isaac-Velocity-Flat-H2").first
        sync_api.expect(video_task).to_be_visible()
        sync_api.expect(video_task.locator(".select-picker-thumb")).to_have_count(0)
        page.fill(f"{PANEL} .select-picker-search", "anymal rough")
        # The page builds the list: grouped by category, with the RL libraries and backends and a preview per task.
        sync_api.expect(page.locator(f"{PANEL} .select-picker-group-label")).to_have_text(["Locomotion"])
        entry = page.locator(f"{PANEL} .select-picker-option")
        sync_api.expect(entry.locator(".select-picker-label")).to_have_text(["Isaac-Velocity-Rough-AnymalD"])
        sync_api.expect(entry.locator(".select-picker-detail")).to_contain_text(["rsl_rl"])
        sync_api.expect(entry.locator(".select-picker-thumb")).to_have_count(1)
        page.keyboard.press("Enter")
        sync_api.expect(page.locator("[data-command-output]")).to_contain_text("--task Isaac-Velocity-Rough-AnymalD")
        # A task name typed in full picks that task, not a longer one with the same words (Isaac-Lift-Cable-Franka).
        page.click(".environment-task-field .select-picker-control")
        page.fill(f"{PANEL} .select-picker-search", "Isaac-Lift-Franka")
        page.keyboard.press("Enter")
        sync_api.expect(page.locator("[data-command-output]")).to_contain_text(
            re.compile(r"--task Isaac-Lift-Franka\b")
        )
    finally:
        page.close()
