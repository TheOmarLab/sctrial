"""Browser regressions for the packaged offline workspace."""

from __future__ import annotations

import csv
import json
import os
import re

import pytest

from sctrial.interactive._document import build_workspace


@pytest.fixture(scope="module")
def browser():
    driver = pytest.importorskip(
        "playwright.sync_api", reason="Install Playwright to run browser tests"
    )
    with driver.sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("SCTRIAL_TEST_CHROMIUM")
        )
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def page(browser, tmp_path):
    document = tmp_path / "workspace.html"
    document.write_bytes(build_workspace())
    context = browser.new_context(offline=True)
    try:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(document.as_uri())
        yield page
        assert not errors, errors
    finally:
        context.close()


def app_menu(page, name):
    page.get_by_role("menubar").get_by_role("menuitem", name=name, exact=True).click()
    return page.get_by_role("menu", name=name, exact=True)


def menu_action(page, menu, item):
    popup = app_menu(page, menu)
    command = popup.get_by_role("menuitem", name=item, exact=True)
    selection = popup.get_by_role("menuitemradio", name=item, exact=True)
    command.or_(selection).click()


def atlas(page):
    return page.locator("[data-atlas]")


def layer(page, name):
    atlas(page).get_by_role("button", name=name, exact=True).click()


def select(page, control, label):
    atlas(page).get_by_role("combobox", name=control, exact=True).select_option(label=label)


def open_plot(page):
    atlas(page).get_by_role("button", name="Plot results", exact=True).click()
    return page.locator("#atlasResultMount #effectPlot")


def comparison_settings(page):
    menu_action(page, "Analysis", "Configure comparison…")
    return page.get_by_role("dialog", name="Configure comparison")


def open_csv(page, path):
    from playwright.sync_api import expect

    menu_action(page, "File", "Open study")
    dialog = page.get_by_role("dialog", name="Open study")
    dialog.locator('input[type="file"]').first.set_input_files(path)
    expect(dialog).not_to_be_visible()


def select_population(page, name="CD8 T cells"):
    select(page, "Cell population", name)


def open_reference_example(page):
    menu_action(page, "File", "Open study")
    page.get_by_role("dialog", name="Open study").get_by_role(
        "button", name=re.compile("^Longitudinal immune profiling")
    ).click()


def test_cluster_workspace_persists_across_layers_and_plot(page):
    from playwright.sync_api import expect

    stage = atlas(page).locator(".at-scene")
    expect(stage).to_be_visible()
    scene = stage.locator("canvas").first.element_handle()
    select_population(page)
    for name, control in (
        ("Expression", "Gene"),
        ("Pathways", "Pathway"),
        ("Scores", "Module score"),
    ):
        layer(page, name)
        expect(atlas(page).get_by_role("button", name=name, exact=True)).to_have_attribute(
            "aria-pressed", "true"
        )
        expect(atlas(page).get_by_role("combobox", name=control, exact=True)).to_be_visible()
        assert stage.locator("canvas").first.evaluate("(canvas, first) => canvas === first", scene)
    plot = open_plot(page)
    expect(plot).to_be_visible()
    expect(stage).to_be_visible()
    expect(plot).to_contain_text("95% CI")
    atlas(page).get_by_role("button", name="Close results").click()
    expect(plot).not_to_be_visible()
    assert stage.locator("canvas").first.evaluate("(canvas, first) => canvas === first", scene)


def test_private_measurements_use_participants_at_selected_visit(page, tmp_path):
    from playwright.sync_api import expect

    study = tmp_path / "Independent.csv"
    study.write_text(
        "participant,arm,visit,population,cells,gene:ACTB,pathway:My pathway,module:Score\n"
        "P1,A,Baseline,T,1,0,1,0\nP1,A,Post,T,80,2,3,2\n"
        "P2,A,Baseline,T,101,10,1,1\nP2,A,Post,T,3,4,5,5\n"
        "P3,B,Baseline,T,12,2,1,1\nP3,B,Post,T,5,,2,2\n"
        "P4,B,Baseline,B,1,,1,1\nP4,B,Post,B,1,0,3,2\n",
        encoding="utf-8",
    )
    open_csv(page, study)
    layer(page, "Expression")
    select(page, "Gene", "ACTB")
    select_population(page, "T")
    select(page, "Visit", "Baseline")
    group = atlas(page).locator('[data-population="T"][data-value]')
    expect(group).to_have_attribute("data-n", "3")
    assert float(group.get_attribute("data-value")) == pytest.approx(4)
    other = atlas(page).locator('[data-population="B"][data-n]')
    expect(other).to_have_attribute("data-n", "0")
    select(page, "Visit", "Post")
    expect(group).to_have_attribute("data-n", "2")
    assert float(group.get_attribute("data-value")) == pytest.approx(3)
    expect(other).to_have_attribute("data-value", "0")
    layer(page, "Pathways")
    select(page, "Pathway", "My pathway")
    expect(atlas(page).get_by_role("combobox", name="Visit", exact=True)).to_have_value("Post")
    plot = open_plot(page)
    expect(plot).to_contain_text("Descriptive")
    expect(plot.locator(".sce-link")).to_have_count(3)
    expect(plot.locator(".sce-ci")).to_have_count(0)
    # (mean of +2 and +4 in A) minus (+1 in B).
    expect(plot.locator(".sce-estimate")).to_have_attribute("aria-label", "Estimate 2")
    view = page.locator("#atlasPlotType")
    view.select_option("measurements")
    matrix = page.get_by_role("region", name="Participant measurements")
    expect(matrix.get_by_role("button", name=re.compile(r"^Included"))).to_contain_text("3")
    view.select_option("trajectory")
    counts = page.get_by_role("table", name="Participants measured at each visit")
    expect(
        counts.get_by_role("row")
        .filter(has=page.get_by_role("rowheader", name="A", exact=True))
        .get_by_role("cell")
    ).to_have_text(["2", "2"])
    expect(
        counts.get_by_role("row")
        .filter(has=page.get_by_role("rowheader", name="B", exact=True))
        .get_by_role("cell")
    ).to_have_text(["1", "1"])
    assert page.evaluate("localStorage.length + sessionStorage.length") == 0


def test_gene_contrast_matches_selected_population_and_visit(page):
    from playwright.sync_api import expect

    open_reference_example(page)
    select_population(page)
    layer(page, "Expression")
    select(page, "Gene", "IFIT1")
    select(page, "Visit", "Week 12")
    study = json.loads(page.locator("#dataset").text_content())
    feature = next(f for f in study["features"] if f["label"] == "IFIT1")
    reference = next(
        r
        for r in study["results"]["did|Arm A|Week 12|CD8 T cells"]
        if r["feature"] == feature["id"]
    )
    plot = open_plot(page)
    expect(plot).to_contain_text("Week 12")
    estimate = plot.locator(".sce-estimate").get_attribute("aria-label")
    assert float(estimate.split()[-1].replace("−", "-")) == pytest.approx(reference["estimate"])
    expect(plot.locator(".sce-link")).to_have_count(reference["n"])
    mark = plot.locator(".sce-observation").first
    mark.press("Enter")
    dialog = page.get_by_role("dialog", name=re.compile("^Participant "))
    expect(dialog).to_contain_text("Week 12")
    dialog.get_by_role("button", name="Close dialog").click()
    expect(atlas(page).locator(".at-scene")).to_be_visible()


def significant_digits(text):
    """Count the significant digits of a formatted number such as ``−0.004258`` or ``1,230``."""
    digits = text.lstrip("−+").replace(",", "").split("e")[0]
    if "." not in digits:
        digits = digits.rstrip("0")
    return len(digits.replace(".", "").lstrip("0"))


def test_participant_marks_state_values_at_the_precision_of_the_plot(page):
    from playwright.sync_api import expect

    select_population(page)
    layer(page, "Expression")
    select(page, "Gene", "IFIT1")
    select(page, "Visit", "Week 12")
    plot = open_plot(page)
    expect(plot.locator(".sce-link").first).to_be_visible()
    labels = plot.locator(".sce-observation, .sce-link").evaluate_all(
        "nodes => nodes.map(node => node.getAttribute('aria-label'))"
    )
    assert len(labels) > 3
    for label in labels:
        assert label.startswith("Inspect ")
        for part in label.split(" → "):
            # The estimate and its interval are stated with four significant digits.
            assert 0 <= significant_digits(part.split()[-1]) <= 4, label

    mark = plot.locator(".sce-observation").first
    detail = mark.get_attribute("aria-label").removeprefix("Inspect ")
    mark.hover(force=True)
    expect(plot.locator(".sce-point-tip")).to_have_text(detail)
    shown = float(detail.split()[-1].replace("−", "-").replace(",", ""))
    mark.press("Enter")
    dialog = page.get_by_role("dialog", name=re.compile("^Participant "))
    # The participant record states the same measurement with more digits.
    recorded = [
        float(value.replace("−", "-"))
        for value in re.findall(r"−?\d+\.\d+(?:e[+-]?\d+)?", dialog.inner_text())
    ]
    assert any(float(f"{value:.4g}") == pytest.approx(shown) for value in recorded), (
        detail,
        recorded,
    )
    dialog.get_by_role("button", name="Close dialog").click()


FOCUSED_ITEM = """item => {
  const channel = (value) => {
    const x = value / 255;
    return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
  };
  const luminance = (color) => {
    const [r, g, b] = color.match(/[\\d.]+/g).slice(0, 3).map(Number);
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
  };
  const menu = item.closest('[role=menu], .sheet-menu');
  const style = getComputedStyle(item);
  const surface = getComputedStyle(menu).backgroundColor;
  const fill = style.backgroundColor === 'rgba(0, 0, 0, 0)' ? surface : style.backgroundColor;
  const [text, back] = [luminance(style.color), luminance(fill)];
  return {
    contrast: (Math.max(text, back) + 0.05) / (Math.min(text, back) + 0.05),
    fill: back,
    highlighted: fill !== surface,
    disabled: item.getAttribute('aria-disabled') === 'true' || item.disabled === true,
    keyboard: item.matches(':focus-visible'),
    ring: style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) >= 1.5,
  };
}"""


def assert_focused_menu_item_is_readable(item, dark):
    """The item that takes focus when a menu opens shows its label and its highlight."""
    from playwright.sync_api import expect

    expect(item).to_be_focused()
    state = item.evaluate(FOCUSED_ITEM)
    assert state["highlighted"], state
    # A label on its highlight needs the contrast of body text; an unavailable item may be dimmer.
    assert state["contrast"] >= (3 if state["disabled"] else 4.5), state
    if dark:
        assert state["fill"] < 0.2, state
        # The dark highlight of an unavailable item is faint: keyboard focus also draws a ring.
        assert state["ring"] or not state["keyboard"], state


@pytest.mark.parametrize("embedded", [False, True], ids=["standalone", "embedded"])
def test_item_focused_by_opening_a_menu_with_the_pointer_is_readable(page, embedded):
    from playwright.sync_api import expect

    if embedded:
        # The atlas frames this document and sets this attribute; the stylesheet is the same.
        page.evaluate("document.documentElement.dataset.embeddedWorksheet = ''")
    popup = app_menu(page, "View")
    items = popup.locator(".am-item")
    assert_focused_menu_item_is_readable(items.first, embedded)
    for index in range(1, items.count()):
        page.keyboard.press("ArrowDown")
        assert_focused_menu_item_is_readable(items.nth(index), embedded)
    if embedded:
        available = popup.locator('.am-item:not([aria-disabled="true"])').first
        unavailable = popup.locator('.am-item[aria-disabled="true"]').first
        if unavailable.count():
            # An unavailable view is told apart from an available one in the dark theme as well.
            assert unavailable.evaluate("e => getComputedStyle(e).color") != available.evaluate(
                "e => getComputedStyle(e).color"
            )
    page.keyboard.press("Escape")
    expect(popup).to_be_hidden()


def test_reverse_arm_direction_and_reopen_frozen_pin(page):
    from playwright.sync_api import expect

    select_population(page)
    layer(page, "Scores")
    select(page, "Module score", "Cytotoxicity")
    select(page, "Visit", "Week 4")
    plot = open_plot(page)
    estimate = plot.locator(".sce-estimate")
    initial = estimate.get_attribute("aria-label")
    menu_action(page, "Analysis", "Pin contrast")
    settings = comparison_settings(page)
    settings.get_by_role("combobox", name="Group order").select_option("Arm B")
    settings.get_by_role("button", name="Apply changes").click()
    expect(estimate).not_to_have_attribute("aria-label", initial)
    reversed_value = float(estimate.get_attribute("aria-label").split()[-1].replace("−", "-"))
    assert reversed_value == pytest.approx(-float(initial.split()[-1].replace("−", "-")))
    menu_action(page, "Analysis", "Pinned contrasts")
    page.get_by_role("button", name=re.compile(r"^Reopen ")).click()
    expect(estimate).to_have_attribute("aria-label", initial)


def test_single_arm_and_cross_sectional_inputs(page, tmp_path):
    from playwright.sync_api import expect

    paired = tmp_path / "One arm.csv"
    paired.write_text(
        "participant,arm,visit,population,cells,Score\n"
        "P1,A,Baseline,T,10,1\nP1,A,Post,T,5,4\n"
        "P2,A,Baseline,T,6,2\nP2,A,Post,T,16,6\n",
        encoding="utf-8",
    )
    open_csv(page, paired)
    plot = open_plot(page)
    expect(plot.locator(".sce-link")).to_have_count(2)
    expect(plot).to_contain_text("+3.5")
    settings = comparison_settings(page)
    expect(settings.get_by_role("combobox", name="Study design")).to_have_value("paired")
    settings.get_by_role("button", name="Cancel").click()

    cross = tmp_path / "Independent groups.csv"
    cross.write_text(
        "participant,arm,visit,population,cells,Score\n"
        "P1,A,Day 1,T,5,5\nP2,A,Day 1,T,9,1\n"
        "P3,B,Day 1,T,6,1\nP4,B,Day 1,T,16,2\n",
        encoding="utf-8",
    )
    open_csv(page, cross)
    open_plot(page)
    expect(plot.locator(".sce-link")).to_have_count(0)
    expect(plot).to_contain_text("+1.5")
    settings = comparison_settings(page)
    expect(settings.get_by_role("combobox", name="Study design")).to_have_value("cross")


def test_analysis_workbook_restores_layer_population_and_feature(page, tmp_path):
    from playwright.sync_api import expect

    open_reference_example(page)
    select_population(page)
    layer(page, "Expression")
    select(page, "Gene", "IFIT1")
    select(page, "Visit", "Week 12")
    with page.expect_download() as downloaded:
        menu_action(page, "File", "Save workbook")
    archive = tmp_path / downloaded.value.suggested_filename
    downloaded.value.save_as(archive)
    content = json.loads(archive.read_text(encoding="utf-8"))
    assert "participants" not in content["study"]
    assert "observations" not in content["study"]
    layer(page, "Scores")
    menu_action(page, "File", "Open study")
    with page.expect_file_chooser() as picker:
        page.get_by_role("button", name=re.compile(r"^Open analysis workbook")).click()
    picker.value.set_files(archive)
    expect(atlas(page).get_by_role("button", name="Expression", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    expect(atlas(page).get_by_role("combobox", name="Cell population", exact=True)).to_have_value(
        "CD8 T cells"
    )
    expect(atlas(page).get_by_role("combobox", name="Visit", exact=True)).to_have_value("Week 12")
    expect(
        atlas(page).get_by_role("combobox", name="Gene", exact=True).locator("option:checked")
    ).to_have_text("IFIT1")


@pytest.mark.parametrize("width,height", [(390, 844), (1280, 800)])
def test_atlas_playback_and_result_drawer_fit_viewport(page, width, height):
    from playwright.sync_api import expect

    page.set_viewport_size({"width": width, "height": height})
    layer(page, "Expression")
    select(page, "Visit", "Baseline")
    atlas(page).get_by_role("button", name="Play visits").click()
    expect(atlas(page).get_by_role("combobox", name="Visit", exact=True)).not_to_have_value(
        "Baseline", timeout=5000
    )
    plot = open_plot(page)
    expect(plot).to_be_visible()
    expect(atlas(page).locator(".at-scene")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    atlas(page).get_by_role("button", name="Close results").click()
    expect(plot).not_to_be_visible()


def test_linked_pathway_definition_preserves_recorded_score(page, tmp_path):
    from playwright.sync_api import expect

    csv = tmp_path / "Pathway.csv"
    csv.write_text(
        "participant,arm,visit,population,cells,pathway:Measured set,gene:MYC\n"
        "P1,A,Pre,T,200,3,0\nP2,B,Pre,T,5,7,5\n",
        encoding="utf-8",
    )
    definition = tmp_path / "study.gmt"
    definition.write_text("Measured set\tExample definition\tMYC\tBCL2\n", encoding="utf-8")
    open_csv(page, csv)
    layer(page, "Pathways")
    group = atlas(page).locator('[data-population="T"][data-value]')
    expect(group).to_have_attribute("data-value", "5")
    atlas(page).get_by_text("Gene set", exact=True).click()
    atlas(page).get_by_role("button", name="Link gene set…", exact=True).click()
    dialog = page.get_by_role("dialog", name="Link gene set")
    dialog.locator('input[type="file"]').set_input_files(definition)
    dialog.get_by_role("button", name="Link membership").click()
    atlas(page).get_by_text("Gene set", exact=True).click()
    expect(atlas(page).locator(".at-members")).to_contain_text("MYC")
    expect(atlas(page).locator(".at-members")).to_contain_text("BCL2")
    expect(group).to_have_attribute("data-value", "5")


def test_playback_closes_open_contrast_before_browsing_other_visits(page):
    from playwright.sync_api import expect

    select_population(page)
    layer(page, "Expression")
    select(page, "Visit", "Week 4")
    plot = open_plot(page)
    expect(plot).to_contain_text("Week 4")
    atlas(page).get_by_role("button", name="Play visits").click()
    expect(atlas(page).get_by_role("combobox", name="Visit", exact=True)).to_have_value("Week 12")
    expect(plot).not_to_be_visible()
    # Playback leaves the last applied contrast intact until Plot results is chosen.
    settings = comparison_settings(page)
    expect(settings.get_by_role("combobox", name="Follow-up visit", exact=True)).to_have_value(
        "Week 4"
    )
    settings.get_by_role("button", name="Cancel").click()
    open_plot(page)
    expect(plot).to_contain_text("Week 12")


def test_cluster_area_and_participant_marks_follow_observed_data(page, tmp_path):
    from playwright.sync_api import expect

    csv_path = tmp_path / "Unequal populations.csv"
    csv_path.write_text(
        "participant,arm,visit,population,cells,gene:Marker,pathway:Set,module:Signature\n"
        "P1,A,Pre,T,87,1,-4,3\nP2,A,Pre,T,1,1,4,5\nP3,B,Pre,T,2,,,-2\n"
        "P3,B,Pre,B,10,1,0,1\n"
        "P1,A,Post,T,1,5,9,3\nP3,B,Post,B,98,2,2,-1\nP3,B,Post,NK,1,1,2,1\n",
        encoding="utf-8",
    )
    open_csv(page, csv_path)
    select(page, "Visit", "Pre")
    tags = atlas(page).locator(".sc-atlas-tag")
    t, b, nk = [tags.and_(page.locator(f'[data-population="{p}"]')) for p in ("T", "B", "NK")]
    expect(t).to_have_attribute("data-fraction", "0.9")
    expect(b).to_have_attribute("data-fraction", "0.1")
    expect(nk).to_have_attribute("data-marker-count", "0")
    expect(nk).to_have_attribute("data-area-radius", "0")
    assert float(t.get_attribute("data-area-radius")) ** 2 == pytest.approx(
        9 * float(b.get_attribute("data-area-radius")) ** 2
    )
    assert float(t.get_attribute("data-marker-count")) == pytest.approx(
        9 * float(b.get_attribute("data-marker-count"))
    )

    layer(page, "Pathways")
    select_population(page, "T")
    signal = atlas(page).locator(".at-signal")
    expect(signal.locator(".at-signal-detail")).to_contain_text("2/3")
    expect(signal.locator(".at-signal-number")).to_have_text("0")
    expect(signal.locator(".at-signal-symbols circle")).to_have_count(2)
    ticks = signal.locator(".at-signal-tick")
    assert ticks.all_text_contents() == ["-4", "0", "9"]
    chart = signal.locator(".at-signal-chart")
    chart.press("Home")
    expect(signal.locator(".at-signal-number")).to_have_text("-4")
    chart.press("End")
    expect(signal.locator(".at-signal-number")).to_have_text("4")
    # The zero for B is measured; NK has no participants at this visit.
    b.click()
    expect(signal.locator(".at-signal-symbols circle")).to_have_count(1)
    expect(signal.locator(".at-signal-number")).to_have_text("0")
    select_population(page, "NK")
    expect(signal.locator(".at-signal-empty")).to_be_visible()
    select(page, "Visit", "Post")
    expect(signal.locator(".at-signal-empty")).not_to_be_visible()
    expect(nk).to_have_attribute("data-fraction", "0.01")
    expect(signal.locator(".at-signal-number")).to_have_text("2")
    assert ticks.all_text_contents() == ["-4", "0", "9"]
    select(page, "Atlas arm", "A")
    expect(t).to_have_attribute("data-fraction", "1")
    expect(b).to_have_attribute("data-marker-count", "0")
    expect(signal.locator(".at-signal-empty")).to_be_visible()


def test_deliberate_visit_reaches_file_view_and_pin_without_opening_plot(page, tmp_path):
    from playwright.sync_api import expect

    open_reference_example(page)
    select_population(page)
    layer(page, "Scores")
    label = "Interferon response"
    select(page, "Module score", label)
    select(page, "Visit", "Week 12")
    data = json.loads(page.locator("#dataset").text_content())
    feature = next(f["id"] for f in data["features"] if f["label"] == label)
    reference = next(
        row for row in data["results"]["did|Arm A|Week 12|CD8 T cells"] if row["feature"] == feature
    )
    menu_action(page, "File", "Export results…")
    with page.expect_download() as downloaded:
        page.locator("#resFile").click()
    dest = tmp_path / "results.csv"
    downloaded.value.save_as(dest)
    with dest.open(encoding="utf-8-sig", newline="") as file:
        row = next(row for row in csv.DictReader(file) if row["feature"] == label)
    assert row["visits"] == "Baseline to Week 12"
    assert int(row["n"]) == reference["n"]
    assert float(row["estimate"]) == pytest.approx(reference["estimate"])
    menu_action(page, "Analysis", "Pin contrast")
    menu_action(page, "View", "Results table")
    result = page.get_by_role("row").filter(has=page.get_by_role("rowheader", name=label))
    expect(result.get_by_role("cell").last).to_have_text(str(reference["n"]))
    menu_action(page, "View", "Analysis plot")
    plot = page.locator("#atlasResultMount #effectPlot")
    expect(plot).to_contain_text("Week 12")
    expect(plot.locator(".sce-link")).to_have_count(reference["n"])
    select(page, "Visit", "Week 4")
    menu_action(page, "Analysis", "Pinned contrasts")
    page.get_by_role("button", name=re.compile(r"^Reopen ")).click()
    expect(plot).to_contain_text("Week 12")
    expect(plot.locator(".sce-link")).to_have_count(reference["n"])


def test_switching_observation_unit_uses_cells_or_participants_from_current_subset(page):
    from playwright.sync_api import expect

    select_population(page, "CD8 T cells")
    layer(page, "Expression")
    select(page, "Gene", "GZMB")
    select(page, "Atlas arm", "Arm A")
    study = json.loads(page.locator("#atlasDataset").text_content())
    feature = next(f["id"] for f in study["features"] if f["label"] == "GZMB")
    signal = atlas(page).locator(".at-signal")
    for visit in ("Week 4", "Week 12"):
        select(page, "Visit", visit)
        subset = [
            row
            for row in study["observations"]
            if (row["arm"], row["population"], row["visit"]) == ("Arm A", "CD8 T cells", visit)
        ]
        measured = [r["scores"][feature] for r in subset if r["scores"][feature] is not None]
        signal.get_by_role("button", name="Cell distribution").click()
        expect(signal).to_have_attribute("data-unit", "cells")
        bins = signal.locator(".at-signal-symbols [data-count]")
        counts = bins.evaluate_all("(marks) => marks.map(mark => Number(mark.dataset.count))")
        assert sum(counts) == sum(r["cells"] for r in subset)
        signal.get_by_role("button", name="Participant distribution").click()
        expect(signal.locator(".at-signal-symbols circle")).to_have_count(len(measured))
        chart = signal.locator(".at-signal-chart")
        chart.press("Home")
        observed_min = float(signal.locator(".at-signal-number").inner_text().replace("−", "-"))
        assert observed_min == pytest.approx(min(measured), rel=0.006)


def test_time_course_joins_means_of_participants_measured_at_every_visit(page, tmp_path):
    from playwright.sync_api import expect

    study = tmp_path / "Unbalanced.csv"
    study.write_text(
        "participant,arm,visit,population,cells,pathway:My pathway\n"
        "P1,A,Baseline,T,10,1\nP1,A,Post,T,10,3\n"
        "P2,A,Baseline,T,10,2\nP2,A,Post,T,10,6\n"
        "P3,A,Baseline,T,10,9\n"
        "P4,B,Baseline,T,10,2\nP4,B,Post,T,10,4\n",
        encoding="utf-8",
    )
    open_csv(page, study)
    layer(page, "Pathways")
    select(page, "Pathway", "My pathway")
    select_population(page, "T")
    open_plot(page)
    page.locator("#atlasPlotType").select_option("trajectory")
    counts = page.get_by_role("table", name="Participants measured at each visit")
    expect(counts.get_by_role("columnheader")).to_have_text(
        ["Group", "Baseline", "Post", "Every visit"]
    )
    for arm, cells in (("A", ["3", "2", "2"]), ("B", ["1", "1", "1"])):
        expect(
            counts.get_by_role("row")
            .filter(has=page.get_by_role("rowheader", name=arm, exact=True))
            .get_by_role("cell")
        ).to_have_text(cells)
    surface = page.locator(".cc-surface").filter(has=counts)
    expect(surface.locator(".cc-readout-main")).to_contain_text("4 participants")
    expect(surface.locator(".cc-readout-main")).to_contain_text("3 measured at every visit")
    legend = surface.locator(".cc-legend")
    expect(legend).to_contain_text("Mean at each visit, all measured participants")
    expect(legend).to_contain_text("Mean of participants measured at every visit")
    # Arm A: all measured 4 then 4.5; measured at both visits (P1, P2) 1.5 then 4.5.
    geometry = surface.locator("svg").evaluate(
        """svg => {
            const title = [...svg.querySelectorAll('path > title')]
              .find(node => node.textContent.startsWith('A · Mean of 2 participants'));
            const line = title.parentNode.getAttribute('d').match(/-?[\\d.]+/g).map(Number);
            const markers = [...svg.querySelectorAll('circle[r="4.8"]')]
              .map(node => [Number(node.getAttribute('cx')), Number(node.getAttribute('cy'))]);
            return {line, markers};
        }"""
    )
    x0, y0, x1, y1 = geometry["line"]
    scale = (y0 - y1) / 3
    assert scale > 0
    baseline = next(y for x, y in geometry["markers"] if abs(x - x0) < 0.01)
    post = next(y for x, y in geometry["markers"] if abs(x - x1) < 0.01)
    assert post == pytest.approx(y1, abs=0.02)
    assert baseline == pytest.approx(y1 + 0.5 * scale, abs=0.02)
