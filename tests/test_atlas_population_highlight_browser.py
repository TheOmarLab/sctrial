"""Verify cell selection and restoration against the rendered, full GSE169246 maps."""

import base64
import io
import os
import re
from pathlib import Path

import numpy as np
import pytest
import test_interactive_atlas as atlas
from PIL import Image

chromium_browser = atlas.browser

# Record text actually drawn on the annotation canvas so a real label can be clicked at
# its displayed coordinates regardless of font metrics and the chosen map dimensions.
LABEL_POSITIONS = """
const draw = CanvasRenderingContext2D.prototype.fillText;
CanvasRenderingContext2D.prototype.fillText = function(label, x, y, ...args) {
  if (this.canvas.parentElement?.id === "field" && this.canvas.hasAttribute("aria-hidden")) {
    (window.populationLabelPositions ||= {})[label] = {x: x + 3, y};
  }
  return draw.call(this, label, x, y, ...args);
};
"""
# Measure the cell layer. Text, camera controls and tooltips are separate overlays.
HIDE_CONTROLS = """
#field > [aria-hidden=true], .field-label, .camera-tools, #coordinateReadout,
#cellTip, #pathwaySwitch, #focus { visibility: hidden !important; }
"""


def rendered_cells(canvas):
    canvas.page.mouse.move(1, 1)
    canvas.page.evaluate(
        "new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )
    # A fractional page position can add a row to the screenshot of a facet
    # even though its bitmap is unchanged. Compare its painted pixels directly.
    facet_pixels = canvas.evaluate("""canvas => {
        const panel = canvas.closest(".mv-panel");
        if (!panel) return null;
        const copy = document.createElement("canvas");
        copy.width = canvas.width;
        copy.height = canvas.height;
        const ctx = copy.getContext("2d");
        ctx.fillStyle = getComputedStyle(panel).backgroundColor;
        ctx.fillRect(0, 0, copy.width, copy.height);
        ctx.drawImage(canvas, 0, 0);
        return copy.toDataURL().split(",")[1];
    }""")
    if facet_pixels is None:
        raw = canvas.screenshot(animations="disabled", style=HIDE_CONTROLS)
    else:
        raw = base64.b64decode(facet_pixels)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.int16)


def bright_colors(rgb):
    return (rgb.max(axis=2) > 105) & (np.ptp(rgb, axis=2) > 50)


def colored_cell(rgb):
    h, w = rgb.shape[:2]
    y, x = np.nonzero(bright_colors(rgb))
    point = np.argmin((x - w * 0.50) ** 2 + (y - h * 0.51) ** 2)
    return {"x": int(x[point]), "y": int(y[point])}


def blank_location(rgb):
    # Empty gutters on the fitted TNBC embedding, above the legends and outside labels.
    h, w = rgb.shape[:2]
    return {"x": round(w * 0.09), "y": round(h * 0.22)}


def check_fade(before, focused):
    assert before.shape == focused.shape
    colored_before = bright_colors(before)
    colored_after = bright_colors(focused)
    assert colored_before.sum() > 100
    assert colored_after.sum() >= 3
    assert colored_after.sum() < 0.90 * colored_before.sum(), (
        int(colored_before.sum()),
        int(colored_after.sum()),
    )
    # Formerly saturated points remain visible in the muted blue-gray palette.
    muted = (focused[:, :, 1] > 35) & (np.ptp(focused, axis=2) < 45)
    assert (colored_before & ~colored_after & muted).sum() > 15


def check_restored(before, restored):
    colored = bright_colors(before)
    assert bright_colors(restored).sum() == pytest.approx(colored.sum(), rel=0.015)
    assert (np.abs(before - restored).max(axis=2)[colored] <= 3).mean() > 0.98


def test_full_tnbc_map_highlight_and_clear_across_layers_and_facets(chromium_browser):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_TNBC_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_TNBC_H5AD to the complete GSE169246 H5AD.")
    path = Path(filename)
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(
            reduced_motion="reduce", viewport={"width": 1440, "height": 940}, device_scale_factor=1
        ) as ctx,
    ):
        ctx.add_init_script(LABEL_POSITIONS)
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        settings = page.get_by_role("dialog", name="Review your study")
        settings.locator("[data-im=geneCatalog]").select_option("manual")
        settings.locator("[data-im=catalog]").select_option("reactome")
        settings.locator("[data-im=signalOptions] summary").click()
        settings.get_by_label("Find a gene", exact=True).fill("GZMB")
        settings.get_by_role("button", name="Add gene").click()
        settings.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.locator("#choosePop").click()
        page.locator("#popList").get_by_role("button", name="All cell types", exact=True).click()
        nav = page.get_by_role("group", name="Browse study contrasts")
        arm = nav.get_by_role("combobox", name="Arm filter")
        arm.select_option(label="Chemo")
        arm_id = arm.input_value()
        canvas = page.locator("#map")

        def selected_counts():
            return canvas.evaluate("el => [el.dataset.visiblePre, el.dataset.visiblePost]")

        initial_counts = selected_counts()
        assert all(int(count) > 1000 for count in initial_counts)
        expect(page.locator("#visitBadge")).to_have_text("Pre")

        for layer in ("Populations", "Gene expression", "Pathways"):
            page.get_by_role("button", name=layer, exact=True).click()
            if layer == "Pathways":
                if page.locator("#archiveExpression").is_visible():
                    page.locator("#archiveExpression").click()
                page.locator("#firstPathway").select_option(index=1)
                page.get_by_role("button", name="Cell map", exact=True).click()
                expect(page.locator("#fieldLegend")).to_contain_text("Interferon", timeout=120_000)
            elif layer == "Gene expression":
                expect(page.locator("#fieldLegend")).to_contain_text("GZMB")
            before = rendered_cells(canvas)
            if layer == "Populations":
                page.wait_for_function("window.populationLabelPositions?.['B cell']")
                canvas.click(position=page.evaluate("window.populationLabelPositions['B cell']"))
                expect(page.locator("#popName")).to_have_text("B cell")
            else:
                canvas.click(position=colored_cell(before))
            expect(canvas).to_have_attribute("data-highlighted-population", re.compile(".+"))
            check_fade(before, rendered_cells(canvas))
            canvas.click(position=blank_location(before))
            expect(canvas).to_have_attribute("data-highlighted-population", "")
            expect(page.locator("#popName")).to_have_text("All cell types")
            check_restored(before, rendered_cells(canvas))
            expect(arm).to_have_value(arm_id)
            assert selected_counts() == initial_counts

        page.get_by_role("button", name="Populations", exact=True).click()
        page.locator("#reference").click()
        expect(canvas).to_have_attribute("data-lens-inside", "post")
        before = rendered_cells(canvas)
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("B cell", exact=True)).click()
        highlight = canvas.get_attribute("data-highlighted-population")
        assert highlight
        lens_count = canvas.get_attribute("data-lens-cells")
        canvas.click(position=colored_cell(before))
        expect(canvas).not_to_have_attribute("data-lens-cells", lens_count)
        expect(canvas).to_have_attribute("data-highlighted-population", highlight)
        canvas.click(position=blank_location(before))
        expect(canvas).to_have_attribute("data-highlighted-population", highlight)
        check_fade(before, rendered_cells(canvas))
        # Escape clears focus while the lens stays at its new location.
        canvas.press("Escape")
        expect(canvas).to_have_attribute("data-highlighted-population", "")
        expect(canvas).to_have_attribute("data-lens-inside", "post")
        expect(page.locator("#reference")).to_have_attribute("aria-pressed", "true")
        assert selected_counts() == initial_counts
        refocused = rendered_cells(canvas)
        assert bright_colors(refocused).sum() > 0.85 * bright_colors(before).sum()
        page.locator("#reference").click()

        nav.get_by_role("button", name="Side by side", exact=True).click()
        facets = page.locator(".mv-panel .mv-plot-box canvas")
        expect(facets).to_have_count(2)
        counts = page.locator(".mv-panel-count").all_text_contents()
        for layer in ("Populations", "Gene expression", "Pathways"):
            page.get_by_role("button", name=layer, exact=True).click()
            if layer != "Populations":
                feature = "GZMB" if layer == "Gene expression" else "Interferon"
                expect(page.locator("#facetMaps [data-mv=legend]")).to_contain_text(
                    feature, timeout=120_000
                )
            before = [rendered_cells(facet) for facet in facets.all()]
            facets.first.click(position=colored_cell(before[0]))
            expect(facets.first).to_have_attribute("data-highlighted-population", re.compile(".+"))
            population = facets.first.get_attribute("data-highlighted-population")
            for i, facet in enumerate(facets.all()):
                expect(facet).to_have_attribute("data-highlighted-population", population)
                check_fade(before[i], rendered_cells(facet))
            facets.first.click(position=blank_location(before[0]))
            for i, facet in enumerate(facets.all()):
                expect(facet).to_have_attribute("data-highlighted-population", "")
                check_restored(before[i], rendered_cells(facet))
            assert page.locator(".mv-panel-count").all_text_contents() == counts
            expect(arm).to_have_value(arm_id)
        # Clearing a focused cell type also preserves an explicit cell-type subset.
        page.get_by_role("button", name="Populations", exact=True).click()
        nav.get_by_role("button", name="Single", exact=True).click()
        page.get_by_role("button", name="Map views").click()
        settings = page.get_by_role("dialog", name="Map views")
        settings.get_by_role("button", name="Clear cell types").click()
        for label in ("B cell", "CD8 T cell"):
            settings.get_by_role("checkbox", name=label, exact=True).check()
        settings.get_by_role("button", name="Apply views").click()
        restricted_counts = selected_counts()
        assert all(0 < int(n) < int(all_n) for n, all_n in zip(restricted_counts, initial_counts))
        before = rendered_cells(canvas)
        legend = page.locator("#fieldLegend")
        b_cell = legend.get_by_role("button", name="B cell", exact=True)
        b_cell.focus()
        b_cell.press("Enter")
        expect(b_cell).to_be_focused()
        expect(page.locator("#popName")).to_have_text("B cell")
        legend.get_by_role("button", name="Hide legend").click()
        expect(b_cell).to_be_hidden()
        expect(page.locator("#popName")).to_have_text("B cell")
        assert selected_counts() == restricted_counts
        legend.get_by_role("button", name="Show legend").click()
        expect(b_cell).to_have_attribute("aria-pressed", "true")
        check_fade(before, rendered_cells(canvas))
        canvas.click(position=blank_location(before))
        expect(canvas).to_have_attribute("data-highlighted-population", "")
        check_restored(before, rendered_cells(canvas))
        expect(arm).to_have_value(arm_id)
        assert selected_counts() == restricted_counts
        page.get_by_role("button", name="Map views").click()
        expect(settings.locator("[data-mv=populations] input:checked")).to_have_count(2)
        for label in ("B cell", "CD8 T cell"):
            expect(settings.get_by_role("checkbox", name=label, exact=True)).to_be_checked()
        assert not errors
