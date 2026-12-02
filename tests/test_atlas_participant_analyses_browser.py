"""Compare the embedded worksheet to package fits using the complete native GSE169246 H5AD."""

import csv
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
import test_interactive_atlas as atlas
from scipy.sparse import csr_matrix
from test_interactive_browser import (
    app_menu,
    assert_focused_menu_item_is_readable,
    comparison_settings,
    menu_action,
)

from sctrial.interactive._fit import fit_scores
from sctrial.interactive._study import read_elem

chromium_browser = atlas.browser


def assert_result_text_contrast(frame):
    """Read the rendered foreground and the background behind each visible text node."""
    minimum = frame.locator(".results-layout").evaluate(r"""root => {
      function luminance(rgb) {
        const channels = rgb.match(/[\d.]+/g).slice(0, 3).map(Number).map(n => n / 255)
          .map(c => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
        return channels[0] * 0.2126 + channels[1] * 0.7152 + channels[2] * 0.0722;
      }
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      const ratios = [];
      while (walker.nextNode()) {
        const text = walker.currentNode;
        const el = text.parentElement;
        if (!text.textContent.trim() || !el.checkVisibility()) continue;
        let bg = el;
        while (bg && getComputedStyle(bg).backgroundColor === 'rgba(0, 0, 0, 0)')
          bg = bg.parentElement;
        const foreground = luminance(getComputedStyle(el).color);
        const background = luminance(bg ? getComputedStyle(bg).backgroundColor : 'rgb(255, 255, 255)');
        ratios.push([(Math.max(foreground, background) + 0.05) /
          (Math.min(foreground, background) + 0.05), text.textContent]);
      }
      return ratios.sort((a, b) => a[0] - b[0])[0];
    }""")
    assert minimum[0] >= 4.5, minimum


def participant_means(path, genes, population):
    """Use the exact H5AD layer and every measured cell in the chosen population."""
    with h5py.File(path) as study:
        obs = read_elem(study["obs"])[["participant_id", "arm", "visit", "cell_type"]].copy()
        var = study["var"]
        variables = var[var.attrs["_index"]].asstr()[:].tolist()
        indices = [variables.index(gene) for gene in genes]
        expression = study["layers/log1p_norm"]
        assert expression.attrs["encoding-type"] == "csr_matrix"
        n_vars = expression.attrs["shape"][1]
        offsets = expression["indptr"][:]
        measured = np.empty((len(obs), len(indices)), dtype=np.float64)
        for start in range(0, len(obs), 4096):
            stop = min(len(obs), start + 4096)
            left, right = offsets[start], offsets[stop]
            block = csr_matrix(
                (
                    expression["data"][left:right],
                    expression["indices"][left:right],
                    offsets[start : stop + 1] - left,
                ),
                shape=(stop - start, n_vars),
            )
            measured[start:stop] = block[:, indices].toarray()
    assert len(obs) == 141_553
    obs[genes] = measured
    return (
        obs.loc[obs.cell_type.eq(population)]
        .rename(columns={"participant_id": "participant", "cell_type": "population"})
        .groupby(["participant", "arm", "visit", "population"], observed=True)
        .agg(**{gene: (gene, "mean") for gene in genes}, cells=(genes[0], "size"))
        .reset_index()
    )


def test_complete_h5ad_drives_participant_fits_and_exports(chromium_browser):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_TNBC_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_TNBC_H5AD to the complete native GSE169246 file.")
    path = Path(filename)
    gene = "NKG7"
    genes = [gene, "GZMB"]
    population = "CD8 T cell"
    treated, control = "anti-PDL1+Chemo", "Chemo"
    summary = participant_means(path, genes, population)
    model = {
        "studyId": "reference",
        "features": [{"id": symbol, "label": symbol} for symbol in genes],
        "participants": summary[["participant", "arm"]].drop_duplicates().to_dict("records"),
        "populations": [population],
        "visits": ["Pre", "Post"],
        "unit": "stored log1p expression",
    }
    with atlas.serve() as (server, _), chromium_browser.new_context() as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        settings = page.get_by_role("dialog", name="Review your study")
        settings.locator("[data-im=geneCatalog]").select_option("manual")
        settings.locator("[data-im=signalOptions]").evaluate("node => node.open = true")
        for symbol in genes:
            settings.get_by_label("Find a gene", exact=True).fill(symbol)
            settings.get_by_role("button", name="Add gene").click()
        settings.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        original_document = page.evaluate("performance.timeOrigin")
        go = page.get_by_role("button", name="Participants", exact=True)
        frame = page.frame_locator('iframe[title="Participant analyses"]')
        for section in ("Populations", "Gene expression", "Pathways"):
            page.get_by_role("button", name=section, exact=True).click()
            go.click()
            expect(frame.locator("#studyName")).to_contain_text(atlas.default_title(path), timeout=120_000)
            assert len(ctx.pages) == 1
            assert page.evaluate("performance.timeOrigin") == original_document

        # A menu opened with the pointer puts focus on its first item, which stays readable
        # on the dark page; the actions of an analysis sheet open the same way.
        app_menu(frame, "View")
        assert_focused_menu_item_is_readable(frame.locator('[role="menu"] .am-item').first, True)
        page.keyboard.press("Escape")
        frame.locator(".sheet-link").first.hover()
        frame.locator(".sheet-more").first.click()
        assert_focused_menu_item_is_readable(frame.locator(".sheet-menu-item").first, True)
        page.keyboard.press("Escape")

        def export(button_id):
            menu_action(frame, "File", "Export results…")
            with page.expect_download() as event:
                frame.locator("#" + button_id).click()
            download = event.value
            text = download.path().read_text()
            download.delete()
            return text

        for design, arm, reference in (
            ("did", treated, control),
            ("did", control, treated),
            ("paired", treated, ""),
            ("cross", treated, control),
        ):
            dialog = comparison_settings(frame)
            dialog.get_by_role("combobox", name="Study design").select_option(design)
            dialog.locator("[data-setting=arm]").select_option(arm)
            if design != "cross":
                dialog.locator("[data-setting=baseline]").select_option("Pre")
            dialog.locator("[data-setting=visit]").select_option("Post")
            dialog.locator("[data-setting=population]").select_option(population)
            dialog.locator("[data-setting=feature]").select_option(label=gene)
            dialog.get_by_role("button", name="Apply changes").click()
            menu_action(frame, "View", "Analysis plot")
            effect = frame.locator("#effectPlot")
            expect(effect.locator(".sce-ci")).to_be_visible(timeout=90_000)
            request = {
                "design": design,
                "arm": arm,
                "reference": reference,
                "baseline": "Pre",
                "visit": "Post",
                "population": population,
            }
            results = fit_scores(model, summary, request)["rows"]
            rows = {r["feature"]: r for r in csv.DictReader(export("resFile").splitlines())}
            assert rows.keys() == set(genes)
            for result in results:
                row = rows[result["id"]]
                assert row["design"] == design and row["first_group"] == arm
                assert row["population"] == population and int(row["n"]) == result["n"]
                for key, statistic in (
                    ("estimate", "estimate"),
                    ("ci_lower", "lo"),
                    ("ci_upper", "hi"),
                    ("p", "p"),
                    ("fdr", "q"),
                ):
                    assert float(row[key]) == pytest.approx(result[statistic], rel=2e-6, abs=1e-8)

        settings_file = json.loads(export("setFile"))
        assert settings_file["design"] == "cross" and settings_file["population"] == population
        assert settings_file["orderedGroups"] == [treated, control]
        exported = list(csv.DictReader(export("obsFile").splitlines()))
        at_post = summary.loc[summary.visit.eq("Post")].set_index("participant")
        assert len(exported) == len(at_post)
        for entry in exported:
            measured = at_post.loc[entry["participant"]]
            assert int(entry["cells"]) == measured.cells
            for symbol in genes:
                assert float(entry["gene:" + symbol]) == pytest.approx(measured[symbol], rel=2e-6)
        assert json.loads(export("saveWorkbook"))

        view = frame.get_by_role("combobox", name="Result figure")
        for kind, target in [
            ("trajectory", "#plot"),
            ("changes", "#plot"),
            ("measurements", "#participantMatrix"),
        ]:
            view.select_option(kind)
            expect(frame.locator(target)).to_be_visible()
        menu_action(frame, "View", "Participant register")
        expect(frame.locator("#atlasResultMount")).to_contain_text("P005")
        menu_action(frame, "View", "Results table")
        expect(frame.locator(".result-head")).to_contain_text(population)
        expect(frame.locator(".result-head")).to_contain_text(
            "Participant-level ordinary least squares"
        )
        expect(frame.locator(".result-head")).to_contain_text(f"{treated} − {control} at Post")
        expect(frame.locator(".result-detail h2")).to_have_text(f"{gene} · {population}")
        expect(frame.locator(".results-table tbody .result-unit")).to_have_text(
            ["stored log1p expression"] * len(genes)
        )
        page.mouse.move(0, 0)
        assert_result_text_contrast(frame)
        for selector in ("tr.chosen-feature", "tr:not(.chosen-feature)"):
            frame.locator(".results-table tbody " + selector).hover()
            assert_result_text_contrast(frame)
        page.get_by_role("button", name="Gene expression", exact=True).click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path))
        expect(page.get_by_role("button", name="Open a study with expression")).to_have_count(0)
        assert not errors


def test_fraction_estimates_keep_population_direction_and_units(chromium_browser, tmp_path):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_TNBC_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_TNBC_H5AD to the complete native GSE169246 file.")
    path = Path(filename)
    with h5py.File(path) as study:
        obs = read_elem(study["obs"])
    assert len(obs) == 141_553
    groups = [obs.arm, obs.participant_id, obs.visit]
    first, second = "anti-PDL1+Chemo", "Chemo"
    with atlas.serve() as (server, _), chromium_browser.new_context() as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(path)
        review = page.get_by_role("dialog", name="Review your study")
        review.locator("[data-im=geneCatalog]").select_option("manual")
        review.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.get_by_role("button", name="Participants", exact=True).click()
        frame = page.frame_locator('iframe[title="Participant analyses"]')
        expect(frame.locator("#studyName")).to_contain_text(atlas.default_title(path), timeout=120_000)
        for population in ("CD8 T cell", "B cell"):
            dialog = comparison_settings(frame)
            dialog.locator("[data-setting=population]").select_option(population)
            dialog.locator("[data-setting=arm]").select_option(first)
            dialog.get_by_role("button", name="Apply changes").click()
            menu_action(frame, "View", "Analysis plot")
            expect(frame.locator(".sce-summary h3")).to_have_text(
                "Difference in change · Percentage points"
            )
            expect(frame.locator(".sce-subtitle")).to_have_text("Percentage of captured cells")
            menu_action(frame, "View", "Results table")
            expect(frame.locator(".result-head")).to_contain_text(
                f"Feature estimates · {population}"
            )
            expect(frame.locator(".result-head")).to_contain_text(
                f"(Post − Pre in {first}) − (Post − Pre in {second})"
            )
            detail = frame.locator(".result-detail")
            expect(detail.locator("h2")).to_have_text(f"Cell fraction · {population}")
            fractions = obs.cell_type.eq(population).groupby(groups, observed=True).mean().unstack()
            changes = 100 * (fractions.Post - fractions.Pre)
            by_arm = changes.groupby(level="arm", observed=True)
            expected = by_arm.mean()[first] - by_arm.mean()[second]
            counts = by_arm.count()
            expect(detail).to_contain_text(
                f"{counts[first]} in {first} · {counts[second]} in {second}"
            )
            with page.expect_download() as event:
                frame.get_by_role("button", name="Export CSV", exact=True).click()
            (row,) = csv.DictReader(event.value.path().read_text().splitlines())
            assert row["population"] == population and row["unit"] == "Percentage points"
            assert float(row["estimate"]) == pytest.approx(expected)
            displayed = frame.locator(".chosen-feature .result-number").first.inner_text()
            assert float(displayed.replace("−", "-")) == pytest.approx(expected, abs=0.005)

        # Reopen the exported participant measurements through the descriptive CSV path.
        menu_action(frame, "File", "Export results…")
        with page.expect_download() as event:
            frame.locator("#obsFile").click()
        measurements = tmp_path / "participant-measurements.csv"
        event.value.save_as(measurements)
        menu_action(frame, "File", "Open study")
        frame.locator("#csvFile").set_input_files(measurements)
        expect(page.locator("#atlasTitle")).to_have_text(measurements.stem)
        expect(page.locator("#sourceLabel")).to_have_text("Participant-summary CSV")
        expect(frame.locator("#studyName")).to_be_visible()
        expect(frame.locator("#studyName")).to_contain_text(measurements.stem)
        expect(page.locator("#participantOutcomes")).to_be_hidden()
        dialog = comparison_settings(frame)
        dialog.locator("[data-setting=arm]").select_option(first)
        dialog.get_by_role("button", name="Apply changes").click()
        menu_action(frame, "View", "Results table")
        expect(frame.locator(".result-head")).to_contain_text("Descriptive contrasts · B cell")
        expect(frame.locator(".result-unit")).to_have_text("Percentage points")
        expect(frame.locator(".result-detail")).to_contain_text("Percentage of captured cells")
        observed = frame.locator(".chosen-feature .result-number").first.inner_text()
        assert float(observed.replace("−", "-")) == pytest.approx(expected, abs=0.005)
        expect(page.locator("#sessionSaveStatus")).to_have_attribute("data-session-state", "saved")
        page.reload()
        expect(frame.locator("#studyName")).to_contain_text(measurements.stem, timeout=60_000)
        expect(frame.locator(".result-detail")).to_contain_text("Percentage of captured cells")


@pytest.mark.parametrize("launcher", [False, True], ids=["upload", "launcher"])
def test_h5ad_without_recorded_visits_opens_and_restores_participant_analyses(
    chromium_browser, launcher
):
    """All 1,872 cells in the nine GSE143791 bone-metastasis tumor specimens."""
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_KFOURY_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_KFOURY_H5AD to the original GSE143791 tumor stroma H5AD.")
    path = Path(filename)
    with h5py.File(path) as source:
        obs = read_elem(source["obs"])
    assert len(obs) == 1872 and obs.organ.nunique() == 9
    recorded = obs.groupby("organ", observed=True).pct_counts_mt.agg(["mean", "size"])
    with (
        atlas.serve(path if launcher else None) as (server, requests),
        chromium_browser.new_context() as ctx,
    ):
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(server.origin)
        if not launcher:
            page.get_by_role("button", name="Open H5AD").click()
            page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        review = page.get_by_role("dialog", name="Review your study")
        review.locator("[data-im=advanced]").evaluate("el => el.open = true")
        for role, column in (
            ("participant", "organ"),
            ("arm", ""),
            ("visit", ""),
            ("population", ""),
            ("embedding", ""),
        ):
            review.locator(f"[data-im={role}]").select_option(column)
        expect(review.get_by_role("button", name="Explore study")).to_be_disabled()
        review.get_by_role("button", name="Open participant analyses").click()
        frame = page.frame_locator('iframe[title="Participant analyses"]')
        expect(frame.locator("#studyName")).to_contain_text(atlas.default_title(path), timeout=90_000)
        expect(page.get_by_role("button", name="Gene expression", exact=True)).to_be_disabled()
        initial = comparison_settings(frame)
        expect(
            initial.get_by_role("combobox", name="Outcome").locator("option:checked")
        ).to_have_text("Captured cells")
        initial.get_by_role("button", name="Cancel").click()
        page.locator("#participantOutcomes summary").click()
        page.locator("#participantKind").select_option("score")
        page.locator("#participantSearch").fill("pct_counts_mt")
        page.locator("#participantFeatureForm button").click()

        def verify_measurements(selected_outcome):
            dialog = comparison_settings(frame)
            design = dialog.get_by_role("combobox", name="Study design")
            expect(design).to_have_value("observe")
            expect(design.locator("option:checked")).to_have_text("Participant mean across pooled cells")
            expect(dialog.locator("[data-setting=visit] option:checked")).to_have_text(
                "Visit not mapped"
            )
            outcome = dialog.get_by_role("combobox", name="Outcome")
            expect(outcome.locator("option")).to_have_count(2)
            assert set(outcome.locator("option").all_text_contents()) == {"Captured cells", "pct_counts_mt"}
            expect(outcome.locator("option:checked")).to_have_text(selected_outcome)
            outcome.select_option(label="pct_counts_mt")
            dialog.get_by_role("button", name="Apply changes").click()
            menu_action(frame, "File", "Export results…")
            with page.expect_download() as event:
                frame.locator("#obsFile").click()
            rows = list(csv.DictReader(event.value.path().read_text().splitlines()))
            event.value.delete()
            assert {r["participant"] for r in rows} == set(recorded.index)
            assert sum(int(r["cells"]) for r in rows) == len(obs)
            for row in rows:
                expected = recorded.loc[row["participant"]]
                assert int(row["cells"]) == expected["size"]
                assert float(row["pct_counts_mt"]) == pytest.approx(expected["mean"], rel=2e-6)

        verify_measurements("Captured cells")
        expect(page.locator("#sessionSaveStatus")).to_have_attribute(
            "data-session-state", "saved", timeout=60_000
        )
        page.reload()
        expect(frame.locator("#studyName")).to_contain_text(atlas.default_title(path), timeout=90_000)
        verify_measurements("pct_counts_mt")
        if launcher:
            assert any(
                method == "GET" and url.startswith("/local/h5ad") and code == 206
                for method, url, code in requests
            )
        assert not errors
