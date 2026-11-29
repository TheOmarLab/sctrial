"""Verify heatmap run identity and independent column selection on repeated paired GSEA."""

import csv
import json
import os
import re
from pathlib import Path

import pytest
import test_interactive_atlas as atlas
from test_atlas_h5ad_export_browser import menu_results, open_study, run_gsea, save_study

chromium_browser = atlas.browser


def test_repeated_overall_runs_are_distinct_optional_heatmap_columns(chromium_browser, tmp_path):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        open_study(page, Path(filename))
        page.locator("#openGsea").click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        dialog.locator("[data-gs=analysisScope]").select_option("overall")
        dialog.locator("[data-gs=collection]").select_option("Hs:h.all")
        dialog.locator("[data-gs=settings]").evaluate("el => el.open = true")
        dialog.locator("[data-gs=permutations]").fill("64")
        dialog.locator("[data-gs=run]").click()
        expect(dialog.locator("[data-gs=result]")).to_be_visible(timeout=150_000)
        with page.expect_download() as event:
            dialog.locator("[data-gs=export]").click()
        download = event.value
        with download.path().open() as stream:
            first_table = {r["pathway_id"]: r for r in csv.DictReader(stream, delimiter="\t")}
        download.delete()
        dialog.get_by_role("button", name="Close GSEA").click()
        (first,) = menu_results(page)
        term = next(k for k, row in first_table.items() if row["NES"] and float(row["NES"]) < 0)
        choice = json.dumps(["gsea", first, term], separators=(",", ":"))
        page.locator("#firstPathway:visible, #resultTerm:visible").first.select_option(choice)
        chart = page.locator("#resultBars")
        second_table = run_gsea(page)
        first_and_second = menu_results(page)
        (second,) = set(first_and_second) - {first}
        page.locator("#firstPathway:visible, #resultTerm:visible").first.select_option(choice)
        chart.get_by_role("button", name="Heatmap", exact=True).click()
        headers = chart.locator("thead th[data-ep-record]")

        def verify_columns(*ids):
            expect(headers).to_have_count(len(ids))
            assert {h.get_attribute("data-ep-record") for h in headers.all()} == set(ids)
            for rid, rows in ((first, first_table), (second, second_table)):
                if rid not in ids:
                    continue
                header = headers.locator(f'xpath=self::*[@data-ep-record="{rid}"]')
                expect(header).to_contain_text("Post − Pre")
                expect(header).to_contain_text(rid.removeprefix("gsea-")[:8])
                values = chart.locator(f'tbody button[data-ep-record="{rid}"]')
                expect(values.first).to_be_visible()
                for value in values.all():
                    pathway = value.get_attribute("data-ep-term")
                    assert float(value.get_attribute("data-ep-nes")) == float(rows[pathway]["NES"])

        verify_columns(first)
        chart.locator("[data-ep-control=choose]").click()
        options = chart.get_by_role("group", name="Heatmap columns")
        check1 = options.get_by_role("checkbox", name=re.compile(first[5:13]))
        check2 = options.get_by_role("checkbox", name=re.compile(second[5:13]))
        expect(check1).to_be_checked()
        expect(check2).not_to_be_checked()
        check2.focus()
        check2.press("Space")
        verify_columns(first, second)
        expect(check2).to_be_focused()
        check1.uncheck()
        verify_columns(second)
        check2.uncheck()
        expect(chart.locator(".ep-empty")).to_contain_text("Select a saved run")
        check1.check()
        verify_columns(first)
        # Choosing a comparison axis should select one run per distinct reported level.
        chart.locator("[data-ep-control=group]").select_option("contrast")
        expect(headers).to_have_count(1)
        check2.check()
        expect(headers).to_have_count(2)
        assert len(set(headers.all_text_contents())) == 2
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        saved = save_study(page, tmp_path / "repeated")
        page.reload()
        open_study(page, saved)
        page.locator("#firstPathway:visible, #resultTerm:visible").first.select_option(choice)
        chart.get_by_role("button", name="Heatmap", exact=True).click()
        verify_columns(first)
        chart.locator("[data-ep-control=choose]").click()
        check2.check()
        verify_columns(first, second)
        for header in headers.all():
            expect(header).to_contain_text("Saved run")
        assert not errors


def test_compare_runs_by_recorded_h5ad_field(chromium_browser, tmp_path):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        open_study(page, Path(filename))
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        by_level = {}
        tables = {}
        # Independently counted across all native observations of complete participants.
        paired_counts = {
            "All values": (11, 7866, 15025),
            "no": (11, 6799, 13339),
            "yes": (11, 1067, 1686),
        }
        for level, counts in paired_counts.items():
            if level != "All values":
                page.locator("[data-layer=composition]").click()
                page.get_by_label("Browse by").select_option("obs:CyclingBinary")
                page.locator("#contrastStops").get_by_role("button", name=level, exact=True).click()
                page.locator("[data-layer=pathway]").click()
            page.locator("#openGsea").click()
            dialog.locator("[data-gs=analysisScope]").select_option("overall")
            if level != "All values":
                expect(dialog.locator("[data-gs=scope]")).to_contain_text("CyclingBinary")
            dialog.locator("[data-gs=collection]").select_option("Hs:h.all")
            dialog.locator("[data-gs=settings]").evaluate("el => el.open = true")
            dialog.locator("[data-gs=permutations]").fill("64")
            dialog.locator("[data-gs=run]").click()
            expect(dialog.locator("[data-gs=result]")).to_be_visible(timeout=150_000)
            with page.expect_download() as event:
                dialog.locator("[data-gs=export]").click()
            download = event.value
            with download.path().open() as stream:
                rows = {row["pathway_id"]: row for row in csv.DictReader(stream, delimiter="\t")}
            download.delete()
            dialog.get_by_role("button", name="Close GSEA").click()
            assert {
                (
                    int(r["paired_participants"]),
                    int(r["reference_cells"]),
                    int(r["comparison_cells"]),
                )
                for r in rows.values()
            } == {counts}
            (identifier,) = set(menu_results(page)) - set(tables)
            tables[identifier] = rows
            by_level[level] = identifier
        term = next(
            k for k in tables[by_level["All values"]] if all(k in t for t in tables.values())
        )
        root = page.locator("#resultBars")

        def check_columns():
            afile = json.dumps(["gsea", by_level["All values"], term], separators=(",", ":"))
            page.locator("#firstPathway:visible, #resultTerm:visible").first.select_option(afile)
            root.get_by_role("button", name="Heatmap", exact=True).click()
            root.locator("[data-ep-control=group]").select_option("obs:CyclingBinary")
            headers = root.locator("thead th[data-ep-record]")
            expect(headers).to_have_count(3)
            assert {
                header.locator(".ep-heat-heading").inner_text(): header.get_attribute(
                    "data-ep-record"
                )
                for header in headers.all()
            } == by_level
            measured = root.locator("tbody button[data-ep-term]")
            expect(measured).to_have_count(root.locator("tbody tr").count() * 3)
            for item in measured.all():
                rid = item.get_attribute("data-ep-record")
                row = tables[rid][item.get_attribute("data-ep-term")]
                assert float(item.get_attribute("data-ep-nes")) == float(row["NES"])

        check_columns()
        saved = save_study(page, tmp_path / "field-runs")
        page.reload()
        open_study(page, saved)
        check_columns()
