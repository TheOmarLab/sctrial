"""Check graphical progress against real ranking and enrichment work on the complete AML H5AD."""

import json
import os
import re
from pathlib import Path

import pytest
import test_interactive_atlas as atlas
from test_atlas_h5ad_export_browser import menu_results, open_study

chromium_browser = atlas.browser


def watch_progress(dialog, cancel_stage=None):
    # The worker can finish a stage between two Playwright observations. Record the
    # rendered UI in the browser, without delaying the worker or changing its input.
    dialog.evaluate(
        """(el, cancelStage) => {
            el.progressObserver?.disconnect();
            el.progressHistory = [];
            const read = (node, name) => node.querySelector('[data-scan="' + name + '"]').textContent;
            const observer = new MutationObserver(() => {
                const card = el.querySelector('section.im-progress');
                if (!card?.getClientRects().length) return;
                const bar = card.querySelector('progress');
                const frame = {
                    stage: read(card, 'stage'), scope: read(card, 'file'),
                    scopeIndex: read(card, 'scopeIndex'), number: read(card, 'number'),
                    detail: read(card, 'detail'),
                    value: bar.getAttribute('value'), max: bar.max,
                    width: card.getBoundingClientRect().width,
                    viewport: document.documentElement.clientWidth
                };
                if (JSON.stringify(frame) !== JSON.stringify(el.progressHistory.at(-1))) {
                    el.progressHistory.push(frame);
                }
                if (frame.stage === cancelStage) {
                    observer.disconnect();
                    el.querySelector('[data-gs=run]').click();
                }
            });
            observer.observe(el, {attributes:true, characterData:true, childList:true, subtree:true});
            el.progressObserver = observer;
        }""",
        cancel_stage,
    )


def completed_history(dialog):
    from playwright.sync_api import expect

    expect(dialog.locator("section.im-progress")).to_be_hidden()
    history = dialog.evaluate(
        "el => { el.progressObserver.disconnect(); return el.progressHistory }"
    )
    assert history, "The running analysis never displayed a graphical progress indicator."
    for frame in history:
        assert 0 < frame["width"] <= frame["viewport"]
        if frame["value"] is not None:
            value = float(frame["value"])
            assert 0 <= value <= frame["max"] == 100
            assert frame["number"] == f"{value:g}%"
            counts = re.fullmatch(r"([\d,]+) of ([\d,]+) .+ processed\.", frame["detail"])
            assert counts, frame
            done, total = (int(v.replace(",", "")) for v in counts.groups())
            assert 0 <= done <= total
            assert value == 100 * done // total
        else:
            assert frame["number"] == ""
    return history


def test_graphical_progress_for_single_redo_and_batch(chromium_browser):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(
            viewport={"width": 390, "height": 844}, reduced_motion="reduce"
        ) as ctx,
    ):
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        open_study(page, Path(filename))
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("CTL", exact=True)).click()
        page.locator("#openGsea").click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        run = dialog.locator("[data-gs=run]")
        status = dialog.locator("[data-gs=progress]")
        dialog.locator("[data-gs=collection]").select_option("Hs:h.all")
        dialog.locator("[data-gs=settings]").evaluate("el => el.open = true")
        dialog.locator("[data-gs=permutations]").fill("64")
        watch_progress(dialog)
        run.click()
        expect(status).to_contain_text("50 tested pathways", timeout=150_000)
        frames = completed_history(dialog)
        assert {f["stage"] for f in frames} >= {"Reading expression", "Swapping paired visits"}
        assert all("CTL" in f["scope"] for f in frames)
        values = [
            float(f["value"])
            for f in frames
            if f["stage"] == "Reading expression" and f["value"] is not None
        ]
        assert len(set(values)) > 1 and values == sorted(values)
        # The H5AD has 1,000 CTLs from 11 complete participant pairs and 19,296 features.
        reads = [f["detail"] for f in frames if f["stage"] == "Reading expression"]
        assert all("of 19,296,000 matrix entries" in detail for detail in reads)
        swaps = [f["detail"] for f in frames if f["stage"] == "Swapping paired visits"]
        assert all("of 64 assignments" in detail for detail in swaps)
        dialog.get_by_role("button", name="Close GSEA").click()
        records = menu_results(page)
        assert len(records) == 1
        ((run_id, terms),) = records.items()
        page.locator("#firstPathway").select_option(
            json.dumps(["gsea", run_id, next(iter(terms))], separators=(",", ":"))
        )

        # Cancel a redo from the actual swap stage, after the ranking is available.
        page.locator("#redoEnrichment").click()
        expect(dialog.locator("[data-gs=permutations]")).to_have_value("64")
        watch_progress(dialog, cancel_stage="Swapping paired visits")
        run.click()
        expect(status).to_contain_text("Run canceled.", timeout=150_000)
        frames = completed_history(dialog)
        assert frames[-1]["stage"] == "Swapping paired visits"
        assert len(menu_results(page)) == 1

        # This annotation has no eligible matched participants in the original AML file.
        dialog.locator("[data-gs=analysisScope]").select_option("both")
        dialog.locator("[data-gs=populationPicker]").evaluate("el => el.open = true")
        dialog.locator("[data-gs=clearSelected]").click()
        picker = dialog.locator("[data-gs=populationList]")
        for label in ("CTL", "Missing population label"):
            dialog.get_by_role("searchbox", name="Search cell types").fill(label)
            picker.get_by_role("checkbox", name=label, exact=True).check()
        dialog.locator("[data-gs=populationPicker]").evaluate("el => el.open = false")
        dialog.locator("[data-gs=model]").select_option("preranked")
        watch_progress(dialog)
        run.click()
        expect(status).to_contain_text("2 of 3 analyses completed", timeout=150_000)
        frames = completed_history(dialog)
        for position, name in enumerate(("Overall", "CTL", "Missing population label"), start=1):
            assert any(
                f["scopeIndex"] == f"Analysis {position} of 3" and name in f["scope"]
                for f in frames
            ), (name, frames)
        assert any(f["stage"] == "Permuting gene sets" for f in frames)
        report = dialog.locator("[data-gs=batch]")
        expect(report.locator('[data-status="complete"]')).to_have_count(2)
        expect(report.locator('[data-status="failed"]')).to_contain_text("Missing population label")
        dialog.get_by_role("button", name="Close GSEA").click()
        assert len(menu_results(page)) == 3
        assert not errors
