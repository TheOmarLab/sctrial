"""Verify native H5AD result layouts against published-study enrichment values."""

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import test_interactive_atlas as atlas
from test_stored_pathway_plots import COLUMNS, RECORDED

atlas_browser = atlas.browser
public_h5ad = atlas.public_h5ad


def read_stored_tables(page, path):
    page.evaluate(
        "document.body.append(Object.assign(document.createElement('input'),"
        "{id:'format-upload',type:'file'}))"
    )
    page.locator("#format-upload").set_input_files(path)
    return page.evaluate("""async () => {
      const worker = new Worker('./import-worker.js', { type: 'module' });
      let id = 0;
      function request(type, args) {
        return new Promise((resolve, reject) => {
          worker.onerror = e => reject(Error(e.message));
          worker.onmessage = ({data}) => {
            if (data.error) reject(Error(data.error));
            else if ('result' in data) resolve(data.result);
          };
          worker.postMessage({ id: ++id, type, ...args });
        });
      }
      try {
        const opened = await request('open', { file: document.querySelector('#format-upload').files[0] });
        const tables = [];
        for (const descriptor of opened.schema.storedGsea) {
          const result = await request('storedGsea', { resultId: descriptor.id });
          tables.push({ index: descriptor.terms, result });
        }
        return tables;
      } finally { worker.terminate(); }
    }""")


def check_stored_menu(page, path, tables):
    from playwright.sync_api import expect

    page.get_by_role("button", name="Open H5AD").click()
    page.get_by_label("Choose an H5AD file").set_input_files(path)
    page.locator("[data-im=geneCatalog]").select_option("manual")
    page.locator("[data-im=catalog]").select_option("Hs:h.all")
    page.locator("[data-im=build]").click()
    expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=60_000)
    page.locator("[data-layer=pathway]").click()
    index = page.locator("#quickFeature")
    expect(page.locator("#firstPathway")).to_be_hidden()
    expect(page.locator("#savedContrastHeading")).to_be_visible()
    total = sum(len(t["index"]) for t in tables)
    options = 'optgroup[label^="H5AD"] option'
    page.get_by_role("button", name="Gene set expression", exact=True).click()
    expect(page.locator("#firstPathway")).to_be_visible()
    expect(page.locator("#firstPathway").locator(options)).to_have_count(0)
    expect(page.locator("#firstPathway option:not([value=''])").first).to_be_attached()
    expect(index.locator(options)).to_have_count(total)
    labels = index.locator(options).all_text_contents()
    assert sorted(labels) == sorted(term["label"] for t in tables for term in t["index"])
    current = page.locator("#resultTerm")
    for n, table in enumerate(t for t in tables if t["result"]["path"].endswith("/results")):
        record = table["result"]
        # The same alpha-interferon pathway has different observed NES values in each arm.
        term = next(row for row in record["rows"] if row["label"].endswith("ALPHA_RESPONSE"))
        value = json.dumps(["gsea", record["id"], term["id"]], separators=(",", ":"))
        switching_arms = n > 0
        if switching_arms:
            # Hold the real second read so the chart cannot pass using the first
            # arm's selected pathway, which has exactly the same label.
            page.evaluate(
                """id => {
              const post = Worker.prototype.postMessage;
              Worker.prototype.postMessage = function(message, ...args) {
                if (message.type === 'storedGsea' && message.resultId === id) {
                  Worker.prototype.postMessage = post;
                  window.releaseStudyRead = () => post.call(this, message, ...args);
                } else post.call(this, message, ...args);
              };
            }""",
                record["id"],
            )
        page.locator("#resultSet").select_option(record["id"])
        if switching_arms:
            page.wait_for_function("typeof window.releaseStudyRead === 'function'")
            expect(page.locator("#resultProjection")).to_be_hidden()
            expect(page.locator("#resultsControls")).to_have_attribute("aria-busy", "true")
            page.evaluate("window.releaseStudyRead()")
        expect(page.locator("#resultRecordScope")).to_contain_text(record["path"])
        expect(page.locator("#resultRecordScope")).to_contain_text(record["scope"]["arm"])
        current.select_option(value)
        expect(current).to_have_value(value)
        bars = page.locator("#resultBars [data-ep-plot=bars]")
        bar = bars.get_by_role("button", name=term["label"] + ", NES", exact=False)
        expect(bar).to_have_attribute("aria-pressed", "true")
        observed = next(
            row[2] for row in RECORDED if row[:2] == (record["scope"]["arm"], term["label"])
        )
        assert term["nes"] == observed
        assert float(bar.get_attribute("data-ep-nes")) == observed
        expect(current.locator(options)).to_have_count(len(record["rows"]))

    partial = next(t["result"] for t in tables if t["result"]["path"].endswith("/partial"))
    term = partial["rows"][0]
    page.locator("#resultSet").select_option(partial["id"])
    opt = current.locator(f'optgroup[label*="{partial["path"]}"] option').filter(
        has_text=term["label"]
    )
    current.select_option(opt.get_attribute("value"))
    chart = page.locator("#resultBars")
    expect(chart.locator(".ep-run-summary")).to_contain_text(
        "FDR unavailable in the reported table"
    )
    expect(chart.locator(".ep-run-summary")).to_contain_text("Participant design and n unreported")
    expect(chart.get_by_role("button", name="ES bars", exact=True)).to_be_visible()
    mark = chart.get_by_role("button", name=term["label"] + ", ES", exact=False)
    assert float(mark.get_attribute("data-ep-es")) == pytest.approx(term["es"])
    chart.get_by_role("button", name="Dot plot").click()
    expect(mark).to_be_visible()
    chart.get_by_role("button", name="Heatmap").click()
    expect(chart.locator("table")).to_have_attribute(
        "aria-label", "Enrichment scores by recorded contrast"
    )


def test_discover_every_term_in_stored_result_orientations(atlas_browser, public_h5ad, tmp_path):
    source, _ = public_h5ad
    study = ad.read_h5ad(source)
    reported = pd.DataFrame(RECORDED, columns=COLUMNS)
    # Each arm is a distinct recorded run. Re-encode each complete test family
    # as common GSEApy, pandas and AnnData exports without changing its values.
    expected = {}
    for arm, group in reported.groupby("arm"):
        frame = group.drop(columns="arm").set_index("Term")
        nested = {}
        root = "both" if arm == "Both arms" else "combination"
        study.uns[root] = {"scope": {"arm": arm}, "gsea": nested}
        rows = frame.to_dict(orient="index")
        nested["results"] = {
            term: {
                "name": "prerank",
                "nes": vals["NES"],
                "es": vals["ES"],
                "pval": vals["NOM p-val"],
                "fdr": vals["FDR q-val"],
            }
            for term, vals in rows.items()
        }
        nested["columns"] = frame.to_dict()
        nested["transposed"] = frame.T
        nested["structured"] = frame.to_records()
        nested["broad_report"] = frame.rename_axis("NAME").reset_index()
        nested["id_only"] = frame.rename_axis("ID").reset_index()
        nested["partial"] = frame[["ES"]]
        nested["ranked_genes"] = {"ranking": frame["ES"].to_numpy()}
        for key in nested.keys() - {"ranked_genes"}:
            expected[f"/uns/{root}/gsea/{key}"] = (rows, arm)
    # Store an absent optional statistic alongside its pathway label. It
    # remains an available term in both the selector index and the loaded table.
    full = reported.rename(columns={"Term": "pathway"}).copy()
    full.loc[0, "NES"] = np.nan
    study.uns["gsea_missing_nes"] = full
    path = tmp_path / "recorded_formats.h5ad"
    study.write_h5ad(path)
    with atlas.serve() as (server, _), atlas_browser.new_context() as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        data = read_stored_tables(page, path)
        check_stored_menu(page, path, data)
    source_paths = []
    for table in data:
        result = table["result"]
        assert table["index"] == [{"id": r["id"], "label": r["label"]} for r in result["rows"]]
        assert len({r["id"] for r in result["rows"]}) == len(result["rows"])
        if result["path"] == "/uns/gsea_missing_nes":
            source_rows = full[full.arm == result["scope"]["arm"]].set_index("pathway")
            assert {row["label"] for row in result["rows"]} == set(source_rows.index)
            for row in result["rows"]:
                original = source_rows.loc[row["label"]]
                assert row["nes"] == (None if pd.isna(original.NES) else original.NES)
            continue
        source_paths.append(result["path"])
        rows, arm = expected[result["path"]]
        assert result["scope"]["arm"] == arm
        assert {r["label"] for r in result["rows"]} == rows.keys()
        for row in result["rows"]:
            raw = rows[row["label"]]
            assert row["es"] == pytest.approx(raw["ES"])
            if result["path"].endswith("/partial"):
                assert row["nes"] is row["pValue"] is row["fdr"] is None
            else:
                assert row["nes"] == pytest.approx(raw["NES"])
                assert row["pValue"] == pytest.approx(raw["NOM p-val"])
                assert row["fdr"] == pytest.approx(raw["FDR q-val"])
    assert sorted(source_paths) == sorted(expected)
    assert len(data) == len(expected) + full.arm.nunique()


def test_result_only_anndata_accepts_empty_obs_only_with_saved_terms(atlas_browser, tmp_path):
    from playwright.sync_api import Error

    stored = pd.DataFrame(RECORDED, columns=COLUMNS)
    path = tmp_path / "gsea_tables_only.h5ad"
    ad.AnnData(uns={"gsea": stored}).write_h5ad(path)
    empty = tmp_path / "empty.h5ad"
    ad.AnnData().write_h5ad(empty)
    with atlas.serve() as (server, _), atlas_browser.new_context() as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        tables = read_stored_tables(page, path)
        assert sum(len(t["index"]) for t in tables) == len(stored)
        page.reload()
        with pytest.raises(Error, match="observation index is empty"):
            read_stored_tables(page, empty)
