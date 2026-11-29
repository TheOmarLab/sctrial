# sctrial cell atlas

## Open your H5AD

Choose **Open H5AD** in the [downloadable atlas](sctrial-interactive-preview.html?raw=true), or launch the installed branch with a filename.

```bash
python -m pip install -e .
python -m sctrial.interactive study.h5ad
```

The file picker reads the selected H5AD in a browser worker. The Python launcher binds to loopback and serves requested byte ranges from the file you named. Both paths use the same reader and all captured cells at the two selected visits. Running `python -m sctrial.interactive` without a filename opens the public TNBC example and the file picker is available in the header.

Review the detected population, visit, participant, embedding and expression matrix. The importer proposes matches from the H5AD field and layer names and orders recognizable visits such as Pre and Post. Choose a pair when the chronology is ambiguous. Open **Study design and matrix** to override any mapping or reveal technical and unnamed columns. The participant and arm columns are optional. Participant IDs must identify the same person across the file. When a participant has multiple specimens at one visit, their displayed fraction pools those specimens’ cells within the selected arm. The pooled fraction uses all captured cells in the selected arm and visit. Cells with missing population annotations remain in the denominator under a separate label.

Choose a stored embedding from `obsm`, or choose two measured genes as the horizontal and vertical coordinates. For expression, select `X`, a named layer, or `raw/X` and the matching variable identifiers. Select the scale of that matrix. For raw counts, the reader divides by each cell’s library size across all features of that matrix, scales to 10,000, and computes `log1p`. The other settings preserve the selected nonnegative expression values.

**Top 4,000 measured genes** ranks uniquely identified genes across all cells at the two selected visits, including cells with zero expression. The default is sample variance on the selected expression scale. Under **Gene and pathway options**, you can choose mean expression, optionally exclude genes flagged by the file, or pin individual identifiers. The browser returns up to 4,000 genes with positive values of the chosen ranking statistic. Open **Gene expression** to search the list, inspect a gene across visits or download its rank, mean and variance as a TSV. This pooled ranking weights cells equally and is independent of the arm and population subsequently selected in the atlas.

**Find any gene** searches all uniquely identified genes in the selected matrix after import, including genes outside the top 4,000. **Change collection** loads the full human or mouse MSigDB release, an individual collection or a local GMT while keeping the H5AD open. Human and mouse Hallmark definitions are embedded in the atlas. Other MSigDB collections use fixed public downloads from Broad. The **Pathways** layer computes each selected gene set’s mean member expression per cell and reports its measured coverage. **Study settings** reopens the visit, metadata, embedding, expression matrix, normalization, gene identifier and ranking controls. [MSigDB collections and release information](https://www.gsea-msigdb.org/gsea/msigdb)

## Read the study overview

Open **Study overview** to inspect the active file and the selected visit pair. The overview reports file dimensions, observed populations and participants when mapped, visit counts, expression matrix, measurement scale and embedding. It distinguishes file-wide dimensions from counts in the displayed study group. File-provided study identifiers and publications appear when declared. A custom H5AD can be explored directly from its measured cells and annotations. Loading another file replaces the overview, including its source information.

## Run paired GSEA

In **Pathways**, select a cell type and study group, then open **Paired GSEA**. Choose the collection and select **Run GSEA**. The participant is the unit of analysis. Each included participant must have cells of the selected type at both visits in the chosen group. The atlas needs at least two complete pairs. It calculates each gene’s mean expression across the participant’s cells at each visit, including zeros, then ranks genes by the equally weighted mean of the comparison-minus-reference differences. All uniquely identified genes with measured expression in the paired cells are eligible, subject to the selected artifact filter. The top 4,000 display list places no limit on the GSEA ranking. Tied scores at ten significant digits are ordered by gene identifier.

The default test swaps visit labels within participants, applying the same assignment to all genes and recomputing the ranking and weighted enrichment score (ES) for every pathway. It enumerates all assignments when the permutation budget permits. Otherwise it draws distinct assignments with the specified seed and includes the observed assignment. Interpretation requires visit labels to be exchangeable within a participant under the null. An alternative preranked test conditions on the observed paired ranking and uses random gene sets of matched size. For either test, the atlas normalizes ES against null scores of the same sign and estimates FDR from the pooled normalized null and observed tails across the tested collection. Positive NES indicates enrichment toward the comparison visit and negative NES toward the reference visit. [Subramanian et al., PNAS, 2005](https://pubmed.ncbi.nlm.nih.gov/16199517/) · [GSEA User Guide](https://docs.gsea-msigdb.org/GSEA/GSEA_User_Guide/)

For uploaded studies you can change the collection or local GMT, permutation method, permutation budget, seed, minimum and maximum matched gene-set size, and enrichment weight before each run. Defaults are 1,000 assignments, seed 1729, 15 to 500 matched genes and weight 1. Select a result to inspect its running enrichment curve and leading edge, or export all tested pathways as TSV. Open a source H5AD to measure genes and gene sets or run GSEA. The public TNBC example contains cell coordinates and composition. Every completed run adds its tested pathways to the Pathway menu automatically, grouped by run. Stored result tables appear there on import. The same pathway can have a different result in each contrast. **Redo GSEA** starts another run and keeps the earlier results in this study session. **Open stored GSEA results** in file review also displays recorded contrasts when the file has no expression matrix or visit annotations.

## Explore visits

Select a population on the map or in the inspector. With **Visit lens** on, the visit selected below the map appears outside the circle. The other visit appears inside at the same embedding coordinates. The label inside the map identifies the visit in the circle and gives the number of visible cell centers within its boundary. Drag the circle or use the arrow keys to reposition it. **Swap visits** reverses the comparison in place. You can also select either visit while keeping the lens open. Use **Browse by** to choose a visit, study group, participant or categorical observation field. Select a labeled stop, move the discrete slider, or jump to a value in a longer list. Selecting an arm in an arm-split map focuses that panel and keeps the other arms visible. The fraction plot connects measurements for participants represented at both visits in the selected group.

Open **Map views** to show only the cell types you select. Choose a single map or separate panels by visit, participant, study arm or another categorical observation field, such as response. Cross a grouping field with visit to compare the same group at both visits. Select a panel to update the header, population inspector and Study overview. The header counts the visible cells and their distinct participants at the selected visit. Each panel reports the inspected population’s fraction of all captured cells in that group and visit. **Cells** draws the observed coordinates. **Population density** counts the inspected type per 100 captured cells in each embedding bin. **Visit change** subtracts the reference density from the comparison density on the same grid. The scale is shared across the selected groups and pages. An absent visit has no estimable change. Gene and pathway panel means use the selected population’s measured values including zeros.

Paired GSEA uses the selected arm and, for a categorical observation panel, the field value. Each included participant contributes cells of the selected type at both visits within that scope. A single participant panel cannot support the paired enrichment test. Map visibility preserves the original denominator for each population fraction. Participant panels require per-cell participant identifiers in the H5AD. The public example includes aggregate participant measurements and offers arm and visit panels.

**Gene expression** colors cells of the selected population on a common feature scale and displays detection counts and positive-expression histograms. **Pathways** shows measured member expression as a heatmap, a paired-visit dot plot or a radial profile. Split these plots by visit, study group or group × visit. GSEA displays NES bar plots, dot plots and cross-contrast heatmaps for enrichment tables you select. An NES is specific to a contrast. Select **Cell map** in that view to inspect per-cell pathway scores with the lens. Per-cell map colors use 256 display levels. The numerical summaries use the expression matrix at its original precision.

The bundled example contains 141,553 CD45+ cells from paired tumor biopsies in 12 participants. [Zhang et al., Cancer Cell, 2021](https://doi.org/10.1016/j.ccell.2021.09.010) · [GSE169246](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE169246)

## Participant-level analyses

In **Study overview**, open **Participant worksheet** in a separate tab to configure participant-level comparisons and fitted contrasts for the H5AD named at launcher startup, including precomputed numeric pathway or module scores in `obs`. The worksheet also supports participant-summary CSVs and saved analysis settings.

## Open a participant-summary CSV

Download the [standalone worksheet](sctrial-analysis-worksheet.html?raw=true) and open it in a browser. Choose **Open study** to load a CSV or download the example template.

Supply one row per participant, visit, and population. Required columns are `participant`, `arm`, `visit`, `population`, and `cells`. Use a positive observed cell count. Supply at least one numeric outcome, leaving missing measurements blank. Prefix outcome names to choose their display layer, for example `gene:ISG15`, `pathway:Interferon response`, or `module:Cytotoxicity`. Unprefixed columns remain ordinary recorded scores. CSV plots report descriptive changes or group differences and the number of contributing participants.

## Save an analysis

**File → Save workbook** downloads the analysis settings. Open the same study and use **File → Open study → Open analysis workbook** to restore them. **File → Export results** offers separate exports for estimates, comparison settings, and participant summaries. The participant-summary export includes participant IDs.
