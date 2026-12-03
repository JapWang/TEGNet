"""External GSE81682 mHSC topology concordance under the fixed HSC panel."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import warnings
from zipfile import ZipFile

import numpy as np
import pandas as pd

from benchmark import DATA, RESULTS, normalize, run_panel

LINEAGES = ("mHSC-E", "mHSC-GM", "mHSC-L")
# The submitted 11-node HSC model supplies the panel. EgrNab is a composite node.
PANEL = ("Cebpa", "Jun", "Klf1", "Fli1", "Zfpm1", "Gata1", "Gata2", "Gfi1", "Spi1", "Tal1")
DETECTION_MINIMUM = 0.05
NETWORK_ARCHIVE = "BEELINE-Networks-v3.zip"
NETWORK_BASENAME = "mhsc-chip-seq-network.csv"


def load_reference():
    with ZipFile(DATA / NETWORK_ARCHIVE) as archive:
        names = [name for name in archive.namelist()
                 if Path(name).name.lower() == NETWORK_BASENAME and not name.startswith("__MACOSX/")]
        if len(names) != 1:
            raise ValueError(f"Could not uniquely locate the mHSC ChIP reference: {names}")
        raw = pd.read_csv(io.BytesIO(archive.read(names[0])))
    if raw.shape[1] < 2:
        raise ValueError(f"Missing TF and target columns: {list(raw.columns)}")
    reference = raw.iloc[:, :2].copy()
    reference.columns = ["source", "target"]
    reference = reference.dropna().astype(str).apply(lambda c: c.str.strip().str.casefold())
    return reference, names[0]


def read_expression(lineage):
    local = DATA / f"{lineage}_ExpressionData.csv"
    if local.exists():
        return pd.read_csv(local, index_col=0)
    with ZipFile(DATA / "BEELINE-v2-full.zip") as archive:
        suffix = "/" + lineage + "/ExpressionData.csv"
        names = [name for name in archive.namelist() if name.endswith(suffix)]
        if len(names) != 1:
            raise ValueError(f"Could not locate expression for {lineage}: {names}")
        return pd.read_csv(io.BytesIO(archive.read(names[0])), index_col=0)


def one_lineage(lineage):
    ref, ref_path = load_reference()
    expr = read_expression(lineage)
    expr.index = expr.index.astype(str).str.strip().str.casefold()
    if not expr.index.is_unique:
        expr = expr.groupby(level=0).mean()
    direction_sources = set(ref.source)
    included = []
    inventory = []
    for gene in PANEL:
        lower = gene.casefold()
        detected = float((expr.loc[lower] > 0).mean()) if lower in expr.index else 0.0
        valid = detected >= DETECTION_MINIMUM and bool(expr.loc[lower].nunique() > 1)
        if valid:
            included.append(gene)
        inventory.append({"lineage": lineage, "gene": gene, "detected_cell_fraction": detected,
                          "included": valid, "chip_profiled_source": lower in direction_sources})
    x = expr.loc[[gene.casefold() for gene in included]].T
    x.columns = included
    locations = {gene.casefold(): gene for gene in included}
    source_genes = {gene for gene in included if gene.casefold() in direction_sources}
    truth = pd.DataFrame(0, index=x.columns, columns=x.columns)
    edges = ref[ref.source.isin(locations) & ref.target.isin(locations) & (ref.source != ref.target)]
    for source, target in edges.drop_duplicates().itertuples(index=False, name=None):
        truth.loc[locations[target], locations[source]] = 1
    real_prepared = RESULTS / "real_input"
    real_prepared.mkdir(parents=True, exist_ok=True)
    x.to_csv(real_prepared / f"{lineage}.csv")
    (real_prepared / f"{lineage}_reference.json").write_text(json.dumps({
        "reference_member": ref_path, "reference_sources": sorted(source_genes),
        "included_genes": included, "n": len(x), "reference_edges": int(truth.to_numpy().sum()),
        "candidate_edges": len(source_genes) * (len(included) - 1),
    }, indent=2), encoding="utf-8")
    candidate_count = len(source_genes) * (len(included) - 1)
    if not 0 < truth.to_numpy().sum() < candidate_count:
        return [], [{"identifier": lineage, "error": "Reference lacks defined positives or background pairs."}], inventory
    x_norm = normalize(x)
    metrics, failures = run_panel("mHSC", LINEAGES.index(lineage) + 1, "observational",
                                  lineage, x, x_norm, truth, eligible_sources=source_genes)
    return metrics, failures, inventory


def main():
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(one_lineage, LINEAGES))
    metrics, failures, panel = (sum((value[i] for value in outputs), []) for i in range(3))
    pd.DataFrame(panel).to_csv(RESULTS / "real_panel_eligibility.csv", index=False)
    pd.DataFrame(metrics).to_csv(RESULTS / "real_metrics.csv", index=False)
    (RESULTS / "real_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
