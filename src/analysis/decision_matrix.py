from datetime import date
import json
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.competition_pilot import (
    KYIV_CODES,
    NOMINATIM_LOOKUP,
    PILOT_REGIONS,
    USER_AGENT,
    _point_in_polygons,
    _prepare_polygons,
    _wkt_center,
    run_qlever_query,
)
from src.pipeline.constants import REGIONS_SHORT

REF_DIRECT_SPARQL = """
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>
PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
SELECT ?iso (COUNT(DISTINCT ?s) AS ?cnt)
WHERE {
  VALUES ?iso { __ISO_VALUES__ }
  ?r osmkey:ISO3166-2 ?iso ;
     geo:hasGeometry/geo:asWKT ?rg .
  ?s osmkey:__KEY__ "__VAL__" .
  ?s geo:hasGeometry/geo:asWKT ?sg .
  FILTER geof:sfContains(?rg, ?sg)
}
GROUP BY ?iso
"""

REF_BBOX_SPARQL = """
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>
PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
SELECT ?s (SAMPLE(?sg) AS ?wkt)
WHERE {
  ?s osmkey:__KEY__ "__VAL__" .
  ?s geo:hasGeometry/geo:asWKT ?sg .
  BIND("__BBOX_WKT__"^^geo:wktLiteral AS ?box)
  FILTER geof:sfIntersects(?box, ?sg)
}
GROUP BY ?s
"""

PRIORITY_V2_MAP = {
    "46": (1, "Хвиля 1A"),
    "80": (2, "Хвиля 1A"),
    "32": (3, "Хвиля 1B"),
    "51": (4, "Хвиля 2A"),
    "12": (5, "Хвиля 2B"),
    "56": (6, "Резерв"),
    "63": (7, "Відкладено"),
    "05": (8, "Відкладено"),
}


def fetch_reference_pois(cache_path: Path, refresh: bool = False) -> pd.DataFrame:
    """Load cached OSM reference POIs (fuel stations & supermarkets) or fetch from QLever."""
    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, dtype={"region_code": str})
        cached["region_code"] = cached["region_code"].str.zfill(2)
        if len(cached) == len(PILOT_REGIONS):
            print(f"Loaded cached OSM reference POIs: {cache_path}")
            return cached

    iso_to_code = {iso: code for code, iso in PILOT_REGIONS}
    direct_isos = [iso for code, iso in PILOT_REGIONS if code not in KYIV_CODES]
    iso_values = " ".join(f'"{iso}"' for iso in direct_isos)

    req_nom = urllib.request.Request(NOMINATIM_LOOKUP, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req_nom, timeout=30) as resp:
        nom_data = json.loads(resp.read().decode("utf-8"))
    by_osm_id = {int(item["osm_id"]): _prepare_polygons(item["geojson"]) for item in nom_data}
    kyiv_city_polys = by_osm_id[421866]
    kyiv_oblast_polys = by_osm_id[71248]

    all_bboxes = [bb for bb, _ in kyiv_city_polys + kyiv_oblast_polys]
    min_x = min(bb[0] for bb in all_bboxes) - 0.05
    min_y = min(bb[1] for bb in all_bboxes) - 0.05
    max_x = max(bb[2] for bb in all_bboxes) + 0.05
    max_y = max(bb[3] for bb in all_bboxes) + 0.05
    bbox_wkt = (
        f"POLYGON(({min_x:.4f} {min_y:.4f}, {max_x:.4f} {min_y:.4f}, "
        f"{max_x:.4f} {max_y:.4f}, {min_x:.4f} {max_y:.4f}, {min_x:.4f} {min_y:.4f}))"
    )

    counts = {code: {"osm_fuel_total": 0, "osm_supermarket_total": 0} for code, _ in PILOT_REGIONS}
    categories = [
        ("amenity", "fuel", "osm_fuel_total"),
        ("shop", "supermarket", "osm_supermarket_total"),
    ]

    for key, val, col_name in categories:
        q_direct = (
            REF_DIRECT_SPARQL.replace("__ISO_VALUES__", iso_values)
            .replace("__KEY__", key)
            .replace("__VAL__", val)
        )
        for b in run_qlever_query(q_direct):
            code = iso_to_code[b["iso"]["value"]]
            counts[code][col_name] = int(b["cnt"]["value"])

        q_bbox = (
            REF_BBOX_SPARQL.replace("__BBOX_WKT__", bbox_wkt)
            .replace("__KEY__", key)
            .replace("__VAL__", val)
        )
        for b in run_qlever_query(q_bbox):
            pt = _wkt_center(b["wkt"]["value"])
            if pt is None:
                continue
            lon, lat = pt
            if _point_in_polygons(lon, lat, kyiv_city_polys):
                counts["80"][col_name] += 1
            elif _point_in_polygons(lon, lat, kyiv_oblast_polys):
                counts["32"][col_name] += 1

    rows = []
    snap = date.today().isoformat()
    for reg_code, iso_code in PILOT_REGIONS:
        rows.append(
            {
                "region_code": reg_code,
                "iso_code": iso_code,
                "region_name": REGIONS_SHORT[reg_code],
                "osm_fuel_total": counts[reg_code]["osm_fuel_total"],
                "osm_supermarket_total": counts[reg_code]["osm_supermarket_total"],
                "snapshot_date": snap,
            }
        )
    ref_df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ref_df.to_csv(cache_path, index=False)
    return ref_df


def build_decision_matrix(
    comp: pd.DataFrame,
    ref_pois: pd.DataFrame,
    segs: pd.DataFrame,
    scores: pd.DataFrame,
) -> pd.DataFrame:
    """Merge demand scoring, fleet segments, OSM STOs and dual reference POI benchmarks."""
    comp_df = comp.copy()
    ref_df = ref_pois.copy()
    scores_df = scores.copy()

    for df in (comp_df, ref_df):
        df["region_code"] = df["region_code"].astype(str).str.zfill(2)

    scores_df = scores_df.rename(
        columns={
            "score_Base": "base_score",
            "tier1_stability": "tier1_hits",
            "tier_group": "tier1_group",
        }
    )
    if "region_code" in scores_df.columns:
        scores_df["region_code"] = scores_df["region_code"].astype(str).str.zfill(2)
        score_join_key = "region_code"
    else:
        score_join_key = "region_name"

    merged = (
        comp_df.merge(
            ref_df[["region_code", "osm_fuel_total", "osm_supermarket_total"]],
            on="region_code",
            how="left",
        )
        .merge(
            segs[
                [
                    "region_name",
                    "premium_upper_pct",
                    "aging_premium_pct",
                    "core_mass_pct",
                    "budget_legacy_pct",
                    "ev_share_2025_pct",
                    "hybrid_share_2025_pct",
                    "electrified_2025_pct",
                ]
            ],
            on="region_name",
            how="left",
        )
        .merge(
            scores_df[[score_join_key, "base_score", "tier1_hits", "tier1_group"]],
            on=score_join_key,
            how="left",
        )
    )

    merged["commercial_share_pct"] = (
        merged["premium_upper_pct"] + merged["core_mass_pct"]
    ).round(2)
    merged["sto_per_100_fuel"] = (
        merged["osm_sto_total"] / merged["osm_fuel_total"].replace(0, np.nan) * 100.0
    ).round(1)
    merged["sto_per_100_supermarkets"] = (
        merged["osm_sto_total"] / merged["osm_supermarket_total"].replace(0, np.nan) * 100.0
    ).round(1)

    sm_per_10k = merged["osm_supermarket_total"] / (merged["unique_vins"] / 10_000.0)
    fuel_per_10k = merged["osm_fuel_total"] / (merged["unique_vins"] / 10_000.0)
    merged["osm_sm_coverage_idx"] = (sm_per_10k / sm_per_10k.median()).round(2)
    merged["osm_fuel_coverage_idx"] = (fuel_per_10k / fuel_per_10k.median()).round(2)

    # Dual relative pressure index vs pilot median (>1.0 = fewer STOs per reference POI than median)
    sm_pressure = merged["sto_per_100_supermarkets"].median() / merged["sto_per_100_supermarkets"]
    fuel_pressure = merged["sto_per_100_fuel"].median() / merged["sto_per_100_fuel"]
    merged["dual_supply_gap_idx"] = ((sm_pressure + fuel_pressure) / 2.0).round(2)

    merged["priority_order_v2"] = merged["region_code"].map(
        lambda c: PRIORITY_V2_MAP.get(c, (99, "Поза шорт-листом"))[0]
    )
    merged["priority_v2"] = merged["region_code"].map(
        lambda c: PRIORITY_V2_MAP.get(c, (99, "Поза шорт-листом"))[1]
    )

    merged = merged.sort_values(
        ["priority_order_v2", "base_score"], ascending=[True, False]
    ).reset_index(drop=True)
    return merged


def plot_competition_dual_benchmark(merged: pd.DataFrame, out_path: Path) -> None:
    """Plot raw OSM STO load vs dual relative benchmarks (supermarkets & fuel stations)."""
    df = merged.sort_values("target_8_15_per_sto", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 7.2), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.15]}
    )
    fig.patch.set_facecolor("white")

    # Panel 1: Raw OSM load
    raw_colors = [
        "#1f77b4" if r in ("Львівська", "м. Київ", "Одеська") else "#94a3b8"
        for r in df["region_name"]
    ]
    bars = ax1.barh(y, df["target_8_15_per_sto"], height=0.62, color=raw_colors, alpha=0.9)
    med_raw = df["target_8_15_per_sto"].median()
    ax1.axvline(
        med_raw,
        color="#334155",
        linestyle="--",
        linewidth=1.1,
        label=f"Медіана: {med_raw:.0f}",
    )
    for bar, val in zip(bars, df["target_8_15_per_sto"]):
        ax1.text(val + 10, bar.get_y() + bar.get_height() / 2, f"{val:.0f}", va="center", fontsize=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["region_name"], fontsize=10)
    ax1.set_xlim(0, df["target_8_15_per_sto"].max() * 1.16)
    ax1.set_xlabel("Унікальних VIN (8–15 р.) на 1 СТО в OSM (сирі дані)", fontsize=10)
    ax1.set_title(
        "A. Сире навантаження OSM\n(чутливе до повноти картографування)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=True, fontsize=9)

    # Panel 2: Dual relative density (STOs per 100 supermarkets vs STOs per 100 fuel stations)
    h = 0.36
    b1 = ax2.barh(
        y + h / 2,
        df["sto_per_100_supermarkets"],
        height=h,
        color="#0f766e",
        alpha=0.9,
        label="СТО / 100 супермаркетів",
    )
    b2 = ax2.barh(
        y - h / 2,
        df["sto_per_100_fuel"],
        height=h,
        color="#d97706",
        alpha=0.88,
        label="СТО / 100 АЗС",
    )
    for bar, val in zip(b1, df["sto_per_100_supermarkets"]):
        ax2.text(
            val + 2.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}",
            va="center",
            fontsize=8.5,
            color="#0f766e",
        )
    for bar, val in zip(b2, df["sto_per_100_fuel"]):
        ax2.text(
            val + 2.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}",
            va="center",
            fontsize=8.5,
            color="#b45309",
        )

    ax2.set_xlim(
        0,
        max(df["sto_per_100_fuel"].max(), df["sto_per_100_supermarkets"].max()) * 1.17,
    )
    ax2.set_xlabel("Відносна щільність СТО (нижче значення = менша конкуренція)", fontsize=10)
    ax2.set_title(
        "B. Контроль OSM bias через 2 референси\n(Одеса: мінімум за обома; Київ/Вінниця: ефект урбанізації)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, fontsize=9)

    fig.suptitle(
        "Пілот конкуренції СТО (OpenStreetMap, 11 регіонів): сирі дані vs подвійний референс-контроль",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved updated chart: {out_path}")


def main() -> None:
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 20)

    base = Path(__file__).resolve().parents[2]
    reports_dir = base / "reports"
    ref_cache = base / "data" / "external" / "osm_reference_pois.csv"

    ref_pois = fetch_reference_pois(ref_cache)
    comp = pd.read_csv(reports_dir / "sto_competition_pilot_osm.csv", dtype={"region_code": str})
    segs = pd.read_csv(reports_dir / "regional_segments_vin.csv")
    scores = pd.read_csv(reports_dir / "sto_scoring_sensitivity.csv", dtype={"region_code": str})

    merged = build_decision_matrix(comp, ref_pois, segs, scores)

    out_csv = reports_dir / "sto_decision_matrix_v2.csv"
    merged.to_csv(out_csv, index=False)
    plot_competition_dual_benchmark(
        merged, reports_dir / "figures" / "py_06_sto_competition_pilot.png"
    )

    cols = [
        "priority_v2",
        "region_name",
        "base_score",
        "tier1_hits",
        "commercial_share_pct",
        "target_8_15_per_sto",
        "sto_per_100_supermarkets",
        "sto_per_100_fuel",
        "dual_supply_gap_idx",
    ]
    print("\n=== INTEGRATED DECISION MATRIX (v2.0) ===")
    print(merged[cols].to_string(index=False))


if __name__ == "__main__":
    main()