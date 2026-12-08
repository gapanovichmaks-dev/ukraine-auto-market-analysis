from datetime import date
import json
from pathlib import Path
import urllib.request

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


def main() -> None:
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 20)

    base = Path(__file__).resolve().parents[2]
    reports_dir = base / "reports"
    ref_cache = base / "data" / "external" / "osm_reference_pois.csv"

    ref_pois = fetch_reference_pois(ref_cache)
    comp = pd.read_csv(reports_dir / "sto_competition_pilot_osm.csv", dtype={"region_code": str})
    comp["region_code"] = comp["region_code"].str.zfill(2)

    segs = pd.read_csv(reports_dir / "regional_segments_vin.csv")
    scores = pd.read_csv(reports_dir / "sto_scoring_sensitivity.csv", dtype={"region_code": str})
    scores["region_code"] = scores["region_code"].str.zfill(2)

    merged = (
        comp.merge(
            ref_pois[["region_code", "osm_fuel_total", "osm_supermarket_total"]],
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
            scores[["region_code", "score_Base", "tier1_hits", "tier1_group"]].rename(
                columns={"score_Base": "base_score"}
            ),
            on="region_code",
            how="left",
        )
    )

    merged["commercial_share_pct"] = (merged["premium_upper_pct"] + merged["core_mass_pct"]).round(2)
    merged["sto_per_100_fuel"] = (
        merged["osm_sto_total"] / merged["osm_fuel_total"].replace(0, np.nan) * 100.0
    ).round(1)
    merged["sto_per_100_supermarkets"] = (
        merged["osm_sto_total"] / merged["osm_supermarket_total"].replace(0, np.nan) * 100.0
    ).round(1)

    sm_per_10k = merged["osm_supermarket_total"] / (merged["unique_vins"] / 10_000.0)
    merged["osm_coverage_idx"] = (sm_per_10k / sm_per_10k.median()).round(2)
    merged["adj_target_8_15_per_sto"] = (
        merged["target_8_15_per_sto"] * merged["osm_coverage_idx"]
    ).round(0)

    merged = merged.sort_values("base_score", ascending=False).reset_index(drop=True)
    out_csv = reports_dir / "sto_decision_matrix_v2.csv"
    merged.to_csv(out_csv, index=False)

    print("\n=== TABLE 1: SCORE, FLEET SEGMENTS & ELECTRIFICATION ===")
    cols1 = [
        "region_name",
        "base_score",
        "tier1_hits",
        "premium_upper_pct",
        "aging_premium_pct",
        "core_mass_pct",
        "budget_legacy_pct",
        "ev_share_2025_pct",
        "hybrid_share_2025_pct",
    ]
    print(merged[cols1].to_string(index=False))

    print("\n=== TABLE 2: OSM COMPETITION & COVERAGE NORMALIZATION ===")
    cols2 = [
        "region_name",
        "osm_sto_total",
        "target_8_15_per_sto",
        "osm_fuel_total",
        "sto_per_100_fuel",
        "osm_supermarket_total",
        "sto_per_100_supermarkets",
        "osm_coverage_idx",
        "adj_target_8_15_per_sto",
    ]
    print(merged[cols2].to_string(index=False))

    val_path = reports_dir / "validation_summary.csv"
    if val_path.exists():
        print("\n=== validation_summary.csv ===")
        print(pd.read_csv(val_path).to_string(index=False))

    print("\n=== CSV files in reports/ ===")
    print(", ".join(p.name for p in sorted(reports_dir.glob("*.csv"))))


if __name__ == "__main__":
    main()