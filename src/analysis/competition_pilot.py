import argparse
from datetime import date
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.fleet_segments import (
    ANALYSIS_YEAR,
    assign_value_segment,
    build_unique_fleet_full,
    normalize_model,
)
from src.pipeline.constants import REGIONS_SHORT


QLEVER_ENDPOINT = "https://qlever.dev/api/osm-planet"
NOMINATIM_LOOKUP = (
    "https://nominatim.openstreetmap.org/lookup"
    "?osm_ids=R421866,R71248&format=json&polygon_geojson=1"
)
USER_AGENT = (
    "ukraine-auto-market-analysis/2.0 "
    "(https://github.com/gapanovichmaks-dev/ukraine-auto-market-analysis)"
)

# Top-10 regions by active VINs + Rivne Oblast (contrast case)
# Note: ISO 3166-2:UA matches KOATUU except Kyiv City (KOATUU 80 -> ISO UA-30)
PILOT_REGIONS = [
    ("80", "UA-30"),  # Kyiv City
    ("46", "UA-46"),  # Lviv Oblast
    ("12", "UA-12"),  # Dnipropetrovsk Oblast
    ("32", "UA-32"),  # Kyiv Oblast
    ("51", "UA-51"),  # Odesa Oblast
    ("63", "UA-63"),  # Kharkiv Oblast
    ("05", "UA-05"),  # Vinnytsia Oblast
    ("53", "UA-53"),  # Poltava Oblast
    ("68", "UA-68"),  # Khmelnytskyi Oblast
    ("26", "UA-26"),  # Ivano-Frankivsk Oblast
    ("56", "UA-56"),  # Rivne Oblast (contrast)
]

KYIV_CODES = {"80", "32"}
COORD_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")

DIRECT_ISO_SPARQL = """
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>
PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
SELECT ?iso ?s
       (COUNT(?n) AS ?hn)
       (COUNT(?p1) AS ?hp1)
       (COUNT(?p2) AS ?hp2)
       (COUNT(?w1) AS ?hw1)
       (COUNT(?w2) AS ?hw2)
       (COUNT(?oh) AS ?hoh)
WHERE {
  VALUES ?iso { __ISO_VALUES__ }
  ?r osmkey:ISO3166-2 ?iso ;
     geo:hasGeometry/geo:asWKT ?rg .
  { ?s osmkey:shop "car_repair" } UNION { ?s osmkey:craft "car_repair" }
  ?s geo:hasGeometry/geo:asWKT ?sg .
  FILTER geof:sfContains(?rg, ?sg)
  OPTIONAL { ?s osmkey:name ?n }
  OPTIONAL { ?s osmkey:phone ?p1 }
  OPTIONAL { ?s <https://www.openstreetmap.org/wiki/Key:contact:phone> ?p2 }
  OPTIONAL { ?s osmkey:website ?w1 }
  OPTIONAL { ?s <https://www.openstreetmap.org/wiki/Key:contact:website> ?w2 }
  OPTIONAL { ?s osmkey:opening_hours ?oh }
}
GROUP BY ?iso ?s
"""

BBOX_SPARQL = """
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>
PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
SELECT ?s
       (SAMPLE(?sg) AS ?wkt)
       (COUNT(?n) AS ?hn)
       (COUNT(?p1) AS ?hp1)
       (COUNT(?p2) AS ?hp2)
       (COUNT(?w1) AS ?hw1)
       (COUNT(?w2) AS ?hw2)
       (COUNT(?oh) AS ?hoh)
WHERE {
  { ?s osmkey:shop "car_repair" } UNION { ?s osmkey:craft "car_repair" }
  ?s geo:hasGeometry/geo:asWKT ?sg .
  BIND("__BBOX_WKT__"^^geo:wktLiteral AS ?box)
  FILTER geof:sfIntersects(?box, ?sg)
  OPTIONAL { ?s osmkey:name ?n }
  OPTIONAL { ?s osmkey:phone ?p1 }
  OPTIONAL { ?s <https://www.openstreetmap.org/wiki/Key:contact:phone> ?p2 }
  OPTIONAL { ?s osmkey:website ?w1 }
  OPTIONAL { ?s <https://www.openstreetmap.org/wiki/Key:contact:website> ?w2 }
  OPTIONAL { ?s osmkey:opening_hours ?oh }
}
GROUP BY ?s
"""


def run_qlever_query(query: str, timeout: int = 60) -> list[dict]:
    req = urllib.request.Request(
        QLEVER_ENDPOINT,
        data=urllib.parse.urlencode({"query": query}).encode("utf-8"),
        headers={
            "Accept": "application/sparql-results+json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))["results"]["bindings"]


def _ring_bbox(ring: list) -> tuple[float, float, float, float]:
    xs = [pt[0] for pt in ring]
    ys = [pt[1] for pt in ring]
    return min(xs), min(ys), max(xs), max(ys)


def _point_in_ring(x: float, y: float, ring: list) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    x1, y1 = ring[0][0], ring[0][1]
    for i in range(1, n + 1):
        x2, y2 = ring[i % n][0], ring[i % n][1]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _prepare_polygons(geojson: dict) -> list[tuple[tuple[float, float, float, float], list]]:
    """Normalize GeoJSON Polygon/MultiPolygon into a list of (outer_bbox, rings)."""
    gtype = geojson.get("type")
    coords = geojson.get("coordinates", [])
    raw_polys = [coords] if gtype == "Polygon" else (coords if gtype == "MultiPolygon" else [])
    prepared = []
    for rings in raw_polys:
        if rings and rings[0]:
            prepared.append((_ring_bbox(rings[0]), rings))
    return prepared


def _point_in_polygons(x: float, y: float, polys: list) -> bool:
    for (min_x, min_y, max_x, max_y), rings in polys:
        if x < min_x or x > max_x or y < min_y or y > max_y:
            continue
        if _point_in_ring(x, y, rings[0]):
            in_hole = any(_point_in_ring(x, y, hole) for hole in rings[1:])
            if not in_hole:
                return True
    return False


def _wkt_center(wkt: str) -> tuple[float, float] | None:
    body = wkt[wkt.find("("):] if "(" in wkt else wkt
    pairs = COORD_RE.findall(body)
    if not pairs:
        return None
    lons = [float(a) for a, _ in pairs]
    lats = [float(b) for _, b in pairs]
    return (min(lons) + max(lons)) / 2.0, (min(lats) + max(lats)) / 2.0


def _is_named(binding: dict) -> bool:
    return int(binding.get("hn", {}).get("value", "0")) > 0


def _is_structured(binding: dict) -> bool:
    return any(
        int(binding.get(k, {}).get("value", "0")) > 0
        for k in ("hp1", "hp2", "hw1", "hw2", "hoh")
    )


def fetch_osm_counts_qlever() -> pd.DataFrame:
    """Fetch OSM STO counts for 11 pilot regions via QLever + Nominatim polygons for Kyiv."""
    counts = {
        code: {"osm_sto_total": 0, "osm_sto_named": 0, "osm_sto_structured": 0}
        for code, _ in PILOT_REGIONS
    }
    iso_to_code = {iso: code for code, iso in PILOT_REGIONS}

    # 1. Fetch 9 regions directly in one SPARQL query
    direct_isos = [iso for code, iso in PILOT_REGIONS if code not in KYIV_CODES]
    iso_values = " ".join(f'"{iso}"' for iso in direct_isos)
    print(f"[1/3] Fetching 9 regions from QLever OSM Planet...", flush=True)
    rows_direct = run_qlever_query(DIRECT_ISO_SPARQL.replace("__ISO_VALUES__", iso_values))
    for b in rows_direct:
        code = iso_to_code[b["iso"]["value"]]
        counts[code]["osm_sto_total"] += 1
        if _is_named(b):
            counts[code]["osm_sto_named"] += 1
        if _is_structured(b):
            counts[code]["osm_sto_structured"] += 1
    print(f"    -> received {len(rows_direct)} POIs across 9 regions", flush=True)

    # 2. Fetch exact polygons for Kyiv City (R421866) and Kyiv Oblast (R71248) from Nominatim
    print("[2/3] Fetching Kyiv City & Kyiv Oblast polygons from OSM Nominatim...", flush=True)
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

    # 3. Fetch POIs inside Kyiv region bounding box and assign to Kyiv City vs Kyiv Oblast
    print("[3/3] Fetching Kyiv bbox POIs from QLever and classifying by exact boundary...", flush=True)
    rows_kyiv = run_qlever_query(BBOX_SPARQL.replace("__BBOX_WKT__", bbox_wkt))
    for b in rows_kyiv:
        pt = _wkt_center(b["wkt"]["value"])
        if pt is None:
            continue
        lon, lat = pt
        if _point_in_polygons(lon, lat, kyiv_city_polys):
            target = "80"
        elif _point_in_polygons(lon, lat, kyiv_oblast_polys):
            target = "32"
        else:
            continue

        counts[target]["osm_sto_total"] += 1
        if _is_named(b):
            counts[target]["osm_sto_named"] += 1
        if _is_structured(b):
            counts[target]["osm_sto_structured"] += 1

    print(
        f"    -> Kyiv City={counts['80']['osm_sto_total']} "
        f"(structured={counts['80']['osm_sto_structured']}), "
        f"Kyiv Oblast={counts['32']['osm_sto_total']} "
        f"(structured={counts['32']['osm_sto_structured']})",
        flush=True,
    )

    snapshot_date = date.today().isoformat()
    out_rows = []
    for reg_code, iso_code in PILOT_REGIONS:
        c = counts[reg_code]
        out_rows.append({
            "region_code": reg_code,
            "iso_code": iso_code,
            "region_name": REGIONS_SHORT[reg_code],
            "osm_sto_total": c["osm_sto_total"],
            "osm_sto_named": c["osm_sto_named"],
            "osm_sto_structured": c["osm_sto_structured"],
            "snapshot_date": snapshot_date,
        })
    return pd.DataFrame(out_rows)


def load_or_fetch_osm_counts(cache_path: Path, refresh: bool = False) -> pd.DataFrame:
    """Load cached OSM STO snapshot or fetch fresh counts from QLever + Nominatim."""
    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, dtype={"region_code": str})
        cached["region_code"] = cached["region_code"].str.zfill(2)
        if len(cached) == len(PILOT_REGIONS):
            print(f"Loaded cached OSM snapshot: {cache_path} ({len(cached)} regions)")
            return cached

    osm_df = fetch_osm_counts_qlever()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    osm_df.to_csv(cache_path, index=False)
    print(f"Saved OSM snapshot to: {cache_path}")
    return osm_df


def run_competition_pilot(
    df: pd.DataFrame,
    osm_df: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    fleet = build_unique_fleet_full(df)
    pilot_codes = set(osm_df["region_code"].tolist())
    fleet = fleet[fleet["region_code"].isin(pilot_codes)].copy()

    fleet["age_2025"] = np.maximum(0, ANALYSIS_YEAR - fleet["make_year"].astype(int))
    fleet["model_clean"] = normalize_model(fleet["brand"], fleet["model"])
    fleet["segment"] = assign_value_segment(
        fleet["brand"], fleet["model_clean"], fleet["age_2025"], fleet["capacity"]
    )

    is_commercial = fleet["segment"].isin([
        "1. Premium & Upper (High Check)",
        "3. Core Mass-Market (0-15 yrs)",
    ])

    fleet_agg = fleet.groupby("region_code").agg(
        unique_vins=("vin_clean", "count"),
        target_vins_8_15=("age_2025", lambda s: int(s.between(8, 15).sum())),
    )
    fleet_agg["commercial_vins"] = (
        fleet[is_commercial].groupby("region_code")["vin_clean"].count()
    )
    fleet_agg["premium_vins"] = (
        fleet[fleet["segment"] == "1. Premium & Upper (High Check)"]
        .groupby("region_code")["vin_clean"]
        .count()
    )
    fleet_agg = fleet_agg.fillna(0).astype(int).reset_index()

    merged = osm_df.merge(fleet_agg, on="region_code", how="inner")
    merged["structured_sto_share_pct"] = (
        merged["osm_sto_structured"] / merged["osm_sto_total"].replace(0, np.nan) * 100.0
    ).round(1)
    merged["vins_per_sto"] = (
        merged["unique_vins"] / merged["osm_sto_total"].replace(0, np.nan)
    ).round(0)
    merged["target_8_15_per_sto"] = (
        merged["target_vins_8_15"] / merged["osm_sto_total"].replace(0, np.nan)
    ).round(0)
    merged["commercial_vins_per_sto"] = (
        merged["commercial_vins"] / merged["osm_sto_total"].replace(0, np.nan)
    ).round(0)
    merged["commercial_per_structured_sto"] = (
        merged["commercial_vins"] / merged["osm_sto_structured"].replace(0, np.nan)
    ).round(0)

    merged = merged.sort_values("target_8_15_per_sto", ascending=False).reset_index(drop=True)
    merged.to_csv(tables_dir / "sto_competition_pilot_osm.csv", index=False)

    # --- Chart py_06: Demand vs OSM STO Supply Saturation (11-Region Pilot) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=150)

    x = merged["osm_sto_total"].to_numpy()
    y = merged["target_vins_8_15"].to_numpy() / 1000.0
    sizes = (merged["commercial_vins"].to_numpy() / merged["unique_vins"].to_numpy()) * 650.0
    med_ratio = float(merged["target_8_15_per_sto"].median())

    x_line = np.linspace(0, max(x) * 1.08, 100)
    ax1.plot(
        x_line,
        (x_line * med_ratio) / 1000.0,
        linestyle="--",
        color="#888888",
        linewidth=1.3,
        label=f"Медіана пілоту ({med_ratio:.0f} ціль. авто / 1 СТО)",
    )

    colors = [
        "#1f4e78" if code in {"80", "46", "32"}
        else ("#ed7d31" if code in {"12", "51"} else "#70ad47")
        for code in merged["region_code"]
    ]
    ax1.scatter(x, y, s=sizes, c=colors, alpha=0.85, edgecolors="#222222", linewidth=0.8)

    offsets = {
        "80": (-46, 12),
        "56": (-22, 11),
        "05": (8, 7),
        "68": (-52, -16),
        "53": (8, -15),
        "26": (10, 2),
    }
    for _, row in merged.iterrows():
        dx, dy = offsets.get(row["region_code"], (7, 4))
        ax1.annotate(
            row["region_name"],
            (row["osm_sto_total"], row["target_vins_8_15"] / 1000.0),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
        )

    ax1.set_xlim(0, max(x) * 1.18)
    ax1.set_ylim(0, max(y) * 1.15)
    ax1.set_xlabel("Кількість СТО в OpenStreetMap (од.)")
    ax1.set_ylabel("Цільовий парк 8–15 років (тис. унікальних VIN)")
    ax1.set_title("Попит (VIN 8–15 р.) vs Пропозиція СТО (OSM, 11 регіонів)")
    ax1.legend(loc="upper left", fontsize=8.5)

    bar_df = merged.sort_values("target_8_15_per_sto", ascending=True)
    y_pos = np.arange(len(bar_df))
    bar_colors = [
        "#1f4e78" if code in {"80", "46", "32"}
        else ("#ed7d31" if code in {"12", "51"} else "#70ad47")
        for code in bar_df["region_code"]
    ]
    vals = bar_df["target_8_15_per_sto"].to_numpy()
    ax2.barh(y_pos, vals, color=bar_colors)
    ax2.axvline(med_ratio, color="#888888", linestyle="--", linewidth=1.2)

    for i, row in enumerate(bar_df.itertuples()):
        ax2.text(
            row.target_8_15_per_sto + max(vals) * 0.015,
            i,
            f"{row.target_8_15_per_sto:.0f} (СТО: {row.osm_sto_total})",
            va="center",
            fontsize=8.3,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(bar_df["region_name"])
    ax2.set_xlim(0, max(vals) * 1.35)
    ax2.set_xlabel("Цільових авто 8–15 р. на 1 СТО в OSM (проксі завантаження)")
    ax2.set_title("Навантаження на 1 СТО (синій=Стійкий Tier 1, помар.=Умовний)")

    plt.tight_layout()
    fig.savefig(figures_dir / "py_06_sto_competition_pilot.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== Competition Pilot: Active Fleet vs OSM STO Supply (11 Regions) ===")
    cols = [
        "region_name",
        "osm_sto_total",
        "osm_sto_structured",
        "target_vins_8_15",
        "target_8_15_per_sto",
        "commercial_vins_per_sto",
        "commercial_per_structured_sto",
    ]
    print(merged[cols].to_string(index=False))
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="OSM STO competition pilot analysis.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-fetch live counts from QLever + Nominatim instead of using local CSV cache.",
    )
    args = parser.parse_args()

    base = Path(__file__).resolve().parents[2]
    parquet_path = base / "data" / "processed" / "fact_registrations.parquet"
    cache_path = base / "data" / "external" / "osm_sto_pilot.csv"
    tables_dir = base / "reports"
    figures_dir = base / "reports" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    osm_df = load_or_fetch_osm_counts(cache_path, refresh=args.refresh)
    df = pd.read_parquet(parquet_path)
    run_competition_pilot(df, osm_df, tables_dir, figures_dir)


if __name__ == "__main__":
    main()