from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.pipeline.constants import REGIONS_SHORT
from src.pipeline.validate import compute_unique_vin_fleet


ANALYSIS_YEAR = 2025
MIN_VALID_CC = 600
MAX_VALID_CC = 8000

PREMIUM_BRANDS = {
    "BMW", "MERCEDES-BENZ", "AUDI", "LEXUS", "VOLVO", "LAND ROVER",
    "PORSCHE", "INFINITI", "TESLA", "JAGUAR", "CADILLAC", "ACURA",
    "LINCOLN", "MASERATI", "BENTLEY", "ROLLS-ROYCE", "FERRARI",
    "LAMBORGHINI", "ASTON MARTIN", "GENESIS", "ALFA ROMEO", "MINI",
}

LEGACY_BUDGET_BRANDS = {
    "ВАЗ", "LADA", "ЗАЗ", "DAEWOO", "ЗАЗ-DAEWOO", "ГАЗ", "УАЗ",
    "МОСКВИЧ", "ИЖ", "CHERY", "GEELY", "DACIA", "RAVON", "LIFAN",
    "GREAT WALL", "БОГДАН", "ЛУАЗ", "SENS",
}

UPPER_MASS_MODEL_PATTERNS = (
    r"LAND CRUISER|PRADO|HIGHLANDER|SEQUOIA|TUNDRA|TOUAREG|ARTEON|ATLAS|"
    r"GRAND CHEROKEE|WRANGLER|PAJERO|PATROL|PATHFINDER|ARMADA|PILOT|"
    r"EXPLORER|MUSTANG|F-150|F150|SUPERB|KODIAQ|SORENTO|TELLURIDE|"
    r"SANTA FE|PALISADE|CX-9|CX9|CAMARO|CORVETTE|SUBURBAN|TAHOE"
)


def normalize_model(brand: pd.Series, model: pd.Series) -> pd.Series:
    """Normalize high-volume model spelling variants while keeping original names elsewhere."""
    b = brand.fillna("").astype(str).str.strip().str.upper()
    m = model.fillna("").astype(str).str.strip().str.upper()
    m = m.str.replace(r"\s+", " ", regex=True)

    out = m.copy()

    # Toyota consolidations (RAV4 and Land Cruiser / Prado variants)
    is_toyota = b == "TOYOTA"
    out = np.where(is_toyota & m.str.contains(r"^RAV[\s-]?4", regex=True), "RAV4", out)
    out = np.where(
        is_toyota & m.str.contains(r"PRADO|LAND CRUISER\s*150", regex=True),
        "LAND CRUISER PRADO",
        out,
    )
    out = np.where(
        is_toyota & m.str.contains(r"^LAND CRUISER(?!\s+PRADO)", regex=True),
        "LAND CRUISER",
        out,
    )

    # Renault Megane Scenic -> SCENIC
    is_renault = b == "RENAULT"
    out = np.where(is_renault & m.str.contains(r"^MEGANE SCENIC", regex=True), "SCENIC", out)

    # Strip trailing trim/engine tokens for top mass models (e.g., CR-V LX -> CR-V)
    out_s = pd.Series(out, index=model.index, dtype="object").astype(str)
    out_s = out_s.str.replace(
        r"\s+(HYBRID|LX|EX|EX-L|SE|LE|XLE|LIMITED|SPORT|TOUR|TOURING|4MATIC|QUATTRO|XDRIVE|ALLROAD)$",
        "",
        regex=True,
    )
    return out_s.str.strip()


def assign_value_segment(
    brand: pd.Series,
    model_clean: pd.Series,
    age: pd.Series,
    capacity: pd.Series,
) -> pd.Series:
    """Classify vehicles into 4 service-check proxy segments using Brand x Model x Age x Capacity."""
    b = brand.fillna("").astype(str).str.strip().str.upper()
    m = model_clean.fillna("").astype(str).str.strip().str.upper()
    cap_num = pd.to_numeric(capacity, errors="coerce").astype("float64")
    cap_valid = cap_num.where(cap_num.between(MIN_VALID_CC, MAX_VALID_CC))

    is_premium = b.isin(PREMIUM_BRANDS)
    is_legacy = b.isin(LEGACY_BUDGET_BRANDS)
    is_upper_mass = (~is_premium) & (~is_legacy) & (age <= 10) & (
        cap_valid.ge(2500).fillna(False)
        | m.str.contains(UPPER_MASS_MODEL_PATTERNS, regex=True)
    )

    conditions = [
        (is_premium & (age <= 12)) | is_upper_mass,
        is_premium & (age >= 13),
        is_legacy | (age >= 16),
    ]
    choices = [
        "1. Premium & Upper (High Check)",
        "2. Aging Premium (13+ yrs)",
        "4. Budget & Legacy (16+ / Economy)",
    ]
    return pd.Series(
        np.select(conditions, choices, default="3. Core Mass-Market (0-15 yrs)"),
        index=brand.index,
    )


def build_unique_fleet_full(df: pd.DataFrame) -> pd.DataFrame:
    """Use project VIN deduplication and ensure model/capacity columns are preserved."""
    fleet = compute_unique_vin_fleet(df)
    if "model" in fleet.columns and "capacity" in fleet.columns:
        return fleet.copy()

    # Fallback if compute_unique_vin_fleet returned a subset of columns
    valid = df.dropna(subset=["vin_clean"]).copy()
    valid = valid.sort_values(["reg_date", "reg_year", "reg_month"])
    return valid.drop_duplicates(subset=["vin_clean"], keep="last").copy()


def run_segment_analysis(df: pd.DataFrame, tables_dir: Path, figures_dir: Path) -> None:
    fleet = build_unique_fleet_full(df)
    fleet = fleet[fleet["region_code"].isin(REGIONS_SHORT)].copy()
    fleet["region_name"] = fleet["region_code"].map(REGIONS_SHORT)
    fleet["age_2025"] = np.maximum(0, ANALYSIS_YEAR - fleet["make_year"].astype(int))
    fleet["model_clean"] = normalize_model(fleet["brand"], fleet["model"])
    fleet["segment"] = assign_value_segment(
        fleet["brand"], fleet["model_clean"], fleet["age_2025"], fleet["capacity"]
    )
    cap_num = pd.to_numeric(fleet["capacity"], errors="coerce").astype("float64")
    fleet["capacity_valid"] = cap_num.where(cap_num.between(MIN_VALID_CC, MAX_VALID_CC))

    # 1. National segment breakdown (unique active VINs)
    nat_seg = fleet["segment"].value_counts().sort_index()
    nat_df = pd.DataFrame({
        "segment": nat_seg.index,
        "unique_vins": nat_seg.values,
        "share_pct": (nat_seg.values / len(fleet) * 100.0).round(2),
    })
    nat_df.to_csv(tables_dir / "national_vehicle_segments_vin.csv", index=False)

    # 2. Regional segment breakdown (unique active VINs) + 2025 EV/Hybrid shares
    seg_counts = pd.crosstab(fleet["region_name"], fleet["segment"])
    seg_shares = seg_counts.div(seg_counts.sum(axis=1), axis=0) * 100.0
    reg_summary = pd.DataFrame({
        "unique_vins": seg_counts.sum(axis=1),
        "premium_upper_pct": seg_shares.get("1. Premium & Upper (High Check)", 0.0).round(2),
        "aging_premium_pct": seg_shares.get("2. Aging Premium (13+ yrs)", 0.0).round(2),
        "core_mass_pct": seg_shares.get("3. Core Mass-Market (0-15 yrs)", 0.0).round(2),
        "budget_legacy_pct": seg_shares.get("4. Budget & Legacy (16+ / Economy)", 0.0).round(2),
        "median_capacity_cc": fleet.groupby("region_name")["capacity_valid"].median().round(0),
        "median_age_2025": fleet.groupby("region_name")["age_2025"].median().round(1),
    })

    df_2025 = df[(df["reg_year"] == ANALYSIS_YEAR) & (df["region_code"].isin(REGIONS_SHORT))].copy()
    df_2025["region_name"] = df_2025["region_code"].map(REGIONS_SHORT)
    elec_2025 = df_2025.groupby("region_name")["fuel_id"].agg(
        deals_2025="count",
        ev_share_2025_pct=lambda s: round(float((s == 4).mean() * 100.0), 2),
        hybrid_share_2025_pct=lambda s: round(float((s == 5).mean() * 100.0), 2),
    )
    elec_2025["electrified_2025_pct"] = (
        elec_2025["ev_share_2025_pct"] + elec_2025["hybrid_share_2025_pct"]
    ).round(2)

    reg_summary = reg_summary.join(elec_2025).sort_values("unique_vins", ascending=False).reset_index()
    reg_summary.to_csv(tables_dir / "regional_segments_vin.csv", index=False)

    # 3. Top-5 brands and Top-5 normalized models for all regions (parts & scanner matrix)
    TOP_N = 10
    all_regions = reg_summary["region_name"].tolist()
    fleet["brand_model"] = fleet["brand"].astype(str) + " " + fleet["model_clean"].astype(str)
    top_rows = []
    for region in all_regions:
        sub = fleet[fleet["region_name"] == region]
        n_reg = len(sub)
        if n_reg == 0:
            continue
        top_brands = sub["brand"].value_counts().head(TOP_N)
        top_models = sub["brand_model"].value_counts().head(TOP_N)
        n_items = min(TOP_N, len(top_brands), len(top_models))
        for rank in range(1, n_items + 1):
            b_name = top_brands.index[rank - 1]
            b_cnt = int(top_brands.iloc[rank - 1])
            m_name = top_models.index[rank - 1]
            m_cnt = int(top_models.iloc[rank - 1])
            top_rows.append({
                "region_name": region,
                "rank": rank,
                "top_brand": b_name,
                "brand_vins": b_cnt,
                "brand_share_pct": round(b_cnt / n_reg * 100.0, 2),
                "top_model": m_name,
                "model_vins": m_cnt,
                "model_share_pct": round(m_cnt / n_reg * 100.0, 2),
            })
    top_bm_df = pd.DataFrame(top_rows)
    top_bm_df.to_csv(tables_dir / "regional_top_brands_models.csv", index=False)

    # 4. Yearly EV vs Hybrid trend (all deals 2021-2025)
    yr = df.groupby("reg_year")["fuel_id"].agg(
        total_deals="count",
        ev_deals=lambda s: int((s == 4).sum()),
        hybrid_deals=lambda s: int((s == 5).sum()),
    ).reset_index()
    yr["ev_share_pct"] = (yr["ev_deals"] / yr["total_deals"] * 100.0).round(2)
    yr["hybrid_share_pct"] = (yr["hybrid_deals"] / yr["total_deals"] * 100.0).round(2)
    yr["electrified_share_pct"] = (yr["ev_share_pct"] + yr["hybrid_share_pct"]).round(2)
    yr.to_csv(tables_dir / "electrified_yearly_trend.csv", index=False)

    # --- Chart py_04: Vehicle value/service segments across Top-10 regions ---
    top10 = reg_summary.head(10).sort_values("premium_upper_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=150)
    y = np.arange(len(top10))

    p1 = top10["premium_upper_pct"].to_numpy()
    p2 = top10["aging_premium_pct"].to_numpy()
    p3 = top10["core_mass_pct"].to_numpy()
    p4 = top10["budget_legacy_pct"].to_numpy()

    ax.barh(y, p1, color="#1f4e78", label="Преміум та бізнес-клас (високий чек)")
    ax.barh(y, p2, left=p1, color="#5b9bd5", label="Віковий преміум (13+ років)")
    ax.barh(y, p3, left=p1 + p2, color="#70ad47", label="Мас-маркет 0–15 р. (ядро СТО)")
    ax.barh(y, p4, left=p1 + p2 + p3, color="#bfbfbf", label="Бюджет / старий парк (16+ р. та економ)")

    for i in range(len(top10)):
        ax.text(p1[i] / 2, i, f"{p1[i]:.1f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(p1[i] + p2[i] + p3[i] / 2, i, f"{p3[i]:.1f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(p1[i] + p2[i] + p3[i] + p4[i] / 2, i, f"{p4[i]:.1f}%", va="center", ha="center", color="#222222", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(top10["region_name"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Структура унікального автопарку за VIN (% у 2025 р.)")
    ax.set_title("Проксі платоспроможності: структура парку у Топ-10 регіонах (відсортовано за часткою Преміум)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(figures_dir / "py_04_regional_vehicle_segments.png", bbox_inches="tight")
    plt.close(fig)

    # --- Chart py_05: EV vs Hybrid yearly trend & Top-10 electrified regions (2025) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=150)

    x = np.arange(len(yr))
    ax1.bar(x, yr["ev_share_pct"], width=0.55, color="#1f4e78", label="Чисті електро (EV)")
    ax1.bar(x, yr["hybrid_share_pct"], bottom=yr["ev_share_pct"], width=0.55, color="#70ad47", label="Гібриди (HEV/PHEV)")
    for i, row in yr.iterrows():
        ax1.text(i, row["electrified_share_pct"] + 0.35, f"{row['electrified_share_pct']:.2f}%", ha="center", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(yr["reg_year"].astype(str))
    ax1.set_ylabel("Частка у реєстраціях (%)")
    ax1.set_ylim(0, 17.5)
    ax1.set_title("Динаміка електрифікованого сегмента (2021–2025)")
    ax1.legend(loc="upper left")

    top10_el = (
        reg_summary[reg_summary["deals_2025"] >= 15_000]
        .sort_values("electrified_2025_pct", ascending=False)
        .head(10)
        .sort_values("electrified_2025_pct", ascending=True)
    )
    y2 = np.arange(len(top10_el))
    ev25 = top10_el["ev_share_2025_pct"].to_numpy()
    hy25 = top10_el["hybrid_share_2025_pct"].to_numpy()
    ax2.barh(y2, ev25, color="#1f4e78", label="Електро (EV) 2025")
    ax2.barh(y2, hy25, left=ev25, color="#70ad47", label="Гібриди (Hybrid) 2025")
    for i in range(len(top10_el)):
        tot = ev25[i] + hy25[i]
        ax2.text(tot + 0.3, i, f"{tot:.1f}% ({ev25[i]:.1f}% + {hy25[i]:.1f}%)", va="center", fontsize=8.3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(top10_el["region_name"])
    ax2.set_xlim(0, 31)
    ax2.set_xlabel("Частка у реєстраціях 2025 року (%)")
    ax2.set_title("Топ-10 областей за часткою EV + Hybrid у 2025 році")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(figures_dir / "py_05_electrified_ev_vs_hybrid.png", bbox_inches="tight")
    plt.close(fig)

    # Console summary
    print("=== 1. National Unique VIN Segments (2025 age proxy) ===")
    print(nat_df.to_string(index=False))
    print("\n=== 2. Top-10 Regions: Segment Structure & Electrified Share (2025) ===")
    cols = [
        "region_name", "unique_vins", "premium_upper_pct",
        "aging_premium_pct", "core_mass_pct", "budget_legacy_pct",
        "ev_share_2025_pct", "hybrid_share_2025_pct", "electrified_2025_pct",
    ]
    print(reg_summary.head(10)[cols].to_string(index=False))
    print("\n=== 3. Yearly EV + Hybrid Trend (2021-2025) ===")
    print(yr.to_string(index=False))
    print("\n=== 4. Top-3 Models in Top-5 Priority Regions ===")
    top5_names = all_regions[:5]
    print(
        top_bm_df[top_bm_df["region_name"].isin(top5_names) & (top_bm_df["rank"] <= 3)][
            ["region_name", "rank", "top_brand", "brand_share_pct", "top_model", "model_share_pct"]
        ].to_string(index=False)
    )


def main() -> None:
    base = Path(__file__).resolve().parents[2]
    parquet_path = base / "data" / "processed" / "fact_registrations.parquet"
    tables_dir = base / "reports"
    figures_dir = base / "reports" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    df = pd.read_parquet(parquet_path)
    run_segment_analysis(df, tables_dir, figures_dir)


if __name__ == "__main__":
    main()