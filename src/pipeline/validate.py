from pathlib import Path
import pandas as pd


def load_sql_region_reference(ref_path: Path) -> pd.DataFrame:
    ref = pd.read_csv(ref_path, dtype={"region_code": str})
    ref["region_code"] = ref["region_code"].fillna("").str.strip().str.zfill(2)
    for col in ["total_deals", "target_sto_deals", "ev_deals"]:
        ref[col] = pd.to_numeric(ref[col], errors="raise").astype("int64")
    return ref.sort_values("region_code").reset_index(drop=True)


def validate_dataframe(df: pd.DataFrame, ref_path: Path | None = None) -> dict[str, bool]:
    checks = {
        "non_empty": len(df) > 0,
        "no_null_reg_date": df["reg_date"].isna().sum() == 0,
        "no_null_region": df["region_code"].isna().sum() == 0,
        "valid_fuel_ids": set(df["fuel_id"].unique()).issubset({1, 2, 3, 4, 5, 6}),
        "non_negative_age": (df["car_age_at_deal"] >= 0).all(),
        "valid_vin_lengths": df["vin_clean"].dropna().str.len().eq(17).all(),
    }

    if ref_path is not None and ref_path.exists():
        ref = load_sql_region_reference(ref_path)
        py_reg = (
            df.assign(
                region_code=df["region_code"].astype(str).str.strip().str.zfill(2),
                is_target=(df["car_age_at_deal"].between(8, 15)).astype("int64"),
                is_ev=(df["fuel_id"] == 4).astype("int64"),
            )
            .groupby("region_code", as_index=False)
            .agg(
                total_deals=("reg_date", "count"),
                target_sto_deals=("is_target", "sum"),
                ev_deals=("is_ev", "sum"),
            )
            .sort_values("region_code")
            .reset_index(drop=True)
        )
        checks["total_matches_sql"] = int(py_reg["total_deals"].sum()) == int(ref["total_deals"].sum())
        checks["regions_total_match_sql"] = py_reg[["region_code", "total_deals"]].equals(
            ref[["region_code", "total_deals"]]
        )
        checks["regions_target_sto_match_sql"] = py_reg[["region_code", "target_sto_deals"]].equals(
            ref[["region_code", "target_sto_deals"]]
        )
        checks["regions_ev_match_sql"] = py_reg[["region_code", "ev_deals"]].equals(
            ref[["region_code", "ev_deals"]]
        )

    return checks


def compute_unique_vin_fleet(df: pd.DataFrame) -> pd.DataFrame:
    # Аналог SQL vw_unique_fleet_vin: последняя регистрация на каждый валидный VIN
    df_vin = df[df["vin_clean"].notna()].copy()
    df_vin["row_order"] = range(len(df_vin))
    df_vin = df_vin.sort_values(["reg_date", "row_order"], ascending=[False, False])
    fleet = df_vin.drop_duplicates(subset=["vin_clean"], keep="first").drop(columns=["row_order"])
    return fleet


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    parquet_path = base_dir / "data" / "processed" / "fact_registrations.parquet"
    ref_csv_path = base_dir / "docs" / "sql_region_reference.csv"

    df_clean = pd.read_parquet(parquet_path)
    results = validate_dataframe(df_clean, ref_csv_path)

    print("=== SQL <-> Python Reconciliation ===")
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    fleet_vin = compute_unique_vin_fleet(df_clean)
    print(f"\nTotal cleaned deals: {len(df_clean):,}")
    print(f"Unique valid VINs (17 chars): {len(fleet_vin):,}")

    if not all(results.values()):
        raise SystemExit(1)