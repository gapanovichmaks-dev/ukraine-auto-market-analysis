from pathlib import Path
import numpy as np
import pandas as pd


VALID_OPERS = {"105", "70", "71", "100", "308", "314", "315", "322"}
INVALID_VINS = {"", "0", "NONE", "NULL", "NAN", "ВІДСУТНІЙ", "БЕЗ НОМЕРА", "НЕ ВКАЗАНО"}


def map_fuel_group(series: pd.Series) -> pd.Series:
    s = series.fillna("").astype(str).str.strip().str.upper()
    conditions = [
        s == "БЕНЗИН",
        s == "ДИЗЕЛЬНЕ ПАЛИВО",
        s.isin(["БЕНЗИН АБО ГАЗ", "ГАЗ", "ДИЗЕЛЬНЕ ПАЛИВО АБО ГАЗ", "ГАЗ МЕТАН", "ГАЗ ПРОПАН-БУТАН"]),
        s == "ЕЛЕКТРО",
        s.isin(["БЕНЗИН АБО ЕЛЕКТРО", "ДИЗЕЛЬНЕ ПАЛИВО АБО ЕЛЕКТРО", "ЕЛЕКТРО АБО БЕНЗИН", "ЕЛЕКТРО АБО ДИЗЕЛЬНЕ ПАЛИВО"]),
    ]
    choices = [1, 2, 3, 4, 5]
    return np.select(conditions, choices, default=6)


def clean_vin(series: pd.Series) -> pd.Series:
    s = series.fillna("").astype(str).str.strip().str.upper()
    # Keep only ISO 3779 17-character VINs without placeholders or all-zero strings
    is_valid = (
        (s.str.len() == 17)
        & (~s.isin(INVALID_VINS))
        & (~s.str.fullmatch(r"0+"))
        & (s.str.fullmatch(r"[A-HJ-NPR-Z0-9]{17}"))
    )
    return s.where(is_valid, np.nan)


def clean_capacity(series: pd.Series) -> pd.Series:
    # Parse engine displacement (cc); convert zeros and invalid values to NA (e.g., EVs)
    num = pd.to_numeric(
        series.astype("object").fillna("").astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )
    return num.where(num > 0).round().astype("Int64")


def clean_chunk(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()

    df = df[df["kind"].astype(str).str.strip().str.upper() == "ЛЕГКОВИЙ"].copy()
    df["oper_code"] = df["oper_code"].astype(str).str.strip()
    df = df[df["oper_code"].isin(VALID_OPERS)]

    reg_dt = pd.to_datetime(df["d_reg"].astype(str).str.strip(), format="%d.%m.%Y", errors="coerce")
    mask_short = reg_dt.isna()
    if mask_short.any():
        reg_dt.loc[mask_short] = pd.to_datetime(
            df.loc[mask_short, "d_reg"].astype(str).str.strip(),
            format="%d.%m.%y",
            errors="coerce",
        )

    make_year = pd.to_numeric(df["make_year"], errors="coerce")
    brand = df["brand"].fillna("").astype(str).str.strip().str.upper()

    valid = reg_dt.notna() & make_year.between(1950, 2026) & (brand != "")
    df = df.loc[valid].copy()
    reg_dt = reg_dt.loc[valid]
    make_year = make_year.loc[valid].astype(np.int16)

    # Strip trailing '.0' from numeric casts and restore leading zeros for 10-digit KOATUU codes
    koatuu = df["reg_addr_koatuu"].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(10)
    region_code = koatuu.str[:2]
    person_raw = df["person"].fillna("P").astype(str).str.strip().str.upper()
    person_type = np.where(person_raw.isin(["P", "J"]), person_raw, "P")

    car_age_at_deal = np.maximum(0, reg_dt.dt.year.astype(np.int16) - make_year)

    model_raw = df["model"] if "model" in df.columns else pd.Series("", index=df.index)
    model = model_raw.fillna("").astype(str).str.strip().str.upper()

    capacity_raw = df["capacity"] if "capacity" in df.columns else pd.Series(pd.NA, index=df.index, dtype="object")
    capacity = clean_capacity(capacity_raw)

    out = pd.DataFrame({
        "vin_clean": clean_vin(df["vin"]),
        "reg_date": reg_dt.dt.date,
        "reg_year": reg_dt.dt.year.astype(np.int16),
        "reg_month": reg_dt.dt.month.astype(np.int8),
        "region_code": region_code,
        "oper_code": df["oper_code"],
        "fuel_id": map_fuel_group(df["fuel"]).astype(np.int8),
        "person_type": person_type,
        "brand": brand.loc[valid],
        "model": model,
        "make_year": make_year,
        "car_age_at_deal": car_age_at_deal.astype(np.int16),
        "capacity": capacity,
    })
    return out


def run_pipeline(raw_files: list[Path], output_path: Path, chunksize: int = 250_000) -> pd.DataFrame:
    chunks = []
    for file_path in raw_files:
        if not file_path.exists():
            continue
        # Read all columns as strings to preserve leading zeros in KOATUU codes
        for chunk in pd.read_csv(file_path, sep=";", encoding="utf-8", dtype=str, chunksize=chunksize):
            cleaned = clean_chunk(chunk)
            if not cleaned.empty:
                chunks.append(cleaned)

    result = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not result.empty:
        result.to_parquet(output_path, index=False)
    return result


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    years = [2021, 2022, 2023, 2024, 2025]
    files = [base_dir / "raw_data" / f"{y}.csv" for y in years]
    out_file = base_dir / "data" / "processed" / "fact_registrations.parquet"
    df_clean = run_pipeline(files, out_file)
    print(f"Done. Rows: {len(df_clean):,}")