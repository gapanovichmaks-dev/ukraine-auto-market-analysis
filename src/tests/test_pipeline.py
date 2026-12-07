from pathlib import Path
import numpy as np
import pandas as pd
from src.pipeline.load_clean import clean_capacity, clean_chunk, clean_vin, map_fuel_group
from src.pipeline.validate import validate_dataframe
from src.analysis.fleet_segments import assign_value_segment, normalize_model


def test_fuel_mapping():
    s = pd.Series(["БЕНЗИН", "ЕЛЕКТРО", "БЕНЗИН АБО ЕЛЕКТРО", "ГАЗ", "НЕВІДОМЕ"])
    result = list(map_fuel_group(s))
    assert result == [1, 4, 5, 3, 6]


def test_vin_validation():
    vins = pd.Series([
        "WVWZZZ3CZWE123456",  # valid 17-char ISO 3779 VIN
        "00000000000000000",  # all-zero placeholder
        "JT12345",            # too short
        "ВІДСУТНІЙ",          # text placeholder
        "WBAZZZ1234567890I",  # forbidden letter I
    ])
    cleaned = clean_vin(vins)
    assert cleaned.iloc[0] == "WVWZZZ3CZWE123456"
    assert cleaned.iloc[1:].isna().all()


def test_clean_capacity():
    raw = pd.Series(["1998", "1560,0", "0", "", "N/A", None, np.nan])
    cleaned = clean_capacity(raw)
    assert cleaned.iloc[0] == 1998
    assert cleaned.iloc[1] == 1560
    assert cleaned.iloc[2:].isna().all()


def test_clean_chunk_koatuu_leading_zero_and_short_date():
    sample = pd.DataFrame({
        "kind": ["ЛЕГКОВИЙ", "ЛЕГКОВИЙ", "ВАНТАЖНИЙ", "ЛЕГКОВИЙ"],
        "oper_code": ["105", "315", "105", "999"],
        "d_reg": ["15.05.2024", "07.11.23", "15.05.2024", "15.05.2024"],
        "make_year": ["2020", "2015", "2020", "2020"],
        "brand": ["Toyota", "Volkswagen", "MAN", "BMW"],
        "reg_addr_koatuu": ["510100000.0", "0710100000", "8000000000", "8000000000"],
        "person": ["P", "J", "J", "P"],
        "fuel": ["БЕНЗИН", "ЕЛЕКТРО", "ДИЗЕЛЬНЕ ПАЛИВО", "БЕНЗИН"],
        "vin": ["JTDBR32E123456789", "WVWZZZ1KZ6W123456", "WMA123", "WBA123"],
    })
    cleaned = clean_chunk(sample)
    assert len(cleaned) == 2
    assert cleaned.iloc[0]["region_code"] == "05"  # Vinnytsia leading zero restored
    assert cleaned.iloc[1]["region_code"] == "07"  # Volyn region code
    assert cleaned.iloc[1]["reg_year"] == 2023     # Short date format %d.%m.%y parsed
    assert cleaned.iloc[1]["car_age_at_deal"] == 8


def test_validate_dataframe_with_reference(tmp_path: Path):
    df = pd.DataFrame({
        "vin_clean": ["WVWZZZ1KZ6W123456", None],
        "reg_date": pd.to_datetime(["2024-05-15", "2024-06-10"]).date,
        "reg_year": [2024, 2024],
        "reg_month": [5, 6],
        "region_code": ["05", "80"],
        "oper_code": ["105", "315"],
        "fuel_id": [4, 1],
        "person_type": ["P", "J"],
        "brand": ["VOLKSWAGEN", "TOYOTA"],
        "make_year": [2014, 2020],
        "car_age_at_deal": [10, 4],
    })
    ref_csv = tmp_path / "ref.csv"
    ref_csv.write_text(
        "region_code,region_name,total_deals,target_sto_deals,ev_deals\n"
        "05,Вінницька область,1,1,1\n"
        "80,м. Київ,1,0,0\n",
        encoding="utf-8",
    )
    res = validate_dataframe(df, ref_csv)
    assert all(res.values())


def test_normalize_model():
    brands = pd.Series(["TOYOTA", "TOYOTA", "TOYOTA", "RENAULT", "HONDA"])
    models = pd.Series([
        "RAV-4 HYBRID",
        "LAND CRUISER PRADO 150",
        "LAND CRUISER 200",
        "MEGANE SCENIC",
        "CR-V LX",
    ])
    cleaned = list(normalize_model(brands, models))
    assert cleaned == ["RAV4", "LAND CRUISER PRADO", "LAND CRUISER", "SCENIC", "CR-V"]


def test_assign_value_segment():
    brands = pd.Series(["BMW", "BMW", "TOYOTA", "TOYOTA", "VOLKSWAGEN", "ВАЗ", "VOLKSWAGEN"])
    models = pd.Series(["X5", "X5", "LAND CRUISER", "YARIS", "CADDY", "2106", "PASSAT"])
    ages = pd.Series([5, 15, 6, 6, 5, 10, 17])
    caps = pd.Series([2993, 2993, 4461, 1329, 19684, 1568, 1968])

    segments = list(assign_value_segment(brands, models, ages, caps))
    assert segments == [
        "1. Premium & Upper (High Check)",   # fresh premium
        "2. Aging Premium (13+ yrs)",        # old premium
        "1. Premium & Upper (High Check)",   # flagship mass-market SUV
        "3. Core Mass-Market (0-15 yrs)",    # compact mass-market
        "3. Core Mass-Market (0-15 yrs)",    # outlier capacity (>8000 cc) ignored
        "4. Budget & Legacy (16+ / Economy)",# legacy budget brand
        "4. Budget & Legacy (16+ / Economy)",# mass-market 16+ yrs
    ]