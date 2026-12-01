from pathlib import Path
import pandas as pd
from src.pipeline.load_clean import clean_chunk, clean_vin, map_fuel_group
from src.pipeline.validate import validate_dataframe


def test_fuel_mapping():
    s = pd.Series(["БЕНЗИН", "ЕЛЕКТРО", "БЕНЗИН АБО ЕЛЕКТРО", "ГАЗ", "НЕВІДОМЕ"])
    result = list(map_fuel_group(s))
    assert result == [1, 4, 5, 3, 6]


def test_vin_validation():
    vins = pd.Series([
        "WVWZZZ3CZWE123456",  # валідний 17 символів
        "00000000000000000",  # заглушка з нулів
        "JT12345",            # занадто короткий
        "ВІДСУТНІЙ",          # текстова заглушка
        "WBAZZZ1234567890I",  # містить заборонену літеру I
    ])
    cleaned = clean_vin(vins)
    assert cleaned.iloc[0] == "WVWZZZ3CZWE123456"
    assert cleaned.iloc[1:].isna().all()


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
    assert cleaned.iloc[0]["region_code"] == "05"  # Вінницька область (ведучий нуль відновлено)
    assert cleaned.iloc[1]["region_code"] == "07"  # Волинська область
    assert cleaned.iloc[1]["reg_year"] == 2023     # Короткий формат дати %d.%m.%y розпізнано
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