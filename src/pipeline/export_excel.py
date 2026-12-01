from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from src.pipeline.validate import compute_unique_vin_fleet


REGIONS = {
    "01": "АР Крим", "05": "Вінницька область", "07": "Волинська область",
    "12": "Дніпропетровська область", "14": "Донецька область", "18": "Житомирська область",
    "21": "Закарпатська область", "23": "Запорізька область", "26": "Івано-Франківська область",
    "32": "Київська область", "35": "Кіровоградська область", "44": "Луганська область",
    "46": "Львівська область", "48": "Миколаївська область", "51": "Одеська область",
    "53": "Полтавська область", "56": "Рівненська область", "59": "Сумська область",
    "61": "Тернопільська область", "63": "Харківська область", "65": "Херсонська область",
    "68": "Хмельницька область", "71": "Черкаська область", "73": "Чернівецька область",
    "74": "Чернігівська область", "80": "м. Київ", "85": "м. Севастополь",
    "00": "Невизначений регіон",
}


def build_excel_workbook(parquet_path: Path, out_xlsx: Path) -> None:
    df = pd.read_parquet(parquet_path)

    # Агрегат угод по регіонах
    reg_deals = (
        df.groupby("region_code", as_index=False)
        .agg(
            deals_total=("reg_year", "count"),
            deals_p=("person_type", lambda s: int((s == "P").sum())),
            deals_j=("person_type", lambda s: int((s == "J").sum())),
            deals_age_8_15=("car_age_at_deal", lambda s: int(s.between(8, 15).sum())),
            ev_deals=("fuel_id", lambda s: int((s == 4).sum())),
            avg_age_at_deal=("car_age_at_deal", "mean"),
        )
    )

    # Унікальні валідні VIN (узгоджена дедуплікація з SQL vw_unique_fleet_vin)
    last_vin = compute_unique_vin_fleet(df)
    last_vin["age_2025"] = np.maximum(0, 2025 - last_vin["make_year"])

    reg_vin = (
        last_vin.groupby("region_code", as_index=False)
        .agg(
            unique_vins_total=("vin_clean", "count"),
            unique_vins_age_8_15=("age_2025", lambda s: int(s.between(8, 15).sum())),
        )
    )

    reg_all = reg_deals.merge(reg_vin, on="region_code", how="left").fillna(0)
    reg_all["region_name"] = reg_all["region_code"].map(REGIONS).fillna("Інше")
    reg_all["ev_share_pct"] = np.where(
        reg_all["deals_total"] > 0,
        np.round(reg_all["ev_deals"] / reg_all["deals_total"] * 100, 2),
        0.0,
    )
    reg_all["avg_age_at_deal"] = np.round(reg_all["avg_age_at_deal"], 2)
    reg_all["unique_vins_total"] = reg_all["unique_vins_total"].astype(np.int64)
    reg_all["unique_vins_age_8_15"] = reg_all["unique_vins_age_8_15"].astype(np.int64)

    reg_all = reg_all[[
        "region_code", "region_name", "deals_total", "deals_p", "deals_j",
        "deals_age_8_15", "unique_vins_total", "unique_vins_age_8_15",
        "ev_deals", "ev_share_pct", "avg_age_at_deal",
    ]].sort_values("deals_total", ascending=False).reset_index(drop=True)

    # Звірка по роках
    year_rec = (
        df.groupby("reg_year", as_index=False)
        .agg(
            total_deals=("reg_year", "count"),
            person_p_deals=("person_type", lambda s: int((s == "P").sum())),
            person_j_deals=("person_type", lambda s: int((s == "J").sum())),
            ev_deals=("fuel_id", lambda s: int((s == 4).sum())),
            avg_age_at_deal=("car_age_at_deal", lambda s: round(float(s.mean()), 2)),
        )
        .sort_values("reg_year")
        .reset_index(drop=True)
    )

    # Зведена таблиця контролю якості та звірки SQL <-> Python
    reconciliation_df = pd.DataFrame({
        "Check_Metric": [
            "Total Cleaned Passenger Deals (2021-2025)",
            "Target STO Deals (Car Age 8-15 Years)",
            "EV Deals (fuel_id = 4)",
            "Unique Valid 17-Char VINs",
            "Regions Mapped (Excluding Unknown '00')",
        ],
        "SQL_Value": [6647454, 2622615, 307088, 4235688, 27],
        "Python_Value": [
            int(len(df)),
            int(df["car_age_at_deal"].between(8, 15).sum()),
            int((df["fuel_id"] == 4).sum()),
            int(len(last_vin)),
            int((reg_all["region_code"] != "00").sum()),
        ],
    })

    readme_df = pd.DataFrame({
        "Section": [
            "README",
            "Assumptions",
            "Regional_Model",
            "Year_Reconciliation",
            "Data_Reconciliation",
            "Key_Limitations",
        ],
        "Description_UA": [
            "Опис структури книги, термінології та ключових обмежень.",
            "Параметри сценаріїв (пороги угод/EV та ваги скорингу). Зміна значень автоматично перераховує скор та Tier на аркуші Regional_Model.",
            "Регіональні показники угод, проксі унікального парку за VIN, частки EV та динамічні формули Composite_Score і STO_Tier.",
            "Річна звірка кількості угод, розріз фізосіб (P) / юросіб (J) та частки EV.",
            "Автоматична звірка підсумкових метрик між SQL-моделлю та Python-пайплайном.",
            "1) Угоди != фізичний автопарк; 2) Юрособи (person_type='J') зміщують статистику у бік м. Києва; 3) Адреса реєстрації != місце експлуатації.",
        ],
    })

    assumptions_df = pd.DataFrame({
        "Parameter": [
            "Tier1_Min_Deals_8_15",
            "Tier2_Min_Deals_8_15",
            "Min_EV_Share_Pct",
            "Weight_Deals_8_15",
            "Weight_Unique_VIN_8_15",
            "Weight_EV_Share",
        ],
        "Active_Value": [130000, 75000, 4.5, 0.45, 0.35, 0.20],
        "Conservative_Case": [150000, 90000, 5.5, 0.40, 0.40, 0.20],
        "EV_Growth_Case": [110000, 65000, 4.0, 0.35, 0.30, 0.35],
        "Note_UA": [
            "Поріг угод (8–15 років) для Tier 1 (використовується у формулах Regional_Model)",
            "Поріг угод (8–15 років) для Tier 2",
            "Поріг частки EV (%) для пріоритетного сегмента",
            "Вага нормованих угод з авто 8–15 років у Composite_Score",
            "Вага нормованого унікального парку (VIN) 8–15 років у Composite_Score",
            "Вага нормованої частки EV у Composite_Score",
        ],
    })

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        readme_df.to_excel(writer, sheet_name="README", index=False)
        assumptions_df.to_excel(writer, sheet_name="Assumptions", index=False)
        reg_all.to_excel(writer, sheet_name="Regional_Model", index=False)
        year_rec.to_excel(writer, sheet_name="Year_Reconciliation", index=False)
        reconciliation_df.to_excel(writer, sheet_name="Data_Reconciliation", index=False)

    # Додаємо живі Excel-формулы на аркуші Regional_Model та Data_Reconciliation
    wb = load_workbook(out_xlsx)
    ws_reg = wb["Regional_Model"]
    last_row = len(reg_all) + 1

    ws_reg["L1"] = "Composite_Score"
    ws_reg["M1"] = "STO_Tier"
    for r in range(2, last_row + 1):
        # Нормований композитний скор (0..100) із посиланнями на ваги у Assumptions!B5:B7
        ws_reg[f"L{r}"] = (
            f"=ROUND(100*("
            f"Assumptions!$B$5*(F{r}/MAX($F$2:$F${last_row})) + "
            f"Assumptions!$B$6*(H{r}/MAX($H$2:$H${last_row})) + "
            f"Assumptions!$B$7*(J{r}/MAX($J$2:$J${last_row}))"
            f"), 2)"
        )
        # Категорія пріоритету із посиланнями на пороги у Assumptions!B2:B4
        ws_reg[f"M{r}"] = (
            f'=IF(AND(F{r}>=Assumptions!$B$2, J{r}>=Assumptions!$B$4), "Tier 1 (Priority)", '
            f'IF(F{r}>=Assumptions!$B$3, "Tier 2 (Secondary)", "Tier 3 (Monitor)"))'
        )

    ws_rec = wb["Data_Reconciliation"]
    ws_rec["D1"] = "Difference"
    ws_rec["E1"] = "Status"
    for r in range(2, len(reconciliation_df) + 2):
        ws_rec[f"D{r}"] = f"=C{r}-B{r}"
        ws_rec[f"E{r}"] = f'=IF(D{r}=0, "OK", "MISMATCH")'

    wb.save(out_xlsx)


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2]
    build_excel_workbook(
        base / "data" / "processed" / "fact_registrations.parquet",
        base / "excel" / "data_audit_and_scenarios.xlsx",
    )
    print("Excel workbook created: excel/data_audit_and_scenarios.xlsx")