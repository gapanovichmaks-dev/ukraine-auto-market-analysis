from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation
from src.pipeline.constants import REGIONS_FULL, REGIONS_SHORT
from src.pipeline.validate import compute_unique_vin_fleet, load_sql_region_reference


def build_excel_workbook(parquet_path: Path, ref_csv_path: Path, out_xlsx: Path) -> None:
    df = pd.read_parquet(parquet_path)
    df_known = df[df["region_code"].isin(REGIONS_SHORT)].copy()

    # Агрегат угод по 27 регіонах
    reg_deals = (
        df_known.groupby("region_code", as_index=False)
        .agg(
            deals_total=("reg_year", "count"),
            deals_p=("person_type", lambda s: int((s == "P").sum())),
            deals_j=("person_type", lambda s: int((s == "J").sum())),
            deals_age_8_15=("car_age_at_deal", lambda s: int(s.between(8, 15).sum())),
            avg_age_at_deal=("car_age_at_deal", "mean"),
        )
    )

    # Показники 2025 року для розрахунку актуальної частки EV (2025)
    df_2025 = df_known[df_known["reg_year"] == 2025]
    reg_2025 = (
        df_2025.groupby("region_code", as_index=False)
        .agg(
            deals_2025=("reg_year", "count"),
            ev_deals_2025=("fuel_id", lambda s: int((s == 4).sum())),
        )
    )

    # Унікальні валідні VIN (узгоджена дедуплікація з SQL vw_unique_fleet_vin)
    last_vin = compute_unique_vin_fleet(df_known)
    last_vin["age_2025"] = np.maximum(0, 2025 - last_vin["make_year"])

    reg_vin = (
        last_vin.groupby("region_code", as_index=False)
        .agg(
            unique_vins_total=("vin_clean", "count"),
            unique_vins_age_8_15=("age_2025", lambda s: int(s.between(8, 15).sum())),
        )
    )

    reg_all = (
        reg_deals.merge(reg_vin, on="region_code", how="left")
        .merge(reg_2025, on="region_code", how="left")
        .fillna(0)
    )
    reg_all["region_name"] = reg_all["region_code"].map(REGIONS_FULL).fillna("Інше")
    reg_all["avg_age_at_deal"] = np.round(reg_all["avg_age_at_deal"], 2)
    for col in ["unique_vins_total", "unique_vins_age_8_15", "deals_2025", "ev_deals_2025"]:
        reg_all[col] = reg_all[col].astype(np.int64)
    reg_all["ev_share_2025_pct"] = 0.0  # Заповнюється живою формулою нижче

    reg_all = reg_all[[
        "region_code", "region_name", "deals_total", "deals_p", "deals_j",
        "deals_age_8_15", "unique_vins_total", "unique_vins_age_8_15",
        "deals_2025", "ev_deals_2025", "ev_share_2025_pct", "avg_age_at_deal",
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

    # Підтягуємо еталонні SQL-суми напряму з docs/sql_region_reference.csv
    ref = load_sql_region_reference(ref_csv_path)
    reconciliation_df = pd.DataFrame({
        "Check_Metric": [
            "Total Cleaned Passenger Deals (2021-2025)",
            "Target STO Deals (Car Age 8-15 Years)",
            "EV Deals (fuel_id = 4, 2021-2025)",
            "Unique Valid 17-Char VINs (ISO 3779)",
            "Regions Mapped (Excluding Unknown '00')",
        ],
        "SQL_Value": [
            int(ref["total_deals"].sum()),
            int(ref["target_sto_deals"].sum()),
            int(ref["ev_deals"].sum()),
            4235688,  # Еталон із sql/06_data_quality_checks.sql (запит 5)
            int(len(ref)),
        ],
        "Python_Value": [
            int(len(df)),
            int(df["car_age_at_deal"].between(8, 15).sum()),
            int((df["fuel_id"] == 4).sum()),
            int(len(compute_unique_vin_fleet(df))),
            int(len(reg_all)),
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
            "Перемикач сценарію у комірці B2 (Base / Conservative / EV_Growth / Volume_Only) автоматично перераховує пороги, ваги та скор через INDEX/MATCH.",
            "Регіональні показники угод, проксі парку за VIN, частка EV за 2025 рік та динамічні формули Composite_Score і STO_Tier.",
            "Річна звірка кількості угод, розріз фізосіб (P) / юросіб (J) та кількості EV.",
            "Звірка підсумкових метрик між еталонною вигрузкою MySQL (docs/sql_region_reference.csv) та Python-пайплайном.",
            "1) Угоди != фізичний автопарк; 2) У Києві нижчий вік зумовлений і B2B (J), і вищою часткою нових авто (105); 3) Адреса реєстрації != місце експлуатації.",
        ],
    })

    assumptions_df = pd.DataFrame({
        "Parameter": [
            "Active_Scenario",
            "Tier1_Min_Deals_8_15",
            "Tier2_Min_Deals_8_15",
            "Min_EV_Share_2025_Pct",
            "Weight_Deals_8_15",
            "Weight_Unique_VIN_8_15",
            "Weight_EV_Share_2025",
        ],
        "Selected_Value": ["Base", 0, 0, 0, 0, 0, 0],
        "Base": ["Base", 130000, 75000, 10.0, 0.45, 0.35, 0.20],
        "Conservative": ["Conservative", 150000, 90000, 12.0, 0.40, 0.40, 0.20],
        "EV_Growth": ["EV_Growth", 110000, 65000, 11.0, 0.30, 0.25, 0.45],
        "Volume_Only": ["Volume_Only", 130000, 75000, 8.0, 0.55, 0.35, 0.10],
        "Note_UA": [
            "Оберіть сценарій у B2 (Base, Conservative, EV_Growth, Volume_Only)",
            "Поріг угод (8–15 років) для Tier 1",
            "Поріг угод (8–15 років) для Tier 2",
            "Поріг частки EV у 2025 році (%) для Tier 1",
            "Вага нормованих угод (8–15 років) у Composite_Score",
            "Вага нормованого парку VIN (8–15 років) у Composite_Score",
            "Вага нормованої частки EV (2025) у Composite_Score",
        ],
    })

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        readme_df.to_excel(writer, sheet_name="README", index=False)
        assumptions_df.to_excel(writer, sheet_name="Assumptions", index=False)
        reg_all.to_excel(writer, sheet_name="Regional_Model", index=False)
        year_rec.to_excel(writer, sheet_name="Year_Reconciliation", index=False)
        reconciliation_df.to_excel(writer, sheet_name="Data_Reconciliation", index=False)

    wb = load_workbook(out_xlsx)

    # 1. Динамічний перемикач сценарію INDEX/MATCH + випадаючий список у Assumptions!B2
    ws_assump = wb["Assumptions"]
    dv = DataValidation(type="list", formula1='"Base,Conservative,EV_Growth,Volume_Only"', allow_blank=False)
    ws_assump.add_data_validation(dv)
    dv.add("B2")
    for r in range(3, 9):
        ws_assump[f"B{r}"] = f"=INDEX(C{r}:F{r}, 1, MATCH($B$2, $C$1:$F$1, 0))"

    # 2. Живі формули на аркуші Regional_Model (EV 2025, Composite_Score, STO_Tier)
    ws_reg = wb["Regional_Model"]
    last_row = len(reg_all) + 1
    ws_reg["M1"] = "Composite_Score"
    ws_reg["N1"] = "STO_Tier"
    for r in range(2, last_row + 1):
        ws_reg[f"K{r}"] = f"=IF(I{r}>0, J{r}/I{r}*100, 0)"
        ws_reg[f"K{r}"].number_format = "0.00"
        ws_reg[f"M{r}"] = (
            f"=ROUND(100*("
            f"Assumptions!$B$6*(F{r}/MAX($F$2:$F${last_row})) + "
            f"Assumptions!$B$7*(H{r}/MAX($H$2:$H${last_row})) + "
            f"Assumptions!$B$8*(K{r}/MAX($K$2:$K${last_row}))"
            f"), 2)"
        )
        ws_reg[f"N{r}"] = (
            f'=IF(AND(F{r}>=Assumptions!$B$3, K{r}>=Assumptions!$B$5), "Tier 1 (Priority)", '
            f'IF(F{r}>=Assumptions!$B$4, "Tier 2 (Secondary)", "Tier 3 (Monitor)"))'
        )

    # 3. Формули звірки на Data_Reconciliation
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
        base / "docs" / "sql_region_reference.csv",
        base / "excel" / "data_audit_and_scenarios.xlsx",
    )
    print("Excel workbook created: excel/data_audit_and_scenarios.xlsx")