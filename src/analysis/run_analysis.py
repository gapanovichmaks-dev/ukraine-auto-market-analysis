from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.pipeline.validate import compute_unique_vin_fleet


REGIONS = {
    "01": "АР Крим", "05": "Вінницька", "07": "Волинська",
    "12": "Дніпропетровська", "14": "Донецька", "18": "Житомирська",
    "21": "Закарпатська", "23": "Запорізька", "26": "Івано-Франківська",
    "32": "Київська", "35": "Кіровоградська", "44": "Луганська",
    "46": "Львівська", "48": "Миколаївська", "51": "Одеська",
    "53": "Полтавська", "56": "Рівненська", "59": "Сумська",
    "61": "Тернопільська", "63": "Харківська", "65": "Херсонська",
    "68": "Хмельницька", "71": "Черкаська", "73": "Чернівецька",
    "74": "Чернігівська", "80": "м. Київ", "85": "м. Севастополь",
}


def run_all_analyses(parquet_path: Path, screenshots_dir: Path) -> None:
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    df = pd.read_parquet(parquet_path)
    df_known = df[df["region_code"].isin(REGIONS)].copy()
    df_known["region_name"] = df_known["region_code"].map(REGIONS)

    # 1. EDA: Угоди vs Унікальний автопарк (VIN) + Довірчі інтервали віку
    fleet = compute_unique_vin_fleet(df_known)
    fleet["region_name"] = fleet["region_code"].map(REGIONS)

    reg_deals = df_known.groupby("region_name").agg(
        deals=("reg_year", "count"),
        j_share=("person_type", lambda s: (s == "J").mean() * 100),
        age_mean=("car_age_at_deal", "mean"),
        age_std=("car_age_at_deal", "std"),
    )
    reg_vin = fleet.groupby("region_name").agg(unique_vins=("vin_clean", "count"))
    eda = reg_deals.join(reg_vin).reset_index()

    eda["deals_share"] = eda["deals"] / eda["deals"].sum() * 100
    eda["vin_share"] = eda["unique_vins"] / eda["unique_vins"].sum() * 100
    eda["age_ci95"] = 1.96 * (eda["age_std"] / np.sqrt(eda["deals"]))

    top10 = eda.sort_values("deals", ascending=False).head(10).sort_values("deals", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    y = np.arange(len(top10))
    h = 0.36

    ax1.barh(y + h / 2, top10["deals_share"], height=h, label="Частка угод (%)", color="#1f4e78")
    ax1.barh(y - h / 2, top10["vin_share"], height=h, label="Частка унікального парку VIN (%)", color="#5b9bd5")
    ax1.set_yticks(y)
    ax1.set_yticklabels(top10["region_name"])
    ax1.set_xlabel("Частка від загального обсягу України (%)")
    ax1.set_title("Топ-10 регіонів: Угоди vs Унікальний парк (VIN)")
    ax1.legend(loc="lower right")

    ax2.barh(y, top10["j_share"], color="#ed7d31", height=0.55)
    ax2.set_yticks(y)
    ax2.set_yticklabels(top10["region_name"])
    ax2.set_xlabel("Частка угод юридичних осіб (%)")
    ax2.set_title("Асиметрія B2B/лізингу (юрособи, person_type='J')")
    for i, v in enumerate(top10["j_share"]):
        ax2.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(screenshots_dir / "py_01_deals_vs_vin_fleet.png")
    plt.close(fig)

    kyiv_row = eda[eda["region_name"] == "м. Київ"].iloc[0]
    lviv_row = eda[eda["region_name"] == "Львівська"].iloc[0]
    print("--- 1. EDA: Deals vs VIN Fleet ---")
    print(f"Kyiv: deals_share={kyiv_row['deals_share']:.2f}%, vin_share={kyiv_row['vin_share']:.2f}%, J_share={kyiv_row['j_share']:.2f}%, avg_age={kyiv_row['age_mean']:.2f}±{kyiv_row['age_ci95']:.3f}")
    print(f"Lviv: deals_share={lviv_row['deals_share']:.2f}%, vin_share={lviv_row['vin_share']:.2f}%, J_share={lviv_row['j_share']:.2f}%, avg_age={lviv_row['age_mean']:.2f}±{lviv_row['age_ci95']:.3f}")

    # 2. Скоринг регіонів для СТО + Аналіз чутливості (4 сценарії)
    fleet["age_2025"] = np.maximum(0, 2025 - fleet["make_year"])
    sto_deals = df_known[df_known["car_age_at_deal"].between(8, 15)].groupby("region_name").size()
    sto_vins = fleet[fleet["age_2025"].between(8, 15)].groupby("region_name").size()
    ev_share = df_known.groupby("region_name").apply(lambda g: (g["fuel_id"] == 4).mean() * 100, include_groups=False)

    sc = pd.DataFrame({
        "deals_8_15": sto_deals,
        "vins_8_15": sto_vins,
        "ev_share": ev_share,
    }).fillna(0)

    scenarios = {
        "Base (45/35/20)": (0.45, 0.35, 0.20, 130_000, 4.5),
        "Conservative (40/40/20)": (0.40, 0.40, 0.20, 150_000, 5.5),
        "EV_Growth (35/30/35)": (0.35, 0.30, 0.35, 110_000, 4.0),
        "Volume_Only (60/30/10)": (0.60, 0.30, 0.10, 130_000, 3.5),
    }

    tier1_counts = pd.Series(0, index=sc.index)
    for name, (w_d, w_v, w_e, min_d, min_ev) in scenarios.items():
        score = 100 * (
            w_d * (sc["deals_8_15"] / sc["deals_8_15"].max())
            + w_v * (sc["vins_8_15"] / sc["vins_8_15"].max())
            + w_e * (sc["ev_share"] / sc["ev_share"].max())
        )
        sc[name] = score.round(2)
        is_t1 = (sc["deals_8_15"] >= min_d) & (sc["ev_share"] >= min_ev)
        tier1_counts += is_t1.astype(int)

    sc["Tier1_Stability"] = tier1_counts
    sc_top8 = sc.sort_values("Base (45/35/20)", ascending=True).tail(8)

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    y = np.arange(len(sc_top8))
    ax.barh(y - 0.2, sc_top8["Base (45/35/20)"], height=0.38, label="Base Score", color="#1f4e78")
    ax.barh(y + 0.2, sc_top8["EV_Growth (35/30/35)"], height=0.38, label="EV Growth Score", color="#70ad47")
    ax.set_yticks(y)
    ax.set_yticklabels(sc_top8.index)
    ax.set_xlabel("Композитний індекс привабливості (0–100)")
    ax.set_title("Скоринг регіонів для відкриття СТО та чутливість до ваг (Топ-8)")
    for i, (idx, row) in enumerate(sc_top8.iterrows()):
        ax.text(max(row["Base (45/35/20)"], row["EV_Growth (35/30/35)"]) + 1.0, i,
                f"Tier-1 у {int(row['Tier1_Stability'])}/4 сцен.", va="center", fontsize=9)
    ax.set_xlim(0, 112)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(screenshots_dir / "py_02_sto_scoring_sensitivity.png")
    plt.close(fig)

    print("\n--- 2. STO Scoring & Sensitivity (Top-8) ---")
    print(sc.sort_values("Base (45/35/20)", ascending=False).head(8)[["deals_8_15", "vins_8_15", "ev_share", "Base (45/35/20)", "Tier1_Stability"]])

    # 3. Сезонність та прогноз частки EV на 2026 рік з бектестом на 2025
    monthly = (
        df.groupby(["reg_year", "reg_month"], as_index=False)
        .agg(total=("reg_year", "count"), ev=("fuel_id", lambda s: int((s == 4).sum())))
        .sort_values(["reg_year", "reg_month"])
        .reset_index(drop=True)
    )
    monthly["ev_share"] = monthly["ev"] / monthly["total"] * 100
    monthly["t"] = np.arange(len(monthly))
    monthly["date"] = pd.to_datetime(monthly["reg_year"].astype(str) + "-" + monthly["reg_month"].astype(str).str.zfill(2) + "-01")

    train_bt = monthly[(monthly["date"] >= "2022-05-01") & (monthly["reg_year"] <= 2024)].copy()
    test_bt = monthly[monthly["reg_year"] == 2025].copy()

    poly_bt = np.poly1d(np.polyfit(train_bt["t"], train_bt["ev_share"], deg=2))
    bt_pred = poly_bt(test_bt["t"])
    mape_2025 = np.mean(np.abs((test_bt["ev_share"] - bt_pred) / test_bt["ev_share"])) * 100

    train_full = monthly[monthly["date"] >= "2022-05-01"].copy()
    coeffs = np.polyfit(train_full["t"], train_full["ev_share"], deg=2)
    poly_full = np.poly1d(coeffs)
    resid_std = np.std(train_full["ev_share"] - poly_full(train_full["t"]))

    future_t = np.arange(len(monthly), len(monthly) + 12)
    future_dates = pd.date_range("2026-01-01", periods=12, freq="MS")
    forecast_2026 = poly_full(future_t)

    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    ax.plot(monthly["date"], monthly["ev_share"], marker="o", markersize=3.5, label="Факт 2021–2025 (%)", color="#1f4e78")
    ax.plot(test_bt["date"], bt_pred, linestyle="--", color="#ed7d31", linewidth=2, label=f"Бектест 2025 (MAPE = {mape_2025:.1f}%)")
    ax.plot(future_dates, forecast_2026, marker="s", markersize=4, color="#70ad47", linewidth=2.2, label="Прогноз на 2026 рік")
    ax.fill_between(future_dates, forecast_2026 - 1.96 * resid_std, forecast_2026 + 1.96 * resid_std,
                    color="#70ad47", alpha=0.2, label="95% довірчий інтервал")
    ax.set_ylabel("Частка електромобілів у реєстраціях (%)")
    ax.set_title("Динаміка частки EV (2021–2025), бектест та прогноз на 2026 рік")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(screenshots_dir / "py_03_ev_seasonality_forecast_2026.png")
    plt.close(fig)

    print("\n--- 3. EV Forecast & Backtest ---")
    print(f"2025 Backtest MAPE: {mape_2025:.2f}%")
    print(f"2025 Actual Avg EV Share: {test_bt['ev_share'].mean():.2f}% (Dec 2025: {test_bt.iloc[-1]['ev_share']:.2f}%)")
    print(f"2026 Forecast Avg EV Share: {forecast_2026.mean():.2f}% (Dec 2026: {forecast_2026[-1]:.2f}% ± {1.96 * resid_std:.2f}%)")


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2]
    run_all_analyses(
        base / "data" / "processed" / "fact_registrations.parquet",
        base / "screenshots",
    )