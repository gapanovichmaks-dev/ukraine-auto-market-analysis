from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.pipeline.constants import REGIONS_SHORT
from src.pipeline.validate import compute_unique_vin_fleet


def _fit_logit_seasonal(t: np.ndarray, months: np.ndarray, share_pct: np.ndarray) -> np.ndarray:
    p = np.clip(share_pct / 100.0, 1e-4, 1.0 - 1e-4)
    y = np.log(p / (1.0 - p))
    X = np.column_stack([
        np.ones_like(t, dtype=float),
        t.astype(float),
        np.sin(2.0 * np.pi * months / 12.0),
        np.cos(2.0 * np.pi * months / 12.0),
    ])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _predict_logit_seasonal(
    beta: np.ndarray,
    t: np.ndarray,
    months: np.ndarray,
    slope_mult: float = 1.0,
    anchor_t: float | None = None,
) -> np.ndarray:
    if anchor_t is None or slope_mult == 1.0:
        t_eff = t.astype(float)
    else:
        t_eff = anchor_t + (t.astype(float) - anchor_t) * slope_mult
    X = np.column_stack([
        np.ones_like(t, dtype=float),
        t_eff,
        np.sin(2.0 * np.pi * months / 12.0),
        np.cos(2.0 * np.pi * months / 12.0),
    ])
    z = X @ beta
    return 100.0 / (1.0 + np.exp(-z))


def analyze_eda_and_kyiv_b2b(
    df: pd.DataFrame,
    fleet: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    oper = df["oper_code"].astype(str).str.strip()
    total_deals = len(df)
    inheritance_deals = int((oper == "322").sum())
    market_deals = total_deals - inheritance_deals

    df_known = df[df["region_code"].isin(REGIONS_SHORT)].copy()
    df_known["region_name"] = df_known["region_code"].map(REGIONS_SHORT)
    df_known["oper_code"] = df_known["oper_code"].astype(str).str.strip()

    fleet_known = fleet[fleet["region_code"].isin(REGIONS_SHORT)].copy()
    fleet_known["region_name"] = fleet_known["region_code"].map(REGIONS_SHORT)

    reg_deals = df_known.groupby("region_name").agg(
        deals=("reg_year", "count"),
        deals_p=("person_type", lambda s: int((s == "P").sum())),
        deals_j=("person_type", lambda s: int((s == "J").sum())),
        j_share_pct=("person_type", lambda s: round(float((s == "J").mean() * 100), 2)),
        new_105_share_pct=("oper_code", lambda s: round(float((s == "105").mean() * 100), 2)),
        age_mean_all=("car_age_at_deal", lambda s: round(float(s.mean()), 2)),
        age_median_all=("car_age_at_deal", lambda s: round(float(s.median()), 1)),
    )

    p_only = df_known[df_known["person_type"] == "P"]
    j_only = df_known[df_known["person_type"] == "J"]
    p_used = p_only[p_only["oper_code"] != "105"]

    reg_deals["age_mean_p"] = p_only.groupby("region_name")["car_age_at_deal"].mean().round(2)
    reg_deals["age_median_p"] = p_only.groupby("region_name")["car_age_at_deal"].median().round(1)
    reg_deals["age_mean_j"] = j_only.groupby("region_name")["car_age_at_deal"].mean().round(2)
    reg_deals["age_mean_p_excl_new105"] = p_used.groupby("region_name")["car_age_at_deal"].mean().round(2)
    reg_deals["p_new_105_share_pct"] = (
        p_only.groupby("region_name")["oper_code"].apply(lambda s: round(float((s == "105").mean() * 100), 2))
    )

    reg_vin = fleet_known.groupby("region_name").agg(unique_vins=("vin_clean", "count"))
    eda = reg_deals.join(reg_vin).reset_index()
    eda["deals_share_pct"] = (eda["deals"] / eda["deals"].sum() * 100).round(2)
    eda["vin_share_pct"] = (eda["unique_vins"] / eda["unique_vins"].sum() * 100).round(2)
    eda = eda.sort_values("deals", ascending=False).reset_index(drop=True)
    eda.to_csv(tables_dir / "eda_regions.csv", index=False)

    # Декомпозиція віку: Київ vs Львівська vs Решта України
    df_known["geo_group"] = np.where(
        df_known["region_code"] == "80",
        "м. Київ",
        np.where(df_known["region_code"] == "46", "Львівська", "Решта України"),
    )
    rows = []
    for grp, gdf in df_known.groupby("geo_group"):
        gp = gdf[gdf["person_type"] == "P"]
        gj = gdf[gdf["person_type"] == "J"]
        gp_used = gp[gp["oper_code"] != "105"]
        rows.append({
            "geo_group": grp,
            "deals_total": len(gdf),
            "j_share_pct": round(float((gdf["person_type"] == "J").mean() * 100), 2),
            "new_105_share_all_pct": round(float((gdf["oper_code"] == "105").mean() * 100), 2),
            "new_105_share_p_pct": round(float((gp["oper_code"] == "105").mean() * 100), 2),
            "age_mean_all": round(float(gdf["car_age_at_deal"].mean()), 2),
            "age_mean_p": round(float(gp["car_age_at_deal"].mean()), 2),
            "age_mean_j": round(float(gj["car_age_at_deal"].mean()), 2),
            "age_mean_p_excl_105": round(float(gp_used["car_age_at_deal"].mean()), 2),
            "age_median_p": round(float(gp["car_age_at_deal"].median()), 1),
        })
    b2b_df = pd.DataFrame(rows).sort_values("age_mean_all").reset_index(drop=True)
    b2b_df.to_csv(tables_dir / "kyiv_b2b_breakdown.csv", index=False)

    top10 = eda.head(10).sort_values("deals", ascending=True)
    top6 = eda.head(6).sort_values("deals", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=150)
    y1 = np.arange(len(top10))
    h1 = 0.36
    ax1.barh(y1 + h1 / 2, top10["deals_share_pct"], height=h1, label="Частка угод (%)", color="#1f4e78")
    ax1.barh(y1 - h1 / 2, top10["vin_share_pct"], height=h1, label="Частка унікального парку VIN (%)", color="#5b9bd5")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(top10["region_name"])
    ax1.set_xlabel("Частка від загального обсягу України (%)")
    ax1.set_title("Топ-10 регіонів: Угоди vs Унікальний парк (VIN)")
    ax1.legend(loc="lower right")

    y2 = np.arange(len(top6))
    h2 = 0.25
    ax2.barh(y2 + h2, top6["age_mean_all"], height=h2, label="Усі угоди (P + J)", color="#1f4e78")
    ax2.barh(y2, top6["age_mean_p"], height=h2, label="Тільки фізособи (P)", color="#ed7d31")
    ax2.barh(y2 - h2, top6["age_mean_p_excl_new105"], height=h2, label="Фізособи (P) без нових авто (105)", color="#70ad47")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(top6["region_name"])
    ax2.set_xlabel("Середній вік авто на момент угоди (років)")
    ax2.set_title("Декомпозиція віку авто (Топ-6): вплив B2B (J) та нових авто (105)")
    for i, (_, row) in enumerate(top6.iterrows()):
        ax2.text(row["age_mean_p_excl_new105"] + 0.15, i - h2, f"{row['age_mean_p_excl_new105']:.1f}", va="center", fontsize=8.5)
        ax2.text(row["age_mean_all"] + 0.15, i + h2, f"{row['age_mean_all']:.1f}", va="center", fontsize=8.5)
    ax2.set_xlim(0, 15.8)
    ax2.set_xlim(0, 15.8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(figures_dir / "py_01_deals_vs_vin_fleet.png", bbox_inches="tight")
    plt.close(fig)
    plt.close(fig)

    print("--- 1. EDA & Market Sensitivity ---")
    print(f"Total cleaned deals: {total_deals:,} | Inheritance (322): {inheritance_deals:,} ({inheritance_deals / total_deals * 100:.2f}%) | Pure market deals: {market_deals:,}")
    print(b2b_df.to_string(index=False))


def analyze_sto_scoring(
    df: pd.DataFrame,
    fleet: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    df_known = df[df["region_code"].isin(REGIONS_SHORT)].copy()
    df_known["region_name"] = df_known["region_code"].map(REGIONS_SHORT)

    fleet_known = fleet[fleet["region_code"].isin(REGIONS_SHORT)].copy()
    fleet_known["region_name"] = fleet_known["region_code"].map(REGIONS_SHORT)
    fleet_known["age_2025"] = np.maximum(0, 2025 - fleet_known["make_year"])

    sto_deals = df_known[df_known["car_age_at_deal"].between(8, 15)].groupby("region_name").size()
    sto_vins = fleet_known[fleet_known["age_2025"].between(8, 15)].groupby("region_name").size()
    ev_share_5y = df_known.groupby("region_name")["fuel_id"].apply(lambda s: float((s == 4).mean() * 100))

    df_2025 = df_known[df_known["reg_year"] == 2025]
    ev_share_2025 = df_2025.groupby("region_name")["fuel_id"].apply(lambda s: float((s == 4).mean() * 100))

    sc = pd.DataFrame({
        "deals_8_15": sto_deals,
        "vins_8_15": sto_vins,
        "ev_share_5y": ev_share_5y,
        "ev_share_2025": ev_share_2025,
    }).fillna(0.0)
    sc["deals_8_15"] = sc["deals_8_15"].astype(int)
    sc["vins_8_15"] = sc["vins_8_15"].astype(int)

    # 4 вагових і порогових сценарії (EV за 2025 рік)
    scenarios = {
        "Base": (0.45, 0.35, 0.20, 130_000, 10.0),
        "Conservative": (0.40, 0.40, 0.20, 150_000, 12.0),
        "EV_Growth": (0.30, 0.25, 0.45, 110_000, 11.0),
        "Volume_Only": (0.55, 0.35, 0.10, 130_000, 8.0),
    }

    tier1_hits = pd.Series(0, index=sc.index)
    top5_sets = {}
    for name, (w_d, w_v, w_e, min_d, min_ev) in scenarios.items():
        score = 100.0 * (
            w_d * (sc["deals_8_15"] / sc["deals_8_15"].max())
            + w_v * (sc["vins_8_15"] / sc["vins_8_15"].max())
            + w_e * (sc["ev_share_2025"] / sc["ev_share_2025"].max())
        )
        sc[f"score_{name}"] = score.round(2)
        sc[f"rank_{name}"] = sc[f"score_{name}"].rank(ascending=False, method="min").astype(int)
        top5_sets[name] = set(sc.sort_values(f"score_{name}", ascending=False).head(5).index)
        is_t1 = (sc["deals_8_15"] >= min_d) & (sc["ev_share_2025"] >= min_ev)
        tier1_hits += is_t1.astype(int)

    sc["tier1_stability"] = tier1_hits
    sc["tier_group"] = np.where(
        sc["tier1_stability"] == 4,
        "Стійкий Tier 1 (4/4)",
        np.where(sc["tier1_stability"] >= 2, "Умовний Tier 1 (2–3/4)", "Tier 2 / 3 (0–1/4)"),
    )
    sc = sc.sort_values("score_Base", ascending=False)
    sc["ev_share_5y"] = sc["ev_share_5y"].round(2)
    sc["ev_share_2025"] = sc["ev_share_2025"].round(2)
    sc.reset_index().to_csv(tables_dir / "sto_scoring_sensitivity.csv", index=False)

    # Кореляція Спірмена рангів і перетин Топ-5 між Base та альтернативними вагами
    corr_rows = []
    base_top5 = top5_sets["Base"]
    for name in ["Conservative", "EV_Growth", "Volume_Only"]:
        rho = float(sc["score_Base"].corr(sc[f"score_{name}"], method="spearman"))
        overlap = len(base_top5 & top5_sets[name])
        corr_rows.append({
            "scenario_vs_base": name,
            "spearman_rho": round(rho, 4),
            "top5_overlap": f"{overlap}/5",
            "top5_regions": ", ".join(sc.sort_values(f"score_{name}", ascending=False).head(5).index),
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(tables_dir / "sto_rank_correlations.csv", index=False)

    sc_top8 = sc.head(8).sort_values("score_Base", ascending=True)
    min_rho = corr_df["spearman_rho"].min()

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=150)
    y = np.arange(len(sc_top8))
    ax.barh(y - 0.2, sc_top8["score_Base"], height=0.38, label="Base Score (45/35/20, EV-2025)", color="#1f4e78")
    ax.barh(y + 0.2, sc_top8["score_EV_Growth"], height=0.38, label="EV Growth Score (30/25/45, EV-2025)", color="#70ad47")
    ax.set_yticks(y)
    ax.set_yticklabels(sc_top8.index)
    ax.set_xlabel("Композитний індекс привабливості (0–100)")
    ax.set_title(f"Скоринг регіонів для СТО (EV за 2025 р.) | Стійкість рангів: Spearman ρ ≥ {min_rho:.3f}")
    for i, (_, row) in enumerate(sc_top8.iterrows()):
        xmax = max(row["score_Base"], row["score_EV_Growth"])
        ax.text(xmax + 1.0, i, f"Tier-1: {int(row['tier1_stability'])}/4 | EV25: {row['ev_share_2025']:.1f}%", va="center", fontsize=8.5)
    ax.set_xlim(0, 122)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(figures_dir / "py_02_sto_scoring_sensitivity.png")
    plt.close(fig)

    print("\n--- 2. STO Scoring & Weight Sensitivity (Top-8, EV 2025) ---")
    cols = ["deals_8_15", "vins_8_15", "ev_share_2025", "score_Base", "rank_Base", "rank_EV_Growth", "tier1_stability", "tier_group"]
    print(sc.head(8)[cols].to_string())
    print("\nRank Stability vs Base:")
    print(corr_df.to_string(index=False))


def analyze_ev_forecast(
    df: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    monthly = (
        df.groupby(["reg_year", "reg_month"], as_index=False)
        .agg(total=("reg_year", "count"), ev=("fuel_id", lambda s: int((s == 4).sum())))
        .sort_values(["reg_year", "reg_month"])
        .reset_index(drop=True)
    )
    monthly["ev_share_pct"] = (monthly["ev"] / monthly["total"] * 100.0).round(4)
    monthly["t"] = np.arange(len(monthly))
    monthly["date"] = pd.to_datetime(
        monthly["reg_year"].astype(str) + "-" + monthly["reg_month"].astype(str).str.zfill(2) + "-01"
    )
    monthly.to_csv(tables_dir / "ev_monthly_history.csv", index=False)

    # Бектест на 2025 році: 4 моделі (holdout 2022-05..2024-12 -> 2025)
    train_bt = monthly[(monthly["date"] >= "2022-05-01") & (monthly["reg_year"] <= 2024)].copy()
    test_bt = monthly[monthly["reg_year"] == 2025].copy().reset_index(drop=True)
    prev_year = monthly[monthly["reg_year"] == 2024].copy().reset_index(drop=True)

    pred_naive = np.full(len(test_bt), float(train_bt.iloc[-1]["ev_share_pct"]))
    pred_snaive = prev_year["ev_share_pct"].to_numpy(dtype=float)

    lin_coeffs = np.polyfit(train_bt["t"], train_bt["ev_share_pct"], deg=1)
    pred_linear = np.poly1d(lin_coeffs)(test_bt["t"].to_numpy(dtype=float))

    beta_bt = _fit_logit_seasonal(
        train_bt["t"].to_numpy(),
        train_bt["reg_month"].to_numpy(),
        train_bt["ev_share_pct"].to_numpy(),
    )
    pred_logit = _predict_logit_seasonal(beta_bt, test_bt["t"].to_numpy(), test_bt["reg_month"].to_numpy())

    # Rolling-origin 1-step-ahead бектест на 2025 для Logit+Seasonality
    rolling_preds = []
    for idx in monthly[monthly["reg_year"] == 2025].index:
        tr = monthly[(monthly["date"] >= "2022-05-01") & (monthly.index < idx)]
        te = monthly.loc[[idx]]
        b = _fit_logit_seasonal(tr["t"].to_numpy(), tr["reg_month"].to_numpy(), tr["ev_share_pct"].to_numpy())
        p1 = _predict_logit_seasonal(b, te["t"].to_numpy(), te["reg_month"].to_numpy())[0]
        rolling_preds.append(float(p1))
    pred_logit_rolling = np.array(rolling_preds)

    actual_2025 = test_bt["ev_share_pct"].to_numpy(dtype=float)
    mask_ex_dec = test_bt["reg_month"].to_numpy() <= 11

    def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
        mae = float(np.mean(np.abs(y_true - y_pred)))
        return round(mape, 2), round(mae, 2)

    bt_models = [
        ("Naive (Dec 2024 constant)", pred_naive),
        ("Seasonal Naive (2024 same month)", pred_snaive),
        ("Linear Trend (Holdout 2025)", pred_linear),
        ("Logit + Fourier Seasonality (Holdout 2025)", pred_logit),
        ("Logit + Fourier Seasonality (Rolling 1-step)", pred_logit_rolling),
    ]
    bt_rows = []
    for m_name, preds in bt_models:
        mape_all, mae_all = _metrics(actual_2025, preds)
        mape_11, mae_11 = _metrics(actual_2025[mask_ex_dec], preds[mask_ex_dec])
        bt_rows.append({
            "model": m_name,
            "mape_2025_full_pct": mape_all,
            "mae_2025_full_pp": mae_all,
            "mape_jan_nov_2025_pct": mape_11,
            "mae_jan_nov_2025_pp": mae_11,
        })
    bt_df = pd.DataFrame(bt_rows)
    bt_df.to_csv(tables_dir / "ev_backtest_comparison.csv", index=False)

    # Сценарний прогноз на 2026 (без псевдо-ДІ, із виокремленням викиду грудня 2025)
    train_clean = monthly[(monthly["date"] >= "2022-05-01") & (monthly["date"] <= "2025-11-01")].copy()
    train_with_dec = monthly[monthly["date"] >= "2022-05-01"].copy()

    beta_clean = _fit_logit_seasonal(
        train_clean["t"].to_numpy(),
        train_clean["reg_month"].to_numpy(),
        train_clean["ev_share_pct"].to_numpy(),
    )
    beta_opt = _fit_logit_seasonal(
        train_with_dec["t"].to_numpy(),
        train_with_dec["reg_month"].to_numpy(),
        train_with_dec["ev_share_pct"].to_numpy(),
    )

    future_t = np.arange(len(monthly), len(monthly) + 12)
    future_dates = pd.date_range("2026-01-01", periods=12, freq="MS")
    future_months = future_dates.month.to_numpy()
    anchor_t = float(train_clean["t"].iloc[-1])

    fc_base = _predict_logit_seasonal(beta_clean, future_t, future_months, slope_mult=1.0)
    fc_cons = _predict_logit_seasonal(beta_clean, future_t, future_months, slope_mult=0.5, anchor_t=anchor_t)
    fc_opt = _predict_logit_seasonal(beta_opt, future_t, future_months, slope_mult=1.0)

    fc_df = pd.DataFrame({
        "date": future_dates.strftime("%Y-%m-%d"),
        "month": future_months,
        "conservative_pct": np.round(fc_cons, 2),
        "base_pct": np.round(fc_base, 2),
        "optimistic_pct": np.round(fc_opt, 2),
    })
    fc_df.to_csv(tables_dir / "ev_forecast_2026_scenarios.csv", index=False)

    dec_2025 = monthly.iloc[-1]
    logit_mape_11 = bt_df.loc[bt_df["model"] == "Logit + Fourier Seasonality (Holdout 2025)", "mape_jan_nov_2025_pct"].iloc[0]

    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=150)
    ax.plot(monthly["date"], monthly["ev_share_pct"], marker="o", markersize=3.5, label="Факт 2021–2025 (%)", color="#1f4e78")
    ax.scatter([dec_2025["date"]], [dec_2025["ev_share_pct"]], color="#c00000", s=70, zorder=5, label="Викид: грудень 2025 (26,6%)")
    ax.annotate(
        f"Викид: груд. 2025 ({dec_2025['ev_share_pct']:.1f}%)\n(попит перед змінами 2026 р.)",
        xy=(dec_2025["date"], dec_2025["ev_share_pct"]),
        xytext=(pd.Timestamp("2024-04-01"), 24.5),
        arrowprops={"arrowstyle": "->", "color": "#c00000", "lw": 1.2},
        fontsize=8.5,
        color="#c00000",
    )
    ax.plot(test_bt["date"], pred_linear, linestyle=":", color="#7f7f7f", linewidth=1.8, label="Бектест 2025: Linear baseline")
    ax.plot(test_bt["date"], pred_logit, linestyle="--", color="#ed7d31", linewidth=2.0, label=f"Бектест 2025: Logit+сезонність (MAPE січ–лис: {logit_mape_11:.1f}%)")
    ax.plot(future_dates, fc_base, marker="s", markersize=4, color="#70ad47", linewidth=2.2, label="Прогноз 2026: Базовий (без викиду груд. 2025)")
    ax.fill_between(
        future_dates,
        np.minimum(fc_cons, fc_opt),
        np.maximum(fc_cons, fc_opt),
        color="#70ad47",
        alpha=0.22,
        label="Сценарний коридор 2026 (Консерв. – Оптиміст.)",
    )
    ax.set_ylabel("Частка електромобілів у реєстраціях (%)")
    ax.set_title("Частка EV (2021–2025): бектест із baseline-ами та сценарний коридор на 2026 рік")
    ax.set_ylim(0, 31)
    ax.legend(loc="upper left", fontsize=8.3)
    plt.tight_layout()
    fig.savefig(figures_dir / "py_03_ev_seasonality_forecast_2026.png")
    plt.close(fig)

    print("\n--- 3. EV Backtest Comparison (2025) ---")
    print(bt_df.to_string(index=False))
    print("\n--- 4. EV 2026 Scenario Corridor ---")
    print(
        f"2026 Avg EV Share -> Conservative: {fc_cons.mean():.2f}% | Base: {fc_base.mean():.2f}% | Optimistic: {fc_opt.mean():.2f}%"
    )
    print(
        f"Dec 2026 EV Share -> Conservative: {fc_cons[-1]:.2f}% | Base: {fc_base[-1]:.2f}% | Optimistic: {fc_opt[-1]:.2f}%"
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
    fleet = compute_unique_vin_fleet(df)

    analyze_eda_and_kyiv_b2b(df, fleet, tables_dir, figures_dir)
    analyze_sto_scoring(df, fleet, tables_dir, figures_dir)
    analyze_ev_forecast(df, tables_dir, figures_dir)


if __name__ == "__main__":
    main()