"""
Інтерактивний веб-дашборд аналізу автомобільного ринку України (2021–2025).

Додаток візуалізує результати обох етапів дослідження (v1.0 та v2.0) поверх
агрегованих CSV-звітів із папки `reports/`:
1. Огляд ринку, декомпозиція угод та унікального автопарку за VIN, ефект B2B у Києві.
2. Інтерактивний скоринг 27 регіонів для відкриття СТО (з живим налаштуванням ваг).
3. Електрифікований транспорт: чисті EV проти гібридів (HEV/PHEV) та прогноз на 2026 рік.
4. Сегментація платоспроможності парку (4 групи) та регіональна матриця марок і моделей.
5. Пілот конкуренції СТО за зовнішніми даними OpenStreetMap (11 регіонів).
"""

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Базові налаштування сторінки та шляхів до звітів
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Авторинок України (2021–2025) | Стратегія СТО та EV",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"


# ---------------------------------------------------------------------------
# Допоміжні функції для безпечного завантаження та пошуку колонок
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv(filename: str) -> Optional[pd.DataFrame]:
    """Завантажує CSV-файл із папки reports/ з кешуванням у пам'яті."""
    file_path = REPORTS_DIR / filename
    if not file_path.exists():
        return None
    return pd.read_csv(file_path)


def find_col(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    """Повертає першу наявну назву колонки зі списку кандидатів (без урахування регістру)."""
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def fmt_int(value: float) -> str:
    """Форматує ціле число з пробілами як розділювачами тисяч."""
    return f"{int(round(value)):,}".replace(",", " ")


# ---------------------------------------------------------------------------
# Бічна панель (Sidebar): навігація та довідка про методологію
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🚗 Авторинок України")
    st.caption("Аналітика реєстрацій МВС (2021–2025) • Реліз v2.0")

    st.markdown("---")
    st.subheader("Ключові параметри вибірки")
    st.metric("Сирі записи реєстру", "10 646 395")
    st.metric("Чисті ринкові угоди", "6 647 454")
    st.metric("Унікальні валідні VIN", "4 235 688", help="Коефіцієнт оборотності: 1,57x")
    st.metric("Цільовий сегмент (8–15 р.)", "2 622 615 (39,45%)")

    st.markdown("---")
    st.info(
        "**Важливе застереження:**\n"
        "• **Угоди** відображають транзакційну активність (перепродажі враховуються окремо).\n"
        "• **Унікальні VIN** є проксі активного автопарку в обігу за 2021–2025 рр.\n"
        "• Джерело даних: Єдиний державний вебпортал відкритих даних (`data.gov.ua`)."
    )

# ---------------------------------------------------------------------------
# Заголовок дашборду
# ---------------------------------------------------------------------------
st.title("Аналіз автомобільного ринку України (2021–2025)")
st.markdown(
    "Комплексне дослідження для **стратегії регіональної експансії мережі СТО**, "
    "оцінки платоспроможності клієнтської бази, динаміки **EV / гібридів** та конкурентного середовища."
)

# ---------------------------------------------------------------------------
# Основні вкладки дашборду (5 дослідницьких блоків)
# ---------------------------------------------------------------------------
tab_overview, tab_scoring, tab_ev, tab_segments, tab_competition = st.tabs(
    [
        "1. Огляд ринку та Київ B2B",
        "2. Скоринг регіонів для СТО",
        "3. EV, гібриди та прогноз 2026",
        "4. Сегменти парку та бренди",
        "5. Пілот конкуренції СТО (OSM)",
    ]
)

# ===========================================================================
# ВКЛАДКА 1: Огляд ринку, Угоди vs Парк VIN та декомпозиція Києва
# ===========================================================================
with tab_overview:
    st.subheader("Ключові показники ринку та розмежування «Угоди vs Парк»")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Усього чистих угод (2021–2025)", "6 647 454", "62,4% від сирого реєстру")
    c2.metric("Унікальний парк в обігу (VIN)", "4 235 688", "Оборотність 1,57x")
    c3.metric("Угоди у 2025 році", "1 249 685", "-10,75% до 2024 р.")
    c4.metric("Частка електрокарів у 2025 р.", "11,27%", "Викид у грудні: 26,61%")

    st.markdown("---")
    col_left, col_right = st.columns([1.3, 1])

    # Лівий блок: порівняння угод та унікального парку по областях
    with col_left:
        st.markdown("#### Топ-12 регіонів: реєстраційні угоди проти унікального парку (VIN)")
        df_eda = load_csv("eda_regions.csv")
        if df_eda is not None:
            reg_col = find_col(df_eda, ["region_name", "region", "oblast"])
            deals_col = find_col(df_eda, ["total_deals", "deals_total", "deals"])
            vin_col = find_col(df_eda, ["unique_vins", "unique_vin", "vin_count", "fleet_vin"])

            if reg_col and deals_col and vin_col:
                top_eda = df_eda.sort_values(deals_col, ascending=False).head(12).copy()
                fig_dv = go.Figure()
                fig_dv.add_trace(
                    go.Bar(
                        y=top_eda[reg_col],
                        x=top_eda[deals_col],
                        name="Усі угоди (транзакції)",
                        orientation="h",
                        marker_color="#1E3A8A",
                    )
                )
                fig_dv.add_trace(
                    go.Bar(
                        y=top_eda[reg_col],
                        x=top_eda[vin_col],
                        name="Унікальні VIN (активний парк)",
                        orientation="h",
                        marker_color="#06B6D4",
                    )
                )
                fig_dv.update_layout(
                    barmode="group",
                    yaxis=dict(autorange="reversed"),
                    xaxis_title="Кількість автомобілів / операцій",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                    height=440,
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_dv, use_container_width=True)
            else:
                st.dataframe(df_eda, use_container_width=True)
        else:
            st.warning("Файл `reports/eda_regions.csv` не знайдено.")

    # Правий блок: декомпозиція середнього віку в Києві (ефект юросіб J та коду 105)
    with col_right:
        st.markdown("#### Чому автопарк у м. Києві молодший? (Ефект B2B та нових авто)")
        df_kyiv = load_csv("kyiv_b2b_breakdown.csv")
        if df_kyiv is not None:
            st.dataframe(df_kyiv, use_container_width=True, hide_index=True)
            st.markdown(
                """
                **Головні висновки декомпозиції:**
                - **Корпоративний фактор (`person_type = 'J'`):** у Києві частка юросіб становить **12,95%** проти **1,63%** у Львівській області, а середній вік корпоративних авто у столиці — лише **3,65 року**.
                - **Дилерські продажі (`oper_code = 105`):** частка первинних реєстрацій нових авто серед фізосіб у Києві сягає **10,12%** (проти **2,43%** на Львівщині).
                - **Чистий вторинний ринок фізосіб (без коду `105`):** навіть після очищення від нових авто та лізингу Київ залишається молодшим (**10,85 р.** проти **12,97 р.** на Львівщині та **14,14 р.** у решті України).
                """
            )
        else:
            st.warning("Файл `reports/kyiv_b2b_breakdown.csv` не знайдено.")

# ===========================================================================
# ВКЛАДКА 2: Інтерактивний скоринг регіонів для відкриття СТО
# ===========================================================================
with tab_scoring:
    st.subheader("Інтерактивна модель пріоритетності регіонів для СТО")
    st.markdown(
        "Налаштуйте ваги факторів та порогові критерії нижче, щоб перерахувати композитний бал "
        "(0–100) та перевірити стійкість лідерів **Tier 1** у реальному часі."
    )

    # Панель керування вагами та порогами (аналог аркуша Assumptions в Excel)
    sc_col1, sc_col2, sc_col3, sc_col4, sc_col5 = st.columns(5)
    w_deals = sc_col1.slider("Вага угод (8–15 р.)", 0.0, 1.0, 0.45, 0.05)
    w_vin = sc_col2.slider("Вага унікальних VIN", 0.0, 1.0, 0.35, 0.05)
    w_ev = sc_col3.slider("Вага частки EV (2025)", 0.0, 1.0, 0.20, 0.05)
    t1_score = sc_col4.number_input("Поріг балу Tier 1", min_value=40.0, max_value=95.0, value=60.0, step=2.0)
    t1_ev = sc_col5.number_input("Поріг EV (%) Tier 1", min_value=0.0, max_value=25.0, value=12.0, step=0.5)

    weight_sum = w_deals + w_vin + w_ev
    if not np.isclose(weight_sum, 1.0):
        st.warning(f"Поточна сума ваг = **{weight_sum:.2f}** (модель автоматично нормує ваги до 100%).")

    df_eda = load_csv("eda_regions.csv")
    if df_eda is not None:
        reg_col = find_col(df_eda, ["region_name", "region"])
        t_deals_col = find_col(df_eda, ["target_sto_deals", "deals_8_15", "target_deals"])
        t_vin_col = find_col(df_eda, ["target_sto_vins", "unique_vin_8_15", "vin_8_15", "target_vins"])
        ev_share_col = find_col(df_eda, ["ev_share_2025_pct", "ev_share_2025", "ev_share"])

        if reg_col and t_deals_col and t_vin_col and ev_share_col:
            df_calc = df_eda.copy()
            # Нормування ваг, якщо користувач змінив повзунки не на 1.0
            norm = weight_sum if weight_sum > 0 else 1.0
            wd, wv, we = w_deals / norm, w_vin / norm, w_ev / norm

            # Перевіряємо масштаб ev_share (частка 0..1 чи відсотки 0..100)
            ev_vals = df_calc[ev_share_col].astype(float)
            if ev_vals.max() <= 1.0:
                ev_vals = ev_vals * 100.0
            df_calc["EV_2025_%"] = ev_vals

            max_d = df_calc[t_deals_col].max()
            max_v = df_calc[t_vin_col].max()
            max_e = df_calc["EV_2025_%"].max()

            df_calc["Composite_Score"] = (
                100.0
                * (
                    wd * (df_calc[t_deals_col] / max_d)
                    + wv * (df_calc[t_vin_col] / max_v)
                    + we * (df_calc["EV_2025_%"] / max_e)
                )
            ).round(2)

            def assign_tier(row: pd.Series) -> str:
                if row["Composite_Score"] >= t1_score and row["EV_2025_%"] >= t1_ev:
                    return "Tier 1 (Пріоритет)"
                if row["Composite_Score"] >= 45.0:
                    return "Tier 2 (Друга хвиля)"
                return "Tier 3 (Моніторинг)"

            df_calc["Група_Tier"] = df_calc.apply(assign_tier, axis=1)
            df_calc = df_calc.sort_values("Composite_Score", ascending=False)

            left_sc, right_sc = st.columns([1.25, 1])
            with left_sc:
                fig_sc = px.bar(
                    df_calc.head(12),
                    x="Composite_Score",
                    y=reg_col,
                    color="Група_Tier",
                    orientation="h",
                    text="Composite_Score",
                    color_discrete_map={
                        "Tier 1 (Пріоритет)": "#1D4ED8",
                        "Tier 2 (Друга хвиля)": "#06B6D4",
                        "Tier 3 (Моніторинг)": "#94A3B8",
                    },
                    labels={
                        "Composite_Score": "Композитний бал (0–100)",
                        reg_col: "Регіон",
                        "Група_Tier": "Стратегічна група",
                    },
                    title="Топ-12 регіонів за поточними параметрами моделі",
                )
                fig_sc.update_traces(textposition="outside")
                fig_sc.update_layout(
                    yaxis=dict(autorange="reversed"),
                    height=450,
                    margin=dict(l=10, r=30, t=45, b=10),
                )
                st.plotly_chart(fig_sc, use_container_width=True)

            with right_sc:
                st.markdown("#### Перевірка стійкості рангів (Спірмен ρ)")
                df_corr = load_csv("sto_rank_correlations.csv")
                if df_corr is not None:
                    st.dataframe(df_corr, use_container_width=True, hide_index=True)

                st.markdown("#### Таблиця розрахунку по регіонах")
                show_cols = [reg_col, t_deals_col, t_vin_col, "EV_2025_%", "Composite_Score", "Група_Tier"]
                st.dataframe(df_calc[show_cols], use_container_width=True, hide_index=True, height=280)
        else:
            st.dataframe(df_eda, use_container_width=True)

# ===========================================================================
# ВКЛАДКА 3: Електромобілі (EV), Гібриди (HEV/PHEV) та Прогноз 2026
# ===========================================================================
with tab_ev:
    st.subheader("Електрифікований сегмент: чисті EV проти гібридів (HEV/PHEV) та прогноз на 2026 р.")

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Сумарна частка EV + Hybrid (2025)", "15,02%", "Зростання у 5,8 раза з 2021 р.")
    e2.metric("Чисті електромобілі (2025)", "11,27%", "140 862 угоди")
    e3.metric("Гібриди HEV/PHEV (2025)", "3,75%", "Лідер — м. Київ (9,20%)")
    e4.metric("Базовий прогноз EV на 2026 р.", "15,27%", "Коридор: 13,17% – 16,58%")

    st.markdown("---")
    ev_left, ev_right = st.columns(2)

    # Графік 1: Річний тренд EV vs Гібриди
    with ev_left:
        st.markdown("#### Річна динаміка чистих EV та гібридів (2021–2025)")
        df_elec = load_csv("electrified_yearly_trend.csv")
        if df_elec is not None:
            yr_col = find_col(df_elec, ["reg_year", "year"])
            ev_pct_col = find_col(df_elec, ["ev_share_pct", "ev_pct", "pure_ev_share_pct"])
            hyb_pct_col = find_col(df_elec, ["hybrid_share_pct", "hybrid_pct", "hev_phev_share_pct"])

            if yr_col and ev_pct_col and hyb_pct_col:
                fig_el = go.Figure()
                fig_el.add_trace(
                    go.Bar(
                        x=df_elec[yr_col].astype(str),
                        y=df_elec[ev_pct_col],
                        name="Чисті електро (EV)",
                        marker_color="#1E3A8A",
                    )
                )
                fig_el.add_trace(
                    go.Bar(
                        x=df_elec[yr_col].astype(str),
                        y=df_elec[hyb_pct_col],
                        name="Гібриди (HEV/PHEV)",
                        marker_color="#10B981",
                    )
                )
                fig_el.update_layout(
                    barmode="stack",
                    xaxis_title="Рік реєстрації",
                    yaxis_title="Частка у реєстраціях (%)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                    height=380,
                    margin=dict(l=10, r=10, t=30, b=10),
                )
                st.plotly_chart(fig_el, use_container_width=True)
            else:
                st.dataframe(df_elec, use_container_width=True, hide_index=True)

    # Графік 2: Сценарний коридор прогнозу EV на 2026 рік
    with ev_right:
        st.markdown("#### Сценарний прогноз частки EV на 2026 рік")
        df_fc = load_csv("ev_forecast_2026_scenarios.csv")
        if df_fc is not None:
            m_col = find_col(df_fc, ["month", "year_month", "date", "period"])
            cons_col = find_col(df_fc, ["conservative_pct", "conservative", "low_pct"])
            base_col = find_col(df_fc, ["base_pct", "base", "baseline_pct"])
            opt_col = find_col(df_fc, ["optimistic_pct", "optimistic", "high_pct"])

            if m_col and cons_col and base_col and opt_col:
                fig_fc = go.Figure()
                fig_fc.add_trace(
                    go.Scatter(
                        x=df_fc[m_col],
                        y=df_fc[opt_col],
                        name="Оптимістичний (16,58%)",
                        line=dict(color="#10B981", dash="dot"),
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=df_fc[m_col],
                        y=df_fc[base_col],
                        name="Базовий без грудневого викиду (15,27%)",
                        line=dict(color="#1D4ED8", width=3),
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=df_fc[m_col],
                        y=df_fc[cons_col],
                        name="Консервативний (13,17%)",
                        line=dict(color="#F59E0B", dash="dash"),
                    )
                )
                fig_fc.update_layout(
                    xaxis_title="Місяць 2026 року",
                    yaxis_title="Прогнозна частка EV (%)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                    height=380,
                    margin=dict(l=10, r=10, t=30, b=10),
                )
                st.plotly_chart(fig_fc, use_container_width=True)
            else:
                st.dataframe(df_fc, use_container_width=True, hide_index=True)

    # Бектест моделей на 2025 рік
    st.markdown("#### Порівняння точності моделей прогнозування (бектест на 2025 р.)")
    df_bt = load_csv("ev_backtest_comparison.csv")
    if df_bt is not None:
        st.dataframe(df_bt, use_container_width=True, hide_index=True)
        st.caption(
            "Примітка: різкий стрибок частки EV у грудні 2025 року до 26,61% (ажіотажне ввезення перед "
            "податковими змінами 2026 р.) ізольовано як аномалію, щоб не завищувати базовий прогноз."
        )

# ===========================================================================
# ВКЛАДКА 4: Сегменти платоспроможності парку та Матриця брендів/моделей
# ===========================================================================
with tab_segments:
    st.subheader("Сегментація платоспроможності активного автопарку (4,24 млн VIN)")
    st.markdown(
        "Унікальний парк сегментовано на **4 групи** за комбінацією **Марка × Модель × Вік на 2025 р. × "
        "Об'єм двигуна (600–8 000 см³)** для оцінки потенційного середнього чека СТО."
    )

    df_nat_seg = load_csv("national_vehicle_segments_vin.csv")
    if df_nat_seg is not None:
        st.markdown("#### Національна структура унікального автопарку за сегментами")
        st.dataframe(df_nat_seg, use_container_width=True, hide_index=True)

    st.markdown("---")
    seg_left, seg_right = st.columns([1.15, 1])

    with seg_left:
        st.markdown("#### Регіональний профіль платоспроможності")
        df_reg_seg = load_csv("regional_segments_vin.csv")
        if df_reg_seg is not None:
            st.dataframe(df_reg_seg, use_container_width=True, hide_index=True, height=400)
        else:
            st.warning("Файл `reports/regional_segments_vin.csv` не знайдено.")

    with seg_right:
        st.markdown("#### Матриця брендів і моделей по обраному регіону (для закупівлі сканерів та запчастин)")
        df_bm = load_csv("regional_top_brands_models.csv")
        if df_bm is not None:
            reg_bm_col = find_col(df_bm, ["region_name", "region"])
            if reg_bm_col:
                regions_list = sorted(df_bm[reg_bm_col].dropna().unique().tolist())
                default_idx = regions_list.index("Львівська") if "Львівська" in regions_list else 0
                selected_region = st.selectbox("Оберіть регіон:", regions_list, index=default_idx)
                filtered_bm = df_bm[df_bm[reg_bm_col] == selected_region]
                st.dataframe(filtered_bm, use_container_width=True, hide_index=True, height=335)
            else:
                st.dataframe(df_bm, use_container_width=True, hide_index=True)
        else:
            st.warning("Файл `reports/regional_top_brands_models.csv` не знайдено.")

# ===========================================================================
# ВКЛАДКА 5: Пілот конкуренції СТО за даними OpenStreetMap (11 регіонів)
# ===========================================================================
with tab_competition:
    st.subheader("Пілот конкуренції: попит авто (8–15 р.) проти пропозиції СТО (OpenStreetMap)")
    st.markdown(
        "Зовнішній зріз діючих автосервісів (`shop/craft=car_repair`) зібрано через **QLever + Nominatim** "
        "для Топ-10 областей України та Рівненської області для контрасту (медіана пілоту — **281 цільове авто на 1 СТО**)."
    )

    df_comp = load_csv("sto_competition_pilot_osm.csv")
    if df_comp is not None:
        reg_c_col = find_col(df_comp, ["region_name", "region"])
        sto_col = find_col(df_comp, ["osm_sto_total", "sto_count", "total_sto", "osm_sto_count"])
        t_vin_c_col = find_col(df_comp, ["target_sto_vins", "target_vins_8_15", "unique_vin_8_15"])
        load_col = find_col(df_comp, ["target_vins_per_sto", "vins_per_sto", "cars_per_sto"])

        comp_left, comp_right = st.columns(2)
        with comp_left:
            if reg_c_col and sto_col and t_vin_c_col:
                fig_scatter = px.scatter(
                    df_comp,
                    x=sto_col,
                    y=t_vin_c_col,
                    text=reg_c_col,
                    size=t_vin_c_col,
                    color=load_col if load_col else None,
                    color_continuous_scale="Blues",
                    labels={
                        sto_col: "Кількість СТО в OpenStreetMap (од.)",
                        t_vin_c_col: "Цільовий парк 8–15 років (унікальні VIN)",
                        load_col: "Авто 8–15 р. на 1 СТО",
                    },
                    title="Баланс попиту (VIN 8–15 р.) та пропозиції СТО",
                )
                fig_scatter.update_traces(textposition="top center")
                fig_scatter.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10))
                st.plotly_chart(fig_scatter, use_container_width=True)

        with comp_right:
            if reg_c_col and load_col:
                df_load_sorted = df_comp.sort_values(load_col, ascending=True)
                fig_load = px.bar(
                    df_load_sorted,
                    x=load_col,
                    y=reg_c_col,
                    orientation="h",
                    text=load_col,
                    color=load_col,
                    color_continuous_scale="Teal",
                    labels={
                        load_col: "Цільових авто (8–15 р.) на 1 СТО",
                        reg_c_col: "Регіон",
                    },
                    title="Навантаження на 1 СТО (проксі незадоволеного попиту)",
                )
                fig_load.add_vline(
                    x=281,
                    line_dash="dash",
                    line_color="#EF4444",
                    annotation_text="Медіана пілоту: 281",
                )
                fig_load.update_traces(texttemplate="%{text:.0f}", textposition="outside")
                fig_load.update_layout(height=420, margin=dict(l=10, r=30, t=45, b=10))
                st.plotly_chart(fig_load, use_container_width=True)

        st.markdown("#### Зведена таблиця пілоту конкуренції (11 регіонів)")
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        st.warning(
            "**Обмеження зовнішнього пілоту OpenStreetMap:** дані OSM відображають нерівномірність "
            "картографування (у Києві та Львові СТО нанесені на карту значно детальніше, ніж у менших "
            "областях на кшталт Рівненської), не містять кількості підйомників/постів та недооцінюють "
            "неформальний «гаражний» сектор. Показник *VIN на 1 СТО* є попереднім індикатором перед польовим аудитом."
        )
    else:
        st.warning("Файл `reports/sto_competition_pilot_osm.csv` не знайдено.")