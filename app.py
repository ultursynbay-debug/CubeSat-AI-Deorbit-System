from pathlib import Path
from datetime import datetime
import io
import math
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------
# CubeSat AI Deorbit System
# Physics equations and atmosphere table are transferred from
# the user's Google Colab notebook. The trained model is loaded
# from the supplied .pkl artifact.
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "CubeSat_AI_Model.pkl"
INFO_PATH = ROOT / "models" / "CubeSat_AI_Info.pkl"

Re = 6_371_000.0                 # Earth radius, m
mu = 3.986004418e14              # Earth gravitational parameter, m^3/s^2
g0 = 9.80665                     # m/s^2
TARGET_ALTITUDE_KM = 120.0

ATMOSPHERE_ALTITUDES = np.array(
    [120, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800],
    dtype=float
)
ATMOSPHERE_DENSITIES = np.array(
    [2.0e-8, 2.0e-9, 2.8e-10, 7.0e-11, 2.0e-11, 7.0e-12,
     3.0e-12, 1.5e-12, 7.0e-13, 2.0e-13, 6.0e-14, 2.0e-14],
    dtype=float
)

FEATURES = [
    "Initial_Altitude_km",
    "Mass_kg",
    "Sail_Area_m2",
    "Drag_Coefficient",
]

st.set_page_config(
    page_title="CubeSat AI Deorbit System",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not INFO_PATH.exists():
        raise FileNotFoundError(
            "Не найдены файлы модели. Проверьте папку models/."
        )
    # The model was serialized with scikit-learn 1.6.1.
    # requirements.txt pins that version for reproducibility.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = joblib.load(MODEL_PATH)
        info = joblib.load(INFO_PATH)
    return model, info

def atmospheric_density(h_km: float) -> float:
    """Log-linear interpolation of the atmosphere table from Colab."""
    h = float(np.clip(h_km, ATMOSPHERE_ALTITUDES[0], ATMOSPHERE_ALTITUDES[-1]))
    log_density = np.interp(
        h,
        ATMOSPHERE_ALTITUDES,
        np.log(ATMOSPHERE_DENSITIES)
    )
    return float(np.exp(log_density))

def validate_inputs(h: float, mass: float, area: float, cd: float):
    limits = [
        ("Высота", h, 300.0, 500.0, "км"),
        ("Масса", mass, 1.0, 10.0, "кг"),
        ("Площадь паруса", area, 0.1, 1.0, "м²"),
        ("Коэффициент Cd", cd, 1.8, 2.4, ""),
    ]
    for name, value, low, high, unit in limits:
        if not low <= float(value) <= high:
            raise ValueError(f"{name} должна быть в диапазоне {low:g}–{high:g} {unit}".strip())

def physical_deorbit_time(h0_km: float, mass_kg: float, area_m2: float, cd: float) -> float:
    """Same numerical integration method as Colab Step 7."""
    validate_inputs(h0_km, mass_kg, area_m2, cd)
    if h0_km <= TARGET_ALTITUDE_KM:
        return 0.0
    heights_km = np.linspace(TARGET_ALTITUDE_KM, h0_km, 1000)
    radii_m = Re + heights_km * 1000.0
    densities = np.array([atmospheric_density(h) for h in heights_km])
    dr_dt = densities * cd * area_m2 / mass_kg * np.sqrt(mu * radii_m)
    if np.any(dr_dt <= 0) or not np.all(np.isfinite(dr_dt)):
        raise ValueError("Физическая модель получила некорректные значения скорости снижения.")
    time_seconds = np.trapezoid(1.0 / dr_dt, heights_km * 1000.0)
    return float(time_seconds / 86400.0)

def ai_deorbit_time(model, h: float, mass: float, area: float, cd: float) -> float:
    """The model predicts log1p(time); invert with expm1 as in Colab."""
    validate_inputs(h, mass, area, cd)
    row = pd.DataFrame([{
        "Initial_Altitude_km": float(h),
        "Mass_kg": float(mass),
        "Sail_Area_m2": float(area),
        "Drag_Coefficient": float(cd),
    }], columns=FEATURES)
    log_prediction = float(model.predict(row)[0])
    prediction = float(np.expm1(log_prediction))
    return max(0.0, prediction)

def orbit_trajectory(h0_km: float, mass_kg: float, area_m2: float, cd: float, points: int = 600):
    """Trajectory consistent with the Colab numerical rate equation."""
    validate_inputs(h0_km, mass_kg, area_m2, cd)
    heights_km = np.linspace(h0_km, TARGET_ALTITUDE_KM, points)
    radii_m = Re + heights_km * 1000.0
    densities = np.array([atmospheric_density(h) for h in heights_km])
    speed_rate = densities * cd * area_m2 / mass_kg * np.sqrt(mu * radii_m)
    dh_m = np.diff(heights_km) * 1000.0
    dt_days = np.abs(dh_m) / speed_rate[:-1] / 86400.0
    times_days = np.concatenate([[0.0], np.cumsum(dt_days)])
    return times_days, heights_km

def orbital_parameters(h_km: float):
    radius = Re + h_km * 1000.0
    velocity = math.sqrt(mu / radius)
    period = 2 * math.pi * math.sqrt(radius**3 / mu)
    density = atmospheric_density(h_km)
    return velocity, period, density

def make_pdf_report(results: dict) -> bytes:
    """Create a compact PDF report with ReportLab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=18*mm, leftMargin=18*mm,
        topMargin=18*mm, bottomMargin=18*mm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SmallNote", parent=styles["BodyText"], fontSize=8,
        leading=11, textColor=colors.HexColor("#52657A")
    ))
    story = [
        Paragraph("CubeSat AI Deorbit System", styles["Title"]),
        Paragraph("Отчёт о прогнозировании пассивного сведения CubeSat", styles["Heading2"]),
        Spacer(1, 8*mm),
        Paragraph(f"Дата формирования: {datetime.now().strftime('%d.%m.%Y %H:%M')}", styles["SmallNote"]),
        Spacer(1, 5*mm),
    ]
    rows = [["Параметр", "Значение"],]
    for label, key, unit in [
        ("Начальная высота", "altitude", "км"),
        ("Масса CubeSat", "mass", "кг"),
        ("Площадь тормозного паруса", "area", "м²"),
        ("Коэффициент сопротивления Cd", "cd", ""),
        ("Целевая высота", "target", "км"),
        ("Прогноз ИИ", "ai", "суток"),
        ("Физическая модель", "physics", "суток"),
        ("Абсолютная разница", "difference", "суток"),
    ]:
        rows.append([label, f"{results[key]:.4f} {unit}".strip()])
    table = Table(rows, colWidths=[95*mm, 65*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#173653")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#C7D2DE")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("PADDING", (0,0), (-1,-1), 7),
    ]))
    story += [table, Spacer(1, 7*mm)]
    story.append(Paragraph(
        "Примечание: расчёт основан на упрощённой физической модели и табличной "
        "модели плотности атмосферы из учебного проекта. Результаты являются "
        "расчётной оценкой и не заменяют полноценный анализ реальной орбитальной миссии.",
        styles["SmallNote"]
    ))
    doc.build(story)
    return buffer.getvalue()

def make_excel_report(results: dict, history: pd.DataFrame | None = None) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame([results]).to_excel(writer, index=False, sheet_name="Прогноз")
        if history is not None and not history.empty:
            history.to_excel(writer, index=False, sheet_name="Сравнение")
        atmosphere = pd.DataFrame({
            "Высота, км": ATMOSPHERE_ALTITUDES,
            "Плотность, кг/м³": ATMOSPHERE_DENSITIES,
        })
        atmosphere.to_excel(writer, index=False, sheet_name="Атмосфера")
    return buffer.getvalue()

# -------------------- Sidebar --------------------
st.sidebar.markdown("## 🛰️ CubeSat AI")
st.sidebar.caption("DEORBIT ENGINEERING PLATFORM")
page = st.sidebar.radio(
    "РАЗДЕЛЫ",
    ["Главная и прогноз ИИ", "Моделирование орбиты", "Оптимизация паруса", "Сравнение экспериментов", "Отчёты"],
)
st.sidebar.divider()
st.sidebar.caption("Модель: Random Forest Regressor v2.0")
st.sidebar.caption("Диапазоны модели: 300–500 км · 1–10 кг · 0,1–1,0 м² · Cd 1,8–2,4")

try:
    model, model_info = load_artifacts()
except Exception as exc:
    st.error(f"Не удалось загрузить модель: {exc}")
    st.stop()

st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(180deg, #0b1726 0%, #101f31 100%);}
    [data-testid="stHeader"] {background: rgba(0,0,0,0);}
    [data-testid="stSidebar"] {background: #0a1421;}
    .block-container {padding-top: 1.5rem; max-width: 1450px;}
    h1,h2,h3,p, label {color: #e8f0f8;}
    div[data-testid="stMetric"] {
      background: #172b40; border: 1px solid #29445e;
      padding: 14px; border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🛰️ CubeSat AI Deorbit System")
st.caption("Система интеллектуального прогнозирования пассивного сведения малых космических аппаратов")

# Shared parameter controls
with st.sidebar:
    st.markdown("### ПАРАМЕТРЫ CUBESAT")
    h = st.slider("Начальная высота, км", 300.0, 500.0, 400.0, 5.0)
    mass = st.slider("Масса спутника, кг", 1.0, 10.0, 4.0, 0.1)
    area = st.slider("Площадь паруса, м²", 0.10, 1.00, 0.25, 0.01)
    cd = st.slider("Коэффициент Cd", 1.80, 2.40, 2.20, 0.01)

ai_time = ai_deorbit_time(model, h, mass, area, cd)
physics_time = physical_deorbit_time(h, mass, area, cd)
difference = abs(ai_time - physics_time)
current_result = {
    "altitude": h, "mass": mass, "area": area, "cd": cd,
    "target": TARGET_ALTITUDE_KM, "ai": ai_time,
    "physics": physics_time, "difference": difference,
}
st.session_state["current_result"] = current_result

if page == "Главная и прогноз ИИ":
    st.subheader("Панель прогнозирования")
    c1, c2, c3 = st.columns(3)
    c1.metric("Прогноз ИИ", f"{ai_time:.2f} суток")
    c2.metric("Физическая модель", f"{physics_time:.2f} суток")
    c3.metric("Разница", f"{difference:.2f} суток")
    st.info("ИИ использует сохранённую улучшенную модель Random Forest. Выход модели преобразуется из log1p обратно в сутки.")
    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.markdown("#### Входные параметры")
        st.dataframe(pd.DataFrame({
            "Параметр": ["Высота", "Масса", "Площадь паруса", "Cd"],
            "Значение": [f"{h:.1f} км", f"{mass:.2f} кг", f"{area:.2f} м²", f"{cd:.2f}"],
        }), hide_index=True, use_container_width=True)
        st.markdown("#### Метрики сохранённой модели")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{model_info.get('MAE', float('nan')):.3f}")
        m2.metric("RMSE", f"{model_info.get('RMSE', float('nan')):.3f}")
        m3.metric("R²", f"{model_info.get('R2', float('nan')):.4f}")
        st.caption("Метрики из файла CubeSat_AI_Info.pkl; они относятся к тестовой выборке исходного обучения.")
    with col2:
        fig = go.Figure(go.Bar(
            x=["ИИ", "Физическая модель"],
            y=[ai_time, physics_time],
            marker_color=["#36A3FF", "#F59E0B"],
            text=[f"{ai_time:.2f}", f"{physics_time:.2f}"],
            textposition="outside"
        ))
        fig.update_layout(
            title="Сравнение времени сведения",
            yaxis_title="Время, суток",
            template="plotly_dark", height=360,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

elif page == "Моделирование орбиты":
    st.subheader("Моделирование пассивного снижения орбиты")
    times, heights = orbit_trajectory(h, mass, area, cd)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=heights, mode="lines",
        name="Физическая модель",
        line=dict(color="#43B5FF", width=3)
    ))
    fig.add_hline(
        y=TARGET_ALTITUDE_KM, line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Целевая высота {TARGET_ALTITUDE_KM:.0f} км"
    )
    fig.update_layout(
        title="Высота орбиты во времени",
        xaxis_title="Время, суток", yaxis_title="Высота, км",
        template="plotly_dark", height=520
    )
    st.plotly_chart(fig, use_container_width=True)
    velocity, period, density = orbital_parameters(h)
    a, b, c = st.columns(3)
    a.metric("Орбитальная скорость", f"{velocity/1000:.3f} км/с")
    b.metric("Период обращения", f"{period/60:.2f} мин")
    c.metric("Плотность атмосферы", f"{density:.3e} кг/м³")
    st.caption("Траектория рассчитывается физической моделью из Colab; прогноз ИИ показан отдельно на главной странице.")

elif page == "Оптимизация паруса":
    st.subheader("Подбор площади тормозного паруса")
    st.write("Сравнение расчётного времени по физической модели и прогноза ИИ для выбранного диапазона площади.")
    areas = np.round(np.arange(0.10, 1.001, 0.025), 3)
    rows = []
    for a in areas:
        rows.append({
            "Площадь паруса, м²": a,
            "Физическая модель, сутки": physical_deorbit_time(h, mass, float(a), cd),
            "Прогноз ИИ, сутки": ai_deorbit_time(model, h, mass, float(a), cd),
        })
    opt_df = pd.DataFrame(rows)
    best_idx = opt_df["Физическая модель, сутки"].idxmin()
    best = opt_df.loc[best_idx]
    st.metric("Минимальное время в проверенном диапазоне", f"{best['Физическая модель, сутки']:.2f} суток",
              help=f"Площадь паруса {best['Площадь паруса, м²']:.3f} м². В заданном диапазоне больше площадь обычно даёт более быстрое снижение.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=opt_df["Площадь паруса, м²"], y=opt_df["Физическая модель, сутки"],
                             mode="lines+markers", name="Физическая модель"))
    fig.add_trace(go.Scatter(x=opt_df["Площадь паруса, м²"], y=opt_df["Прогноз ИИ, сутки"],
                             mode="lines+markers", name="ИИ", line=dict(dash="dash")))
    fig.update_layout(title="Влияние площади тормозного паруса", xaxis_title="Площадь, м²",
                      yaxis_title="Время сведения, суток", template="plotly_dark", height=480)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(opt_df.iloc[::4].round(3), hide_index=True, use_container_width=True)
    st.caption("Это поиск минимума времени только в пределах заданного диапазона и при фиксированных остальных параметрах; конструкционные ограничения паруса здесь не моделируются.")

elif page == "Сравнение экспериментов":
    st.subheader("Сравнение конфигураций CubeSat")
    if "experiments" not in st.session_state:
        st.session_state["experiments"] = []
    left, right = st.columns([1, 2])
    with left:
        st.write("Текущая конфигурация")
        st.write(f"Высота: **{h:.1f} км**")
        st.write(f"Масса: **{mass:.2f} кг**")
        st.write(f"Площадь: **{area:.2f} м²**")
        st.write(f"Cd: **{cd:.2f}**")
        if st.button("＋ Добавить текущий расчёт", use_container_width=True):
            st.session_state["experiments"].append({
                "Высота, км": h, "Масса, кг": mass, "Площадь, м²": area, "Cd": cd,
                "ИИ, сутки": ai_time, "Физическая модель, сутки": physics_time,
                "Разница, сутки": difference,
            })
            st.success("Расчёт добавлен в список.")
        if st.button("Очистить сравнение", use_container_width=True):
            st.session_state["experiments"] = []
    with right:
        if st.session_state["experiments"]:
            exp_df = pd.DataFrame(st.session_state["experiments"])
            st.dataframe(exp_df.round(3), use_container_width=True, hide_index=True)
            chart = go.Figure()
            chart.add_trace(go.Bar(x=[f"Опыт {i+1}" for i in range(len(exp_df))],
                                   y=exp_df["ИИ, сутки"], name="ИИ"))
            chart.add_trace(go.Bar(x=[f"Опыт {i+1}" for i in range(len(exp_df))],
                                   y=exp_df["Физическая модель, сутки"], name="Физическая модель"))
            chart.update_layout(barmode="group", template="plotly_dark",
                                title="Сравнение экспериментов", yaxis_title="Время, суток")
            st.plotly_chart(chart, use_container_width=True)
        else:
            st.info("Добавь несколько конфигураций с помощью ползунков слева и кнопки «Добавить текущий расчёт».")

elif page == "Отчёты":
    st.subheader("Формирование отчёта")
    st.write("Отчёт будет сформирован для текущих параметров, выбранных в боковой панели.")
    st.json({
        "Параметры": {
            "Высота, км": h, "Масса, кг": mass,
            "Площадь паруса, м²": area, "Cd": cd,
        },
        "Результаты": {
            "Прогноз ИИ, суток": round(ai_time, 4),
            "Физическая модель, суток": round(physics_time, 4),
            "Абсолютная разница, суток": round(difference, 4),
        }
    })
    history = pd.DataFrame(st.session_state.get("experiments", []))
    col1, col2 = st.columns(2)
    with col1:
        pdf_bytes = make_pdf_report(current_result)
        st.download_button(
            "⬇ Скачать PDF-отчёт", data=pdf_bytes,
            file_name="CubeSat_Deorbit_Report.pdf",
            mime="application/pdf", use_container_width=True
        )
    with col2:
        xlsx_bytes = make_excel_report(current_result, history)
        st.download_button(
            "⬇ Скачать Excel-отчёт", data=xlsx_bytes,
            file_name="CubeSat_Deorbit_Report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

st.divider()
st.caption("Учебный исследовательский инструмент. Модель атмосферы и динамики упрощена; для реального проектирования миссии требуется верификация по достоверным атмосферным и орбитальным данным.")
