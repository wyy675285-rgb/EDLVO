"""
Dynamic EDLVO Dashboard UI Pro – 含动态占比饼图
v12.0-patch3: EDL修正 · 疏水修正 · 缓存移除 · 能垒优化 · 捕收剂 · 饼图
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import constants

APP_VERSION = "v12.0-patch3"
EPS = 1e-30

EPSILON_0 = constants.epsilon_0
K_B = constants.Boltzmann
E_CHARGE = constants.e
N_A = constants.N_A

MATERIAL_DB = {
    "氟碳铈矿": {"A_vac": 6.69e-20, "color": "#FF6B6B", "theta": 40.0, "gamma_d": 40.0},
    "萤石": {"A_vac": 6.50e-20, "color": "#4ECDC4", "theta": 45.0, "gamma_d": 40.0},
    "方解石": {"A_vac": 10.10e-20, "color": "#45B7D1", "theta": 30.0, "gamma_d": 40.0},
    "煤": {"A_vac": 1.20e-20, "color": "#8B4513", "theta": 80.0, "gamma_d": 35.0},
    "金(探针)": {"A_vac": 25.0e-20, "color": "#FFD166", "theta": 0.0, "gamma_d": 50.0},
    "气泡表面": {"A_vac": 5.00e-20, "color": "#A8DADC", "theta": 180.0, "gamma_d": 21.8},
    "自定义": {"A_vac": 6.69e-20, "color": "#8B949E", "theta": 40.0, "gamma_d": 40.0},
}


@dataclass(frozen=True)
class EDLVOParams:
    scenario: str
    mat1: str
    mat2: str
    r1_nm: float
    r2_nm: float
    a11: float
    a22: float
    psi1_mv: float
    psi2_mv: float
    ion_conc_mol_l: float
    temperature_k: float
    dielectric: float
    c_m: float
    b: float
    k_value: float
    d0_nm: float
    h0_nm: float
    theta1_deg: float
    theta2_deg: float
    gamma_d1: float
    gamma_d2: float
    use_collector: bool = False
    psi1_coll: float = -40.0
    psi2_coll: float = -25.0
    theta1_coll: float = 80.0
    theta2_coll: float = 45.0
    gamma_d1_coll: float = 42.0
    gamma_d2_coll: float = 40.0


def configure_page() -> None:
    st.set_page_config(
        page_title=f"EDLVO 理论演示平台 {APP_VERSION}",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .title-main {
            text-align: center;
            font-size: 38px;
            font-weight: 800;
            background: -webkit-linear-gradient(45deg, #58A6FF, #BC8CF2, #FF7B72);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 2px;
        }
        .title-sub {
            text-align: center;
            font-size: 15px;
            color: #8B949E;
            margin-bottom: 25px;
        }
        .small-note {
            color: #8B949E;
            font-size: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def effective_radius(r1_m: float, r2_m: float, scenario: str = "") -> float:
    if scenario == "AFM探针":
        return r1_m
    denom = r1_m + r2_m
    if denom <= 0:
        return EPS
    return (r1_m * r2_m) / denom


def debye_length(concentration_mol_l: float, z: float, temperature_k: float, eps_r: float) -> tuple[float, float]:
    concentration_m3 = max(concentration_mol_l, EPS) * 1000.0
    lam = np.sqrt(eps_r * EPSILON_0 * K_B * temperature_k / (2 * (z * E_CHARGE) ** 2 * N_A * concentration_m3))
    return 1.0 / lam, lam


def hamaker_132(a1: float, a2: float, a_water: float = 3.70e-20) -> float:
    a1 = max(a1, EPS)
    a2 = max(a2, EPS)
    A132 = (np.sqrt(a1) - np.sqrt(a_water)) * (np.sqrt(a2) - np.sqrt(a_water))
    return np.clip(A132, -1e-19, 1e-19)


def taggart_const(theta_deg: float, gamma_d_s: float, gamma_d_w: float, gamma_w: float,
                  c_m: float, b: float, k_value: float) -> tuple[float, float]:
    theta_rad = np.deg2rad(theta_deg)
    work_adhesion = gamma_w * (1 + np.cos(theta_rad)) - 2 * np.sqrt(max(gamma_d_s, 0.0) * gamma_d_w)
    exponent = np.clip(b * (work_adhesion - k_value), -80, 80)
    c_value = c_m / (1 + np.exp(exponent))
    return c_value, work_adhesion


def vdw_energy(d_nm: np.ndarray, r1_nm: float, r2_nm: float, a132: float, scenario: str) -> np.ndarray:
    d_m = np.maximum(d_nm, 1e-4) * 1e-9
    r_eff = effective_radius(r1_nm * 1e-9, r2_nm * 1e-9, scenario)
    return -a132 * r_eff / (6 * d_m)


def edl_energy(d_nm: np.ndarray, r1_nm: float, r2_nm: float, psi1_mv: float, psi2_mv: float,
               kappa: float, eps_r: float, scenario: str) -> np.ndarray:
    d_m = np.maximum(d_nm, 1e-4) * 1e-9
    psi1_v = psi1_mv * 1e-3
    psi2_v = psi2_mv * 1e-3
    r_eff = effective_radius(r1_nm * 1e-9, r2_nm * 1e-9, scenario)
    exp_kd = np.exp(-kappa * d_m)
    exp_kd = np.clip(exp_kd, 1e-15, 1 - 1e-15)
    prefactor = 2 * np.pi * eps_r * EPSILON_0 * r_eff
    term1 = 2 * psi1_v * psi2_v * np.log((1 + exp_kd) / (1 - exp_kd))
    term2 = (psi1_v ** 2 + psi2_v ** 2) * np.log(1 - exp_kd ** 2)
    return prefactor * (term1 + term2)


def hydrophobic_energy(d_nm: np.ndarray, r1_nm: float, r2_nm: float, c_eff: float,
                       d0_nm: float, h0_nm: float, scenario: str) -> np.ndarray:
    d_m = np.maximum(d_nm, 1e-4) * 1e-9
    r_eff = effective_radius(r1_nm * 1e-9, r2_nm * 1e-9, scenario)
    return -2 * np.pi * r_eff * (c_eff * 1e-3) * (d0_nm * 1e-9) * np.exp(-d_m / (d0_nm * 1e-9))


def solve_edlvo(params: EDLVOParams) -> dict[str, object]:
    kappa, lambda_d = debye_length(params.ion_conc_mol_l, 1.0, params.temperature_k, params.dielectric)
    a132 = hamaker_132(params.a11, params.a22)

    if params.use_collector:
        psi1 = params.psi1_coll
        psi2 = params.psi2_coll
        theta1 = params.theta1_coll
        theta2 = params.theta2_coll
        gamma_d1 = params.gamma_d1_coll
        gamma_d2 = params.gamma_d2_coll
    else:
        psi1 = params.psi1_mv
        psi2 = params.psi2_mv
        theta1 = params.theta1_deg
        theta2 = params.theta2_deg
        gamma_d1 = params.gamma_d1
        gamma_d2 = params.gamma_d2

    c1, adhesion1 = taggart_const(theta1, gamma_d1, 21.8, 72.8, params.c_m, params.b, params.k_value)
    c2, adhesion2 = taggart_const(theta2, gamma_d2, 21.8, 72.8, params.c_m, params.b, params.k_value)
    c_eff = np.sqrt(max(c1 * c2, 0.0))

    d_nm = np.logspace(-0.3, 2.5, 600)
    vdw = vdw_energy(d_nm, params.r1_nm, params.r2_nm, a132, params.scenario)
    edl = edl_energy(d_nm, params.r1_nm, params.r2_nm, psi1, psi2, kappa, params.dielectric, params.scenario)
    hyd = hydrophobic_energy(d_nm, params.r1_nm, params.r2_nm, c_eff, params.d0_nm, params.h0_nm, params.scenario)
    total = vdw + edl + hyd

    barrier_mask = d_nm >= 0.3
    masked_total = total[barrier_mask]
    masked_d = d_nm[barrier_mask]
    max_barrier = float(np.max(masked_total))
    if max_barrier > 1e-21:
        barrier_idx = int(np.argmax(masked_total))
        barrier_energy = float(masked_total[barrier_idx])
        barrier_d = float(masked_d[barrier_idx])
    else:
        barrier_energy = 0.0
        barrier_d = 0.0

    well_idx = int(np.argmin(total))

    df = pd.DataFrame({
        "分离间距 D (nm)": d_nm,
        "范德华位能 (J)": vdw,
        "双电层静电 (J)": edl,
        "疏水结构能 (J)": hyd,
        "EDLVO 总位能 (J)": total,
    })

    return {
        "D": d_nm, "vdw": vdw, "edl": edl, "hyd": hyd, "total": total,
        "df": df, "a132": a132, "lambda_d": lambda_d, "kappa": kappa,
        "c1": c1, "c2": c2, "c_eff": c_eff,
        "adhesion1": adhesion1, "adhesion2": adhesion2,
        "barrier_d": barrier_d, "barrier_energy": barrier_energy,
        "well_d": float(d_nm[well_idx]), "well_energy": float(total[well_idx]),
    }


def read_sidebar() -> tuple[EDLVOParams, bool]:
    mat_names = list(MATERIAL_DB)

    with st.sidebar:
        with st.form("parameter_form"):
            st.markdown("## 体系参数配置")

            scenario = st.selectbox("计算场景", ["同相颗粒之间", "异相颗粒之间", "气泡-颗粒", "AFM探针"],
                                    key="scenario")

            st.markdown("### 几何参数")
            if scenario == "同相颗粒之间":
                r1 = st.number_input("颗粒半径 R (nm)", 1.0, 10000.0, 1000.0, 10.0, key="r_same")
                r2 = r1
            elif scenario == "异相颗粒之间":
                col1, col2 = st.columns(2)
                r1 = col1.number_input("颗粒1半径 (nm)", 1.0, 10000.0, 1000.0, 10.0, key="r1_diff")
                r2 = col2.number_input("颗粒2半径 (nm)", 1.0, 10000.0, 1000.0, 10.0, key="r2_diff")
            elif scenario == "气泡-颗粒":
                col1, col2 = st.columns(2)
                r_bubble = col1.number_input("气泡半径 (μm)", 1.0, 1000.0, 100.0, 10.0, key="r_bubble")
                r_particle = col2.number_input("颗粒半径 (nm)", 1.0, 10000.0, 1000.0, 10.0, key="r_particle")
                r1 = r_particle
                r2 = r_bubble * 1000
            else:
                col1, col2 = st.columns(2)
                r1 = col1.number_input("探针尖端半径 (nm)", 1.0, 200.0, 28.0, 1.0, key="r_tip")
                r2 = col2.number_input("样品颗粒半径 (nm)", 1.0, 10000.0, 1000.0, 10.0, key="r_sample")

            st.markdown("### 材料与 Hamaker 常数")
            if scenario == "同相颗粒之间":
                mat1 = st.selectbox("颗粒材料", mat_names, index=0, key="mat_same")
                mat2 = mat1
            else:
                col1, col2 = st.columns(2)
                mat1 = col1.selectbox("材料1", mat_names, index=0, key="mat1")
                mat2 = col2.selectbox("材料2", mat_names, index=1, key="mat2")

            use_custom_a = st.checkbox("自定义真空 Hamaker 常数", key="use_custom_a")
            if use_custom_a:
                col1, col2 = st.columns(2)
                a11 = col1.number_input("A11 (×10⁻²⁰ J)", 0.1, 50.0,
                                        MATERIAL_DB[mat1]["A_vac"] / 1e-20, 0.01, key="a11") * 1e-20
                a22_default = a11 / 1e-20 if scenario == "同相颗粒之间" else MATERIAL_DB[mat2]["A_vac"] / 1e-20
                a22 = col2.number_input("A22 (×10⁻²⁰ J)", 0.1, 50.0, a22_default, 0.01, key="a22") * 1e-20
            else:
                a11 = MATERIAL_DB[mat1]["A_vac"]
                a22 = MATERIAL_DB[mat2]["A_vac"]

            st.markdown("### 双电层与水相条件")
            col1, col2 = st.columns(2)
            psi1 = col1.number_input(f"{mat1} 电位 ψ₁ (mV)", -100.0, 100.0, -30.0, 1.0, key="psi1")
            psi2_default = psi1 if scenario == "同相颗粒之间" else -30.0
            psi2 = col2.number_input(f"{mat2} 电位 ψ₂ (mV)", -100.0, 100.0, psi2_default, 1.0, key="psi2")

            ion_conc = st.number_input("一价离子浓度 (mol/L)", min_value=1e-9, max_value=10.0,
                                       value=1e-3, format="%.2e", key="ion_conc")
            col1, col2 = st.columns(2)
            temperature = col1.number_input("温度 T (K)", 250.0, 400.0, 298.15, 1.0, key="temperature")
            dielectric = col2.number_input("相对介电常数 εr", 1.0, 120.0, 78.54, 0.1, key="dielectric")

            st.markdown("### Taggart 疏水修正")
            col1, col2 = st.columns(2)
            c_m = col1.number_input("最大自由度常数 Cₘ (mJ/m²)", 0.0, 1000.0, 100.0, 10.0, key="c_m")
            b = col2.number_input("界面吸附指数 b", 0.0, 10.0, 0.5, 0.1, key="b")
            col1, col2, col3 = st.columns(3)
            k_value = col1.number_input("动态平衡常数 K", -100.0, 100.0, 10.0, 1.0, key="k_value")
            d0 = col2.number_input("衰减长度 D₀ (nm)", 0.1, 10.0, 1.0, 0.1, key="d0")
            h0 = col3.number_input("拟合尺度 h₀ (nm)", 0.1, 10.0, 0.5, 0.1, key="h0")

            st.markdown("### 润湿性边界")
            col1, col2 = st.columns(2)
            theta1 = col1.number_input(f"{mat1} 接触角 (°)", 0.0, 180.0,
                                       MATERIAL_DB[mat1]["theta"], 1.0, key="theta1")
            theta2 = col2.number_input(f"{mat2} 接触角 (°)", 0.0, 180.0,
                                       MATERIAL_DB[mat2]["theta"], 1.0, key="theta2")
            gamma_d1 = col1.number_input(f"{mat1} γd", 0.0, 100.0,
                                         MATERIAL_DB[mat1]["gamma_d"], 1.0, key="gamma_d1")
            gamma_d2 = col2.number_input(f"{mat2} γd", 0.0, 100.0,
                                         MATERIAL_DB[mat2]["gamma_d"], 1.0, key="gamma_d2")

            use_collector = st.checkbox("启用表面调理剂/捕收剂影响", value=False, key="use_collector")
            if use_collector:
                st.markdown("#### 调理后表面参数")
                col1, col2 = st.columns(2)
                psi1_coll = col1.number_input(f"{mat1} 调理电位 (mV)", -100.0, 100.0, -40.0, 1.0, key="psi1_coll")
                psi2_coll = col2.number_input(f"{mat2} 调理电位 (mV)", -100.0, 100.0, -25.0, 1.0, key="psi2_coll")
                theta1_coll = col1.number_input(f"{mat1} 调理接触角 (°)", 0.0, 180.0, 80.0, 1.0, key="theta1_coll")
                theta2_coll = col2.number_input(f"{mat2} 调理接触角 (°)", 0.0, 180.0, 45.0, 1.0, key="theta2_coll")
                gamma_d1_coll = col1.number_input(f"{mat1} 调理 γd", 0.0, 100.0, 42.0, 1.0, key="gamma_d1_coll")
                gamma_d2_coll = col2.number_input(f"{mat2} 调理 γd", 0.0, 100.0, 40.0, 1.0, key="gamma_d2_coll")
            else:
                psi1_coll = -40.0
                psi2_coll = -25.0
                theta1_coll = 80.0
                theta2_coll = 45.0
                gamma_d1_coll = 42.0
                gamma_d2_coll = 40.0

            submitted = st.form_submit_button("应用参数并解算", type="primary", use_container_width=True)

    params = EDLVOParams(
        scenario=scenario,
        mat1=mat1, mat2=mat2,
        r1_nm=float(r1), r2_nm=float(r2),
        a11=float(a11), a22=float(a22),
        psi1_mv=float(psi1), psi2_mv=float(psi2),
        ion_conc_mol_l=float(ion_conc),
        temperature_k=float(temperature),
        dielectric=float(dielectric),
        c_m=float(c_m), b=float(b), k_value=float(k_value),
        d0_nm=float(d0), h0_nm=float(h0),
        theta1_deg=float(theta1), theta2_deg=float(theta2),
        gamma_d1=float(gamma_d1), gamma_d2=float(gamma_d2),
        use_collector=use_collector,
        psi1_coll=float(psi1_coll), psi2_coll=float(psi2_coll),
        theta1_coll=float(theta1_coll), theta2_coll=float(theta2_coll),
        gamma_d1_coll=float(gamma_d1_coll), gamma_d2_coll=float(gamma_d2_coll),
    )
    return params, submitted


def make_particle_figure(params: EDLVOParams, result: dict[str, object], distance_nm: float) -> go.Figure:
    lambda_nm = float(result["lambda_d"]) * 1e9
    half_dist = distance_nm / 2.0
    particle_radius = 1.0
    edl_radius = 1.0 + np.clip(lambda_nm / 10.0, 0.05, 2.0)
    theta = np.linspace(0, 2 * np.pi, 240)
    centers = [-half_dist, half_dist]

    particle_colors = ["#FF7B72", "#58A6FF"]
    fill_colors = ["rgba(255,123,114,0.25)", "rgba(88,166,255,0.25)"]
    if params.scenario == "气泡-颗粒":
        fill_colors[1] = "rgba(173,216,255,0.18)"
        particle_colors[1] = "#A5D8FF"

    fig = go.Figure()
    for idx, center in enumerate(centers):
        fig.add_trace(go.Scatter(
            x=center + particle_radius * np.cos(theta),
            y=particle_radius * np.sin(theta),
            fill="toself", mode="lines",
            line=dict(color=particle_colors[idx], width=3),
            fillcolor=fill_colors[idx],
            name=params.mat1 if idx == 0 else params.mat2,
        ))
        fig.add_trace(go.Scatter(
            x=center + edl_radius * np.cos(theta),
            y=edl_radius * np.sin(theta),
            mode="lines",
            line=dict(color="rgba(0,255,255,0.55)", dash="dot", width=2),
            showlegend=False, hoverinfo="skip",
        ))

    fig.add_annotation(
        x=0, y=-1.45,
        text=f"<b>D = {distance_nm:.2f} nm</b><br>Debye Length = {lambda_nm:.2f} nm",
        showarrow=False,
        font=dict(size=12, color="#F0F6FC"),
    )
    margin = max(3.6, half_dist + edl_radius + 0.8)
    fig.update_layout(
        height=390, template="plotly_dark",
        xaxis=dict(visible=False, range=[-margin, margin], scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False, range=[-margin * 0.58, margin * 0.58]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.02, x=0.02, font=dict(size=11)),
        margin=dict(l=0, r=0, t=28, b=0),
    )
    return fig


def make_energy_figure(result: dict[str, object], distance_nm: float) -> go.Figure:
    d_nm = result["D"]
    total = result["total"]
    current_total = float(np.interp(distance_nm, d_nm, total))
    y_min = float(np.min(total))
    y_max = float(np.max(total))
    pad = max((y_max - y_min) * 0.18, 1e-21)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d_nm, y=result["vdw"], mode="lines", name="van der Waals",
                             line=dict(dash="dash", width=2, color="#79C0FF")))
    fig.add_trace(go.Scatter(x=d_nm, y=result["edl"], mode="lines", name="Electrostatic EDL",
                             line=dict(dash="dot", width=2, color="#FFA657")))
    fig.add_trace(go.Scatter(x=d_nm, y=result["hyd"], mode="lines", name="Hydrophobic",
                             line=dict(dash="dashdot", width=2, color="#D2A8FF")))
    fig.add_trace(go.Scatter(x=d_nm, y=total, mode="lines", name="Total EDLVO",
                             line=dict(width=3.4, color="#FF7B72")))
    fig.add_trace(go.Scatter(
        x=[distance_nm], y=[current_total],
        mode="markers+text",
        text=[f"{current_total:.2e} J"],
        textposition="top right",
        marker=dict(size=11, color="#FFFFFF", line=dict(color="#FFD166", width=2.5)),
        name="Current Position",
    ))
    fig.add_vline(x=distance_nm, line=dict(color="rgba(255,209,102,0.35)", width=1.5, dash="dash"))
    fig.update_layout(
        height=390, template="plotly_dark",
        xaxis_type="log",
        xaxis_title="Separation Distance D (nm)",
        yaxis_title="Interaction Energy (J)",
        yaxis=dict(range=[y_min - pad, y_max + pad],
                   gridcolor="rgba(255,255,255,0.06)",
                   zerolinecolor="rgba(255,255,255,0.25)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99,
                    bgcolor="rgba(0,0,0,0.35)", font=dict(size=10)),
        margin=dict(l=10, r=10, t=12, b=10),
    )
    return fig


def make_pie_chart(result: dict[str, object], distance_nm: float) -> go.Figure:
    """绘制当前距离下三种作用能的绝对值占比饼图"""
    d_nm = result["D"]
    vdw_val = np.interp(distance_nm, d_nm, result["vdw"])
    edl_val = np.interp(distance_nm, d_nm, result["edl"])
    hyd_val = np.interp(distance_nm, d_nm, result["hyd"])

    labels = ["van der Waals", "Electrostatic EDL", "Hydrophobic"]
    values = [abs(vdw_val), abs(edl_val), abs(hyd_val)]
    colors = ["#79C0FF", "#FFA657", "#D2A8FF"]

    total_abs = sum(values)
    if total_abs < 1e-30:
        # 避免空饼图
        values = [1, 1, 1]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        marker=dict(colors=colors, line=dict(color="#0D1117", width=1)),
        textinfo="label+percent",
        hole=0.3,
        sort=False,
        direction="clockwise",
        showlegend=False,
    ))
    fig.update_layout(
        height=280,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=10),
        title=dict(
            text=f"占比分析 @ D = {distance_nm:.2f} nm",
            font=dict(size=14, color="#F0F6FC"),
            x=0.5,
        ),
    )
    return fig


def render_metrics(result: dict[str, object]) -> None:
    cols = st.columns(5)
    metrics = [
        ("德拜厚度 λD", f"{float(result['lambda_d']) * 1e9:.2f} nm"),
        ("有效 Hamaker 常数", f"{float(result['a132']) / 1e-20:.2f}e-20 J"),
        ("第一能垒峰值", f"{max(0.0, float(result['barrier_energy'])):.2e} J"),
        ("临界位垒距离", f"{float(result['barrier_d']):.2f} nm"),
        ("主凝聚能谷深", f"{float(result['well_energy']):.2e} J"),
    ]
    for col, (label, value) in zip(cols, metrics):
        with col:
            with st.container(border=True):
                st.metric(label, value)


def render_prediction(result: dict[str, object]) -> None:
    barrier_energy = float(result["barrier_energy"])
    well_energy = float(result["well_energy"])
    if well_energy < -1e-20 and barrier_energy <= 1e-21:
        st.success(
            "### 热力学自发接触体系\n\n"
            "- 界面不存在有效正向排斥能垒，总位能曲线直接进入深层主能谷。\n\n"
            "- 浮选动力学上，气泡与矿物颗粒碰撞后更容易发生液膜破裂与稳定黏附。"
        )
    elif barrier_energy > 1e-21:
        st.warning(
            "### 稳态排斥阻碍体系\n\n"
            f"- 检测到正向能垒约为 **{barrier_energy:.2e} J**，体系存在明显排斥屏障。\n\n"
            "- 可通过提高离子强度、调整 pH 或药剂调理压缩双电层并改变表面疏水性。"
        )
    else:
        st.info(
            "### 亚稳态/条件凝聚体系\n\n"
            "- 总位能曲线处于弱排斥或第二能谷诱导区。\n\n"
            "- 两相附着更依赖外部流体动力学输入，例如湍流碰撞能与剪切环境。"
        )


def main() -> None:
    configure_page()
    params, submitted = read_sidebar()

    if submitted or "params" not in st.session_state:
        st.session_state.params = params
        st.session_state.result = solve_edlvo(params)

    params = st.session_state.params
    result = st.session_state.result

    st.markdown('<div class="title-main">动态 EDLVO 理论解算与分析平台</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="title-sub">Van der Waals • Double Layer Electric • Taggart Hydrophobic Structural Energy</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("##### 动力学滑块：实时调整纳米相近程分离距离 D")
        dynamic_dist = st.slider("分离间距 Distance (nm)", 0.1, 30.0, 3.5, 0.05,
                                 label_visibility="collapsed", key="dynamic_dist")

    left_col, right_col = st.columns([1, 1.2])
    with left_col:
        with st.container(border=True):
            st.markdown("**双球/气泡-颗粒电荷屏蔽形态动力学演化**")
            st.plotly_chart(make_particle_figure(params, result, dynamic_dist), use_container_width=True)

    with right_col:
        with st.container(border=True):
            st.markdown("**经典/拓展分量热力学界面位能曲线**")
            st.plotly_chart(make_energy_figure(result, dynamic_dist), use_container_width=True)

    # ---------- 新增：饼图与量化指标并列 ----------
    st.markdown("### 热力学量化指标")
    metrics_col, pie_col = st.columns([3, 2])
    with metrics_col:
        render_metrics(result)
    with pie_col:
        with st.container(border=True):
            st.plotly_chart(make_pie_chart(result, dynamic_dist), use_container_width=True)

    left_bottom, right_bottom = st.columns([1.3, 1])
    with left_bottom:
        with st.container(border=True):
            st.markdown("**界面作用位能矩阵流数据**")
            df = result["df"]
            st.dataframe(
                df.style.format({
                    "分离间距 D (nm)": "{:.3f}",
                    "范德华位能 (J)": "{:.3e}",
                    "双电层静电 (J)": "{:.3e}",
                    "疏水结构能 (J)": "{:.3e}",
                    "EDLVO 总位能 (J)": "{:.3e}",
                }),
                height=230,
                use_container_width=True,
            )
            dl1, dl2, _ = st.columns([1, 1, 2])
            csv_data = df.to_csv(index=False, encoding="utf-8-sig")
            dl1.download_button("导出 CSV", csv_data, file_name="edlvo_result.csv",
                                mime="text/csv", use_container_width=True, key="download_csv")
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="EDLVO_解算")
            dl2.download_button(
                "导出 Excel", excel_buffer.getvalue(),
                file_name="edlvo_result.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True, key="download_excel",
            )

    with right_bottom:
        with st.container(border=True):
            st.markdown("**矿物表面选矿与浮选行为动力学预测**")
            render_prediction(result)
            collector_note = "（已应用捕收剂调理）" if params.use_collector else ""
            st.markdown(
                f'<div class="small-note">当前材料：{params.mat1} / {params.mat2}；'
                f'Ceff = {float(result["c_eff"]):.2f} mJ/m² {collector_note}</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown(
        f'<center style="color:#8B949E; font-size:12px;">EDLVO Computational Dashboard Pro {APP_VERSION} | Streamlit Native UI</center>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()