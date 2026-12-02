"""
Generador reproducible del Informe Técnico (PDF) y Presentación Ejecutiva (PPTX)
para el Trabajo Final (TF1 - CC209).
Lee directamente los CSVs, JSON y figuras reales generados en reports/ y models/.

Ejecución:
    python scripts/build_reports_tf1.py
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import FIGURES_TF1_DIR, MODELS_DIR, REPORTS_DIR


# =============================================================================
# PALETA DE DISEÑO EJECUTIVO (PPTX + PDF)
# =============================================================================

FONT_NAME = "Segoe UI"

NAVY = RGBColor(15, 41, 74)          # #0F294A - Primario profundo
NAVY_MID = RGBColor(24, 59, 107)     # #183B6B - Panel secundario portada
BLUE = RGBColor(30, 90, 168)         # #1E5AA8 - Acento corporativo
TEAL = RGBColor(13, 148, 136)        # #0D9488 - Acento principal
TEAL_DARK = RGBColor(15, 118, 110)   # #0F766E - Contraste alto
TEAL_LIGHT = RGBColor(230, 247, 245) # #E6F7F5 - Fondo resaltado
SLATE_BG = RGBColor(245, 247, 251)   # #F5F7FB - Lienzo suave de slides
CARD_BORDER = RGBColor(220, 228, 240)# #DCE4F0 - Borde sutil de tarjetas
ROW_ALT = RGBColor(248, 250, 253)    # #F8FAFD - Zebra striping
DARK_TEXT = RGBColor(30, 41, 59)     # #1E293B - Texto principal
MUTED = RGBColor(100, 116, 139)      # #64748B - Texto secundario
WHITE = RGBColor(255, 255, 255)

GREEN = RGBColor(5, 150, 105)        # #059669
GREEN_BG = RGBColor(220, 252, 231)   # #DCFCE7
AMBER = RGBColor(217, 119, 6)        # #D97706
AMBER_BG = RGBColor(254, 243, 199)   # #FEF3C7
CORAL = RGBColor(220, 38, 38)        # #DC2626
CORAL_BG = RGBColor(254, 226, 226)   # #FEE2E2
BLUE_BG = RGBColor(219, 234, 254)    # #DBEAFE
DARK_TERM = RGBColor(15, 23, 42)     # #0F172A

RL_NAVY = colors.HexColor("#0F294A")
RL_TEAL = colors.HexColor("#0D9488")
RL_TEAL_LIGHT = colors.HexColor("#E6F7F5")
RL_LIGHT = colors.HexColor("#F5F7FB")
RL_BORDER = colors.HexColor("#CBD5E1")
RL_TEXT = colors.HexColor("#1E293B")
RL_MUTED = colors.HexColor("#64748B")


def _load_data() -> dict:
    with open(MODELS_DIR / "metadata_tf1.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return {
        "metadata": metadata,
        "ablation": pd.read_csv(REPORTS_DIR / "ablation_feature_engineering_tf1.csv"),
        "cv10": pd.read_csv(REPORTS_DIR / "comparacion_modelos_cv_tf1.csv"),
        "wilcoxon": pd.read_csv(REPORTS_DIR / "wilcoxon_cv_tf1.csv"),
        "cal": pd.read_csv(REPORTS_DIR / "calibracion_oof_tf1.csv"),
        "oof_thr": pd.read_csv(REPORTS_DIR / "comparacion_umbrales_oof_tf1.csv"),
        "test": pd.read_csv(REPORTS_DIR / "evaluacion_final_test_tf1.csv"),
        "sens": pd.read_csv(REPORTS_DIR / "sensibilidad_economica_tf1.csv"),
        "clust_comp": pd.read_csv(REPORTS_DIR / "comparacion_clustering_tf1.csv"),
        "profiles": pd.read_csv(REPORTS_DIR / "perfiles_clusters_tf1.csv"),
        "shap_imp": pd.read_csv(REPORTS_DIR / "shap_importancia_global_tf1.csv"),
        "err_quad": pd.read_csv(REPORTS_DIR / "error_analysis_cuadrantes_tf1.csv"),
        "err_seg": pd.read_csv(REPORTS_DIR / "error_analysis_segmentos_tf1.csv"),
        "err_cases": pd.read_csv(REPORTS_DIR / "error_analysis_casos_tf1.csv"),
    }


def _fmt_usd(val: float, show_plus: bool = False) -> str:
    sign = "-" if val < 0 else ("+" if (show_plus and val > 0) else "")
    return f"{sign}${abs(val):,.0f}"


def _fit_image_dims(img_path: Path, max_w: float, max_h: float) -> tuple[float, float]:
    with PILImage.open(img_path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    return w * ratio, h * ratio


# =============================================================================
# GENERACIÓN DEL INFORME TÉCNICO EN PDF (REPORTLAB)
# =============================================================================

def _rl_table(
    data_rows: list[list],
    col_widths=None,
    font_size: int = 8,
    highlight_row: int | None = None,
) -> Table:
    tbl = Table(data_rows, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), RL_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, RL_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, RL_BORDER),
        ("LINEBELOW", (0, 0), (-1, 0), 1.4, RL_TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    if highlight_row is not None and 0 < highlight_row < len(data_rows):
        style_cmds.extend([
            ("BACKGROUND", (0, highlight_row), (-1, highlight_row), RL_TEAL_LIGHT),
            ("FONTNAME", (0, highlight_row), (-1, highlight_row), "Helvetica-Bold"),
        ])
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _rl_image(img_path: Path, max_w_cm: float = 16.8, max_h_cm: float = 8.0) -> RLImage:
    w_pt, h_pt = _fit_image_dims(img_path, max_w_cm * cm, max_h_cm * cm)
    im = RLImage(str(img_path), width=w_pt, height=h_pt)
    im.hAlign = "CENTER"
    return im


def _pdf_on_first_page(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(RL_NAVY)
    canvas.rect(0, h - 1.35 * cm, w, 1.35 * cm, stroke=0, fill=1)
    canvas.setFillColor(RL_TEAL)
    canvas.rect(0, h - 1.48 * cm, w, 0.13 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(1.8 * cm, h - 0.85 * cm, "UNIVERSIDAD PERUANA DE CIENCIAS APLICADAS (UPC)  |  DATA MINING TOOLS (CC209)")
    canvas.setFillColor(RL_MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(1.8 * cm, 1.0 * cm, "Informe Técnico Trabajo Final (TF1) — Telco Customer Churn")
    canvas.drawRightString(w - 1.8 * cm, 1.0 * cm, f"Página {doc.page}")
    canvas.restoreState()


def _pdf_on_later_pages(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(RL_BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(1.8 * cm, h - 1.35 * cm, w - 1.8 * cm, h - 1.35 * cm)
    canvas.setFillColor(RL_NAVY)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawString(1.8 * cm, h - 1.15 * cm, "TF1 — Sistema Predictivo de Fuga de Clientes (Customer Churn)")
    canvas.setFillColor(RL_TEAL)
    canvas.drawRightString(w - 1.8 * cm, h - 1.15 * cm, "CC209 · Ciclo 2026-20")
    canvas.line(1.8 * cm, 1.35 * cm, w - 1.8 * cm, 1.35 * cm)
    canvas.setFillColor(RL_MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(1.8 * cm, 0.95 * cm, "UPC · Equipo Telco Churn TF1 (Basas · Rojas · Chavez · Gamero)")
    canvas.drawRightString(w - 1.8 * cm, 0.95 * cm, f"Página {doc.page}")
    canvas.restoreState()


def build_pdf(data: dict, out_path: Path):
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.7 * cm,
        title="Informe Trabajo Final TF1 - Telco Customer Churn (CC209)",
    )
    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=21, leading=26, textColor=RL_NAVY, spaceAfter=6, alignment=0,
    )
    s_subtitle = ParagraphStyle(
        "SubCustom", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=11, leading=15, textColor=RL_TEAL, spaceAfter=6,
    )
    s_h1 = ParagraphStyle(
        "H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=12.5, leading=16, textColor=RL_NAVY, spaceBefore=10, spaceAfter=5,
    )
    s_h2 = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=10.5, leading=14, textColor=RL_TEAL, spaceBefore=6, spaceAfter=4,
    )
    s_body = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"], fontSize=9.2, leading=13.2,
        textColor=RL_TEXT, spaceAfter=5,
    )
    s_cell = ParagraphStyle(
        "CellCustom", parent=styles["Normal"], fontSize=7.8, leading=10.2, textColor=RL_TEXT,
    )
    s_cell_bold = ParagraphStyle(
        "CellBoldCustom", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=7.8, leading=10.2, textColor=RL_NAVY,
    )

    def P(text, style=s_body):
        return Paragraph(str(text), style)

    def PC(text, bold=False):
        return Paragraph(str(text), s_cell_bold if bold else s_cell)

    story = []

    # Portada ejecutiva completa (sin desbordes y sin vacíos excesivos)
    story.append(Spacer(1, 0.45 * cm))
    story.append(P("PROYECTO INTEGRADOR DE DATA SCIENCE — TRABAJO FINAL (TF1)", s_subtitle))
    story.append(P("Sistema Predictivo de Fuga de Clientes con Segmentación de Valor y Explicabilidad SHAP", s_title))
    story.append(P("Evolución integral desde el Trabajo Parcial (TP1): Stacking Heterogéneo, Optimización OOF, K-Means + PCA 2D y Despliegue en Streamlit", s_h2))
    story.append(HRFlowable(width="100%", thickness=1.5, color=RL_TEAL, spaceBefore=4, spaceAfter=10))

    meta_rows = [
        [PC("Campo", bold=True), PC("Detalle del Entregable", bold=True)],
        [PC("Curso y Ciclo", bold=True), PC("Data Mining Tools – CC209 (Ciclo 2026-20)")],
        [PC("Docente", bold=True), PC("Carlos Fernando Montoya Cubas")],
        [PC("Integrantes", bold=True), PC("Joaquin Basas Requena, Fabian Marcelo Rojas Cuadros, Cielo Luwidka Chavez Merino, Rodrigo Alonso Gamero Vera")],
        [PC("Dataset y Licencia", bold=True), PC("IBM Telco Customer Churn (7,043 × 21) — IBM Sample Data Sets / Kaggle (uso académico y demostrativo)")],
        [PC("Partición Anti-Leakage", bold=True), PC("Train + Val (85% = 5,986 filas) para CV 5/10-fold, Optuna, K-Means y umbral OOF; Test Holdout (15% = 1,057) bloqueado hasta evaluación única")],
        [PC("Solución Ganadora TF1", bold=True), PC("Stacking Heterogéneo (LR + LightGBM + XGBoost) con umbral operativo tau*=0.20 + K-Means (k=3) + SHAP + Streamlit")],
    ]
    story.append(_rl_table(meta_rows, col_widths=[4.1 * cm, 13.3 * cm], font_size=8.2))
    story.append(Spacer(1, 0.45 * cm))

    # Caja Resumen Ejecutivo + Tabla KPI comparativa TP1 vs TF1 en Portada
    exec_box = Table(
        [[P(
            "<b>Resumen Ejecutivo:</b> Frente al Trabajo Parcial (TP1), donde Random Forest con umbral fijo 0.50 "
            "alcanzó PR-AUC = 0.6698, Recall = 70.46% (sin cumplir la meta interna >= 75%) y utilidad simulada de +$20,500, "
            "la solución integrada del TF1 eleva el desempeño en Test Holdout (n = 1,057) a <b>PR-AUC = 0.6719</b>, "
            "<b>ROC-AUC = 0.8443</b>, <b>Recall = 81.14%</b> (+10.68 pp), <b>Value-Weighted Recall = 84.12%</b> y "
            "<b>utilidad económica neta simulada = +$41,600</b> (2.03× TP1), manteniéndose dominante en todos los escenarios de sensibilidad.",
            s_body,
        )]],
        colWidths=[17.4 * cm],
    )
    exec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), RL_LIGHT),
        ("LINEBEFORE", (0, 0), (0, -1), 3.5, RL_TEAL),
        ("BOX", (0, 0), (-1, -1), 0.5, RL_BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(exec_box)
    story.append(Spacer(1, 0.45 * cm))

    story.append(P("Indicadores Clave de Éxito en Test Holdout (n = 1,057)", s_h2))
    kpi_cover_rows = [
        ["Criterio del Equipo", "Meta", "TP1 (RF 0.50)", "TF1 (Stacking τ*=0.20)", "Mejora / Estado"],
        [PC("Discriminación (PR-AUC)", bold=True), "PR-AUC > 0.60", "0.6698", "0.6719", "+0.0021 · Cumplido"],
        [PC("Cobertura de Fuga (Recall)", bold=True), "Recall >= 75%", "70.46% (Brecha)", "81.14% (228/281)", "+10.68 pp · Cumplido"],
        [PC("Rescate de Ingresos (VW-Recall)", bold=True), "Maximizar $", "74.11%", "84.12%", "+10.01 pp · Cumplido"],
        [PC("Utilidad Económica Neta", bold=True), "> $0", "+$20,500", "+$41,600", "2.03× TP1 · Cumplido"],
    ]
    story.append(_rl_table(kpi_cover_rows, col_widths=[4.6 * cm, 2.5 * cm, 3.0 * cm, 3.7 * cm, 3.6 * cm], font_size=8.2))
    story.append(PageBreak())

    # 1. Evolución TP1 -> TF1
    story.append(P("1. Evolución Metodológica y Técnica (TP1 → TF1)", s_h1))
    evo_rows = [
        ["Elemento", "TP1 (Semana 7)", "TF1 (Semana 15)", "Motivo técnico del cambio"],
        [PC("Preparación y Contratos", bold=True), PC("ColumnTransformer básico"), PC("TelcoFeatureEngineer + ColumnTransformer + Pydantic v2 + pytest"), PC("Evitar errores de esquema en producción y exponer nombres SHAP")],
        [PC("Variables", bold=True), PC("19 atributos crudos"), PC("+8 variables de dominio sin leakage"), PC("Capturar interacciones Fibra/Soporte, BillingRatio y tramos de tenure")],
        [PC("Validación", bold=True), PC("Split único 70/15/15"), PC("StratifiedKFold 5/10 folds en Train+Val; Test intacto"), PC("Medir dispersión (μ ± σ) y significancia con Wilcoxon")],
        [PC("Modelamiento", bold=True), PC("LR y RF manuales"), PC("LR, RF, LightGBM, XGBoost (Optuna) + Stacking"), PC("Explotar Gradient Boosting y ensamble heterogéneo")],
        [PC("Umbral y Calibración", bold=True), PC("Fijo en 0.50 (Recall 70.5%)"), PC("Auditoría OOF + tau*=0.20 + dinámicos por cluster"), PC("Superar meta Recall >= 75% evitando campañas masivas (0.05)")],
        [PC("Técnica Adicional", bold=True), PC("Ninguna"), PC("K-Means (k=3) vs GMM/Ward + PCA 2D (96.17% var.)"), PC("Cruzar probabilidad de fuga con perfiles de valor (Matriz 2×2)")],
        [PC("Interpretabilidad y Uso", bold=True), PC("EDA global / scripts CLI"), PC("SHAP global/local + Error Analysis + App Streamlit"), PC("Explicar cada predicción al equipo comercial fuera del notebook")],
    ]
    story.append(_rl_table(evo_rows, col_widths=[3.2 * cm, 3.5 * cm, 5.4 * cm, 5.3 * cm], font_size=7.8))

    # 2. Matriz de herramientas
    story.append(Spacer(1, 0.25 * cm))
    story.append(P("2. Matriz de Decisiones de Herramientas", s_h1))
    tools_rows = [
        ["Necesidad", "Herramienta elegida", "Alternativa considerada", "Justificación técnica"],
        [PC("EDA", bold=True), PC("Pandas + Matplotlib/Seaborn"), PC("Profiling automático"), PC("Permite análisis guiado por hipótesis e interpretación directa")],
        [PC("Preparación", bold=True), PC("Pipeline + ColumnTransformer + Pydantic"), PC("get_dummies manual"), PC("Garantiza cero leakage en CV/inferencia y valida tipos/rangos")],
        [PC("Modelamiento", bold=True), PC("Stacking (LR + LGBM + XGB) + RF"), PC("Modelo lineal único"), PC("Mayor PR-AUC (0.6732) y ROC-AUC (0.8515) en CV 10-fold")],
        [PC("Experimentación", bold=True), PC("Optuna + StratifiedKFold + MLflow"), PC("GridSearch / split único"), PC("Búsqueda bayesiana eficiente y trazabilidad portable a CSV")],
        [PC("Clustering / Reducción", bold=True), PC("K-Means (k=3) + PCA 2D"), PC("GMM / Ward / cuantiles"), PC("Mayor Silhouette en k accionable (0.4394) y soporte .predict()")],
        [PC("Interpretabilidad", bold=True), PC("SHAP PermutationExplainer"), PC("Importancia Gini"), PC("Atribución aditiva global y local agnóstica al Stacking")],
        [PC("Despliegue y Pruebas", bold=True), PC("Streamlit + Plotly + pytest"), PC("API aislada sin UI"), PC("Demo ejecutiva en 3 pestañas verificada con AppTest y pytest")],
    ]
    story.append(_rl_table(tools_rows, col_widths=[2.9 * cm, 4.1 * cm, 3.7 * cm, 6.7 * cm], font_size=7.8))
    story.append(PageBreak())

    # 3. Experimentación CV y Wilcoxon (todo junto en página 3 sin filas huérfanas)
    story.append(P("3. Experimentación Sistemática (Solo Train + Val, n = 5,986)", s_h1))
    story.append(
        P(
            "En el estudio de ablación (CV 5-fold), <i>TelcoFeatureEngineer</i> elevó el PR-AUC de Regresión Logística de 0.6566 a "
            "0.6602 y redujo a la mitad la desviación estándar de LightGBM (0.0164 → 0.0088). Tras optimizar cada familia con Optuna (25 trials), "
            "se evaluaron 7 alternativas sobre los mismos 10 folds estratificados:",
            s_body,
        )
    )
    cv_rows = [["Modelo (CV 10-Fold)", "PR-AUC (μ ± σ)", "ROC-AUC", "Brier Score", "Recall (0.50)"]]
    for _, r in data["cv10"].iterrows():
        cv_rows.append([
            PC(r["Modelo"]),
            f"{r['PR-AUC_Mean']:.4f} ± {r['PR-AUC_Std']:.4f}",
            f"{r['ROC-AUC_Mean']:.4f}",
            f"{r['Brier Score_Mean']:.4f}",
            f"{r['Recall (Clase 1)_Mean']:.4f}",
        ])
    story.append(KeepTogether([
        _rl_table(cv_rows, col_widths=[6.6 * cm, 3.4 * cm, 2.3 * cm, 2.5 * cm, 2.6 * cm], font_size=7.9, highlight_row=1),
        Spacer(1, 0.3 * cm),
        _rl_image(FIGURES_TF1_DIR / "cv_comparacion_modelos_tf1.png", max_w_cm=17.2, max_h_cm=6.8),
        Spacer(1, 0.25 * cm),
        P(
            "<b>Prueba de Wilcoxon pareada (α = 0.05):</b> Stacking Heterogéneo supera de forma estadísticamente significativa a "
            "Random Forest (p = 0.00195) y Regresión Logística (p = 0.02734), mientras mantiene empate estadístico frente a "
            "XGBoost (p = 0.6953) y LightGBM (p = 0.3223), liderando simultáneamente PR-AUC (0.6732) y ROC-AUC (0.8515).",
            s_body,
        ),
    ]))
    story.append(PageBreak())

    # 4. Clustering y PCA
    story.append(P("4. Segmentación de Valor (K-Means + PCA 2D)", s_h1))
    story.append(
        P(
            "Se compararon K-Means, GMM y Jerárquico (Ward) para k ∈ {2..6} sobre <i>tenure</i>, <i>MonthlyCharges</i>, "
            "<i>TotalCharges</i> y <i>TotalServicesSubscribed</i>. K-Means (k=3) obtuvo el mayor Silhouette (0.4394) en el rango accionable "
            "(k ∈ {3,4}) y proyección PCA 2D con 96.17% de varianza explicada. Los segmentos representan <b>perfiles/proxies de valor</b> "
            "(no CLV/RFM transaccional real):",
            s_body,
        )
    )
    prof_rows = [["Cluster", "Clientes (%)", "Tenure", "Cargo Mes ($)", "Servicios", "% Mes-a-Mes", "Churn Obs."]]
    for _, r in data["profiles"].iterrows():
        prof_rows.append([
            PC(f"C{int(r['Cluster_ID'])}: {r['Cluster_Label']}"),
            f"{int(r['Clientes'])} ({r['Pct_Cartera']:.1%})",
            f"{r['Tenure_Medio']:.1f} m",
            f"${r['MonthlyCharges_Medio']:.2f}",
            f"{r['Servicios_Medios']:.2f}",
            f"{r['Pct_Mes_a_Mes']:.1%}",
            f"{r['Tasa_Churn_Observada']:.1%}",
        ])
    story.append(_rl_table(prof_rows, col_widths=[4.6 * cm, 2.5 * cm, 1.8 * cm, 2.3 * cm, 1.9 * cm, 2.2 * cm, 2.1 * cm], font_size=7.9))
    story.append(Spacer(1, 0.25 * cm))
    story.append(_rl_image(FIGURES_TF1_DIR / "clustering_pca_2d.png", max_w_cm=17.0, max_h_cm=6.8))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        P(
            "<b>Criterio operativo (Matriz 2×2):</b> El segmento <i>C1 Valor Medio</i> (31.5% de la cartera) concentra una tasa de fuga "
            "del <b>50.1%</b> y antigüedad media de 9.1 meses, mientras <i>C2 Alto Valor</i> (42.7%) protege $86.53/mes por cliente con prioridad VIP P1.",
            s_body,
        )
    )
    story.append(PageBreak())

    # 5. Calibración, Umbrales y Evaluación Única en Test + Sensibilidad (balanceado en página 5)
    story.append(P("5. Calibración OOF, Umbrales y Evaluación Final en Test (n = 1,057)", s_h1))
    story.append(
        P(
            "El Stacking sin post-calibración logró el menor Brier Score OOF (0.13331 vs 0.13346 Platt y 0.13357 Isotónica). "
            "Al analizar el umbral en OOF, el óptimo Bayesiano irrestricto bajo la relación 500:50 cae en τ = 0.05 "
            "(contactaría al 75.7% de la cartera con Precision 34.5%). Imponiendo la restricción operativa Recall >= 75% y Precision >= 50%, "
            "se seleccionó <b>τ* global = 0.20</b> y umbrales dinámicos por cluster (C0=0.30, C1=0.22, C2=0.21).",
            s_body,
        )
    )
    test_rows = [["Modelo en Test Holdout", "PR-AUC", "ROC-AUC", "Recall", "VW-Recall ($)", "Precision", "Utilidad ($)"]]
    for _, r in data["test"].iterrows():
        test_rows.append([
            PC(r["Modelo"]),
            f"{r['PR-AUC']:.4f}",
            f"{r['ROC-AUC']:.4f}",
            f"{r['Recall (Clase 1)']:.4f}",
            f"{r['Value-Weighted Recall']:.4f}",
            f"{r['Precision (Clase 1)']:.4f}",
            _fmt_usd(r["Valor Económico Neto ($)"]),
        ])
    story.append(_rl_table(test_rows, col_widths=[6.4 * cm, 1.6 * cm, 1.7 * cm, 1.6 * cm, 2.1 * cm, 1.8 * cm, 2.2 * cm], font_size=7.6, highlight_row=5))
    story.append(Spacer(1, 0.25 * cm))
    story.append(_rl_image(FIGURES_TF1_DIR / "sensibilidad_economica.png", max_w_cm=16.8, max_h_cm=6.8))
    story.append(Spacer(1, 0.25 * cm))

    sens_pivot = data["sens"].pivot(index="Modelo", columns="Escenario_Key", values="Valor Económico Neto ($)")
    sens_rows = [["Modelo / Política", "Escenario Base", "Pesimista (30% efect.)", "Agresivo (FP = $100)"]]
    for model_name in ["Baseline Trivial (Dummy)", "Baseline Heurístico", "TP1: Random Forest (0.50)", "TF1 Umbral Global (0.20)", "TF1 Umbrales Dinámicos"]:
        if model_name in sens_pivot.index:
            row_vals = sens_pivot.loc[model_name]
            sens_rows.append([
                PC(model_name),
                _fmt_usd(row_vals["base"]),
                _fmt_usd(row_vals["pesimista_30pct"]),
                _fmt_usd(row_vals["agresivo_fp100"]),
            ])
    story.append(_rl_table(sens_rows, col_widths=[6.2 * cm, 3.6 * cm, 3.8 * cm, 3.8 * cm], font_size=7.8, highlight_row=4))
    story.append(PageBreak())

    # 6. SHAP, Análisis de Errores y Conclusiones (cabe limpio en página 6 sin página 7 huérfana)
    story.append(P("6. Interpretabilidad SHAP y Auditoría de Errores", s_h1))
    story.append(
        P(
            "Los principales factores en SHAP (muestra estratificada n = 200; mide atribución en el modelo, no causalidad) son: "
            "<i>tenure</i> (0.0753), <i>ContractRiskTier</i> (0.0656), <i>InternetService_Fiber optic</i> (0.0379), "
            "<i>OnlineSecurity_No</i> (0.0306), <i>PaymentMethod_Electronic check</i> (0.0219) y <i>HighRisk_Fiber_No_Support</i> (0.0149).",
            s_body,
        )
    )
    story.append(_rl_image(FIGURES_TF1_DIR / "shap_global_beeswarm.png", max_w_cm=13.8, max_h_cm=5.7))
    story.append(Spacer(1, 0.15 * cm))
    story.append(_rl_image(FIGURES_TF1_DIR / "error_analysis_segmentos.png", max_w_cm=15.0, max_h_cm=6.8))
    story.append(
        P(
            "<b>Auditoría de errores en Test (τ* = 0.20):</b> Se registraron <b>53 Falsos Negativos</b> y <b>234 Falsos Positivos</b>. "
            "En segmentos vulnerables el Recall supera el 90% (<i>Month-to-month</i>: 90.9%, <i>Fiber optic</i>: 91.3%, "
            "<i>Cluster Valor Medio</i>: 94.1%). En contraste, el 58.5% de los FN corresponde a contratos de 1 o 2 años "
            "(antigüedad media de 31.0 meses), donde eventos externos no medidos en el corte transversal explicarían la baja.",
            s_body,
        )
    )

    story.append(P("7. Conclusiones, Limitaciones y Trabajo Futuro", s_h1))
    conclusions = [
        ["Dimensión", "Síntesis Rigurosa"],
        [PC("¿Qué puede concluirse?", bold=True), PC("El flujo integrado TF1 supera al TP1 y baselines en discriminación (PR-AUC 0.6719), cobertura (81.1%), rescate de ingresos (84.1%) y utilidad simulada (+$41,600) bajo los tres escenarios evaluados.")],
        [PC("¿Qué NO puede concluirse?", bold=True), PC("No se demuestran relaciones causales ni ganancias contables reales auditadas; los segmentos son proxies descriptivos y no CLV/RFM transaccional completo.")],
        [PC("Limitaciones principales", bold=True), PC("Dataset transversal sin consumo longitudinal, tickets de soporte ni distinción de churn voluntario/involuntario; menor sensibilidad del modelo en contratos de 1–2 años.")],
        [PC("Riesgos fuera de contexto", bold=True), PC("Covariate shift y pérdida de validez del umbral τ*=0.20 al aplicar el modelo en otra operadora sin recalibrar ni monitorear deriva temporal.")],
        [PC("Trabajo futuro razonable", bold=True), PC("Incorporar variables longitudinales y análisis de supervivencia, validar mediante experimento A/B (uplift modeling) y automatizar monitoreo de drift.")],
    ]
    story.append(_rl_table(conclusions, col_widths=[4.2 * cm, 13.2 * cm], font_size=7.8))

    doc.build(story, onFirstPage=_pdf_on_first_page, onLaterPages=_pdf_on_later_pages)


# =============================================================================
# HELPERS DE DISEÑO MODERNO PARA PPTX (13 DIAPOSITIVAS 16:9)
# =============================================================================

def _disable_shadow(shape):
    shape.shadow.inherit = False
    return shape


def _add_rect(slide, left, top, width, height, fill_rgb, border_rgb=None, border_pt=1.0, rounded=False, radius=0.04):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, left, top, width, height)
    _disable_shadow(shp)
    if rounded:
        shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if border_rgb is not None:
        shp.line.color.rgb = border_rgb
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def _add_pill(slide, left, top, width, height, text, fill_rgb, text_rgb=WHITE, font_size=9.0, bold=True):
    pill = _add_rect(slide, left, top, width, height, fill_rgb, rounded=True, radius=0.45)
    tf = pill.text_frame
    tf.word_wrap = False
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_NAME
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = text_rgb
    return pill


def _set_canvas_bg(slide, prs, color=SLATE_BG):
    _add_rect(slide, 0, 0, prs.slide_width, prs.slide_height, color)


def _add_header(slide, prs, title_text: str, subtitle_text: str, slide_num: int, section_tag: str):
    _set_canvas_bg(slide, prs, SLATE_BG)

    # Franja superior Navy + acento geométrico derecho + línea Teal
    _add_rect(slide, 0, 0, prs.slide_width, Inches(0.92), NAVY)
    _add_rect(slide, Inches(10.55), 0, Inches(2.783), Inches(0.92), NAVY_MID)
    _add_rect(slide, 0, Inches(0.92), prs.slide_width, Inches(0.045), TEAL)

    # Título y subtítulo a la izquierda
    tb = slide.shapes.add_textbox(Inches(0.48), Inches(0.10), Inches(9.9), Inches(0.76))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p = tf.paragraphs[0]
    r1 = p.add_run()
    r1.text = title_text
    r1.font.name = FONT_NAME
    r1.font.size = Pt(20)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(2)
    r2 = p2.add_run()
    r2.text = subtitle_text
    r2.font.name = FONT_NAME
    r2.font.size = Pt(11)
    r2.font.color.rgb = RGBColor(199, 219, 240)

    # Badge de bloque en el extremo derecho del header
    _add_pill(
        slide,
        Inches(10.75),
        Inches(0.28),
        Inches(2.15),
        Inches(0.36),
        section_tag,
        TEAL,
        WHITE,
        font_size=8.8,
    )

    # Footer limpio con divisor y número de slide
    _add_rect(slide, Inches(0.48), Inches(7.06), Inches(12.373), Inches(0.015), CARD_BORDER)
    ft = slide.shapes.add_textbox(Inches(0.48), Inches(7.11), Inches(10.8), Inches(0.28))
    tf_ft = ft.text_frame
    tf_ft.margin_left = tf_ft.margin_top = tf_ft.margin_bottom = 0
    fp = tf_ft.paragraphs[0]
    fr = fp.add_run()
    fr.text = "UPC · Data Mining Tools (CC209)  |  Trabajo Final (TF1) — Sistema Predictivo de Fuga de Clientes"
    fr.font.name = FONT_NAME
    fr.font.size = Pt(9)
    fr.font.color.rgb = MUTED

    _add_pill(
        slide,
        Inches(11.95),
        Inches(7.11),
        Inches(0.90),
        Inches(0.27),
        f"{slide_num:02d} / 13",
        NAVY,
        WHITE,
        font_size=8.5,
    )


def _add_card(
    slide,
    left,
    top,
    width,
    height,
    title: str | None = None,
    accent_color=TEAL,
    accent_side: str = "top",
    fill_color=WHITE,
    border_color=CARD_BORDER,
    title_size: int = 12,
):
    card = _add_rect(slide, left, top, width, height, fill_color, border_rgb=border_color, border_pt=0.9, rounded=True, radius=0.03)
    if accent_color is not None:
        if accent_side == "left":
            _add_rect(slide, left, top + Inches(0.06), Inches(0.07), height - Inches(0.12), accent_color)
        elif accent_side == "top":
            _add_rect(slide, left + Inches(0.06), top, width - Inches(0.12), Inches(0.06), accent_color)

    if title:
        pad_x = Inches(0.20) if accent_side == "left" else Inches(0.18)
        tb = slide.shapes.add_textbox(left + pad_x, top + Inches(0.11), width - pad_x - Inches(0.16), Inches(0.32))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.name = FONT_NAME
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = NAVY
    return card


def _add_bullets(
    slide,
    left,
    top,
    width,
    height,
    items: list[tuple[str, str]],
    font_size: int = 11,
    space_after: int = 5,
    lead_color=NAVY,
    body_color=DARK_TEXT,
    bullet_char: str = "▸ ",
):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.12
        if lead:
            r1 = p.add_run()
            r1.text = f"{bullet_char}{lead}: "
            r1.font.name = FONT_NAME
            r1.font.bold = True
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = lead_color
        else:
            r0 = p.add_run()
            r0.text = bullet_char
            r0.font.name = FONT_NAME
            r0.font.bold = True
            r0.font.size = Pt(font_size)
            r0.font.color.rgb = TEAL
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_NAME
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = body_color


def _add_body_text(slide, left, top, width, height, text: str, font_size: int = 11, color=DARK_TEXT, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.15
    r = p.add_run()
    r.text = text
    r.font.name = FONT_NAME
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color
    return box


def _add_pptx_table(
    slide,
    left,
    top,
    width,
    height,
    rows: list[list[str]],
    col_widths=None,
    font_size: int = 10,
    highlight_row: int | None = None,
    bold_col0: bool = True,
):
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = cw

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()

            is_header = r_idx == 0
            is_hl = highlight_row is not None and r_idx == highlight_row
            if is_header:
                cell.fill.fore_color.rgb = NAVY
            elif is_hl:
                cell.fill.fore_color.rgb = TEAL_LIGHT
            elif r_idx % 2 == 1:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = ROW_ALT

            p = cell.text_frame.paragraphs[0]
            p.text = ""
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.bold = is_header or is_hl or (bold_col0 and c_idx == 0)
            if is_header:
                r.font.color.rgb = WHITE
            elif is_hl:
                r.font.color.rgb = TEAL_DARK if c_idx > 0 else NAVY
            else:
                r.font.color.rgb = NAVY if (bold_col0 and c_idx == 0) else DARK_TEXT
    return shape


def _add_image_card(
    slide,
    left,
    top,
    width,
    height,
    img_path: Path,
    title: str | None = None,
    caption: str | None = None,
    accent_color=NAVY,
):
    _add_card(slide, left, top, width, height, title=title, accent_color=accent_color, accent_side="top", title_size=11)
    top_pad = Inches(0.42) if title else Inches(0.12)
    bot_pad = Inches(0.32) if caption else Inches(0.10)
    avail_w = width - Inches(0.24)
    avail_h = height - top_pad - bot_pad
    w_emu, h_emu = _fit_image_dims(img_path, avail_w, avail_h)
    img_left = left + (width - w_emu) / 2
    img_top = top + top_pad + (avail_h - h_emu) / 2
    slide.shapes.add_picture(str(img_path), int(img_left), int(img_top), width=int(w_emu), height=int(h_emu))
    if caption:
        _add_body_text(
            slide,
            left + Inches(0.14),
            top + height - Inches(0.29),
            width - Inches(0.28),
            Inches(0.24),
            caption,
            font_size=8.8,
            color=MUTED,
            align=PP_ALIGN.CENTER,
        )


def _add_kpi_tile(
    slide,
    left,
    top,
    width,
    height,
    label: str,
    value: str,
    delta: str,
    accent_color=TEAL,
    badge_bg=TEAL_LIGHT,
    badge_fg=TEAL_DARK,
):
    _add_card(slide, left, top, width, height, accent_color=accent_color, accent_side="top")
    _add_body_text(slide, left + Inches(0.14), top + Inches(0.16), width - Inches(0.28), Inches(0.26), label, font_size=10, color=MUTED, bold=True, align=PP_ALIGN.CENTER)

    val_box = slide.shapes.add_textbox(left + Inches(0.10), top + Inches(0.46), width - Inches(0.20), Inches(0.66))
    tf = val_box.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = value
    r.font.name = FONT_NAME
    r.font.size = Pt(27)
    r.font.bold = True
    r.font.color.rgb = NAVY

    _add_pill(
        slide,
        left + Inches(0.24),
        top + height - Inches(0.44),
        width - Inches(0.48),
        Inches(0.30),
        delta,
        badge_bg,
        badge_fg,
        font_size=9.2,
    )


# =============================================================================
# CONSTRUCCIÓN DE LAS 13 DIAPOSITIVAS EJECUTIVAS
# =============================================================================

def build_pptx(data: dict, out_path: Path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # -------------------------------------------------------------------------
    # SLIDE 1: PORTADA HERO CON PANEL DE IMPACTO
    # -------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _set_canvas_bg(s1, prs, NAVY)
    _add_rect(s1, Inches(8.45), 0, Inches(4.883), prs.slide_height, NAVY_MID)
    _add_rect(s1, Inches(8.40), 0, Inches(0.06), prs.slide_height, TEAL)

    _add_pill(s1, Inches(0.75), Inches(0.85), Inches(4.85), Inches(0.36), "UPC  |  DATA MINING TOOLS (CC209)", TEAL, WHITE, font_size=9.8)

    tb1 = s1.shapes.add_textbox(Inches(0.75), Inches(1.48), Inches(7.30), Inches(2.45))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    tf1.margin_left = tf1.margin_right = tf1.margin_top = tf1.margin_bottom = 0
    p_title = tf1.paragraphs[0]
    p_title.line_spacing = 1.12
    rt = p_title.add_run()
    rt.text = "Sistema Predictivo de Fuga de Clientes con Segmentación de Valor y Explicabilidad SHAP"
    rt.font.name = FONT_NAME
    rt.font.size = Pt(30)
    rt.font.bold = True
    rt.font.color.rgb = WHITE

    _add_rect(s1, Inches(0.75), Inches(4.06), Inches(1.45), Inches(0.07), TEAL)

    _add_body_text(
        s1, Inches(0.75), Inches(4.30), Inches(7.25), Inches(0.85),
        "Trabajo Final (TF1 — Semana 15)  ·  Evolución Integral desde el Trabajo Parcial (TP1)\n"
        "Dataset IBM Telco Customer Churn (7,043 clientes) · Stacking + K-Means + Streamlit",
        font_size=13.5, color=RGBColor(208, 224, 242),
    )

    # Caja inferior de autores y docente
    _add_rect(s1, Inches(0.75), Inches(5.38), Inches(7.25), Inches(1.42), RGBColor(19, 50, 88), border_rgb=RGBColor(45, 90, 140), border_pt=0.8, rounded=True, radius=0.05)
    _add_body_text(
        s1, Inches(0.95), Inches(5.52), Inches(6.85), Inches(1.15),
        "Integrantes: Joaquin Basas Requena · Fabian Marcelo Rojas Cuadros\n"
        "                    Cielo Luwidka Chavez Merino · Rodrigo Alonso Gamero Vera\n"
        "Docente: Carlos Fernando Montoya Cubas   |   Ciclo 2026-20",
        font_size=11.5, color=RGBColor(225, 236, 248),
    )

    # Panel derecho: 4 KPIs Hero en Test Holdout
    _add_body_text(
        s1, Inches(8.85), Inches(0.88), Inches(3.95), Inches(0.32),
        "IMPACTO VERIFICADO EN TEST (n = 1,057)",
        font_size=10, color=RGBColor(135, 228, 220), bold=True,
    )
    hero_stats = [
        ("PR-AUC Test Holdout", "0.6719", "Supera Dummy (0.266) y TP1 (0.6698)"),
        ("Recall de Fugas (τ* = 0.20)", "81.14%", "+10.68 pp vs TP1 (228 / 281 fugas)"),
        ("Value-Weighted Recall", "84.12%", "Rescate de ingresos mensuales en riesgo"),
        ("Utilidad Neta Simulada", "+$41,600", "2.03× frente al TP1 (+$20,500)"),
    ]
    for idx, (lbl, val, sub) in enumerate(hero_stats):
        cy = Inches(1.38 + idx * 1.38)
        _add_rect(s1, Inches(8.85), cy, Inches(3.85), Inches(1.18), RGBColor(16, 44, 80), border_rgb=RGBColor(46, 98, 152), border_pt=0.9, rounded=True, radius=0.05)
        _add_rect(s1, Inches(8.85), cy + Inches(0.12), Inches(0.07), Inches(0.94), TEAL)
        _add_body_text(s1, Inches(9.05), cy + Inches(0.10), Inches(3.50), Inches(0.24), lbl, font_size=9.5, color=RGBColor(175, 205, 232), bold=True)
        _add_body_text(s1, Inches(9.05), cy + Inches(0.34), Inches(3.50), Inches(0.46), val, font_size=22, color=WHITE, bold=True)
        _add_body_text(s1, Inches(9.05), cy + Inches(0.84), Inches(3.50), Inches(0.24), sub, font_size=9, color=RGBColor(135, 228, 220))

    # -------------------------------------------------------------------------
    # SLIDE 2: PROBLEMA DE NEGOCIO Y BRECHAS DEL TP1
    # -------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, prs, "1. Problema de Negocio y Punto de Partida (TP1)", "De un modelo preliminar en umbral 0.50 a una solución operativa rentable", 2, "BLOQUE 1 · CONTEXTO")

    # Columna izquierda: 3 tarjetas estructuradas con borde izquierdo
    _add_card(s2, Inches(0.48), Inches(1.15), Inches(6.05), Inches(1.70), "Contexto y Unidad de Análisis", accent_color=BLUE, accent_side="left", title_size=12.5)
    _add_bullets(s2, Inches(0.72), Inches(1.56), Inches(5.65), Inches(1.18), [
        ("Deserción en cartera", "26.54% de churn sobre 7,043 clientes (IBM Telco Customer Churn)."),
        ("Objetivo operativo", "Identificar contratos en riesgo y cruzarlos con valor para evitar campañas masivas."),
    ], font_size=11, space_after=5)

    _add_card(s2, Inches(0.48), Inches(2.98), Inches(6.05), Inches(1.80), "Logros Base del TP1 (Semana 7)", accent_color=TEAL, accent_side="left", title_size=12.5)
    _add_bullets(s2, Inches(0.72), Inches(3.39), Inches(5.65), Inches(1.28), [
        ("Partición anti-leakage", "Split estratificado 70/15/15 preservando Test intacto (1,057 filas)."),
        ("Desempeño inicial", "Random Forest superó baselines (PR-AUC 0.6698 vs 0.266 Dummy / 0.400 Heurístico) con +$20,500 netos."),
    ], font_size=11, space_after=5)

    _add_card(s2, Inches(0.48), Inches(4.92), Inches(6.05), Inches(2.02), "Brechas Críticas Heredadas que Resuelve el TF1", accent_color=CORAL, accent_side="left", title_size=12.5)
    _add_bullets(s2, Inches(0.72), Inches(5.33), Inches(5.65), Inches(1.50), [
        ("Meta de Recall incumplida", "Test Recall = 70.46% (< 75% requerido) debido al umbral rígido en 0.50."),
        ("Falta de rigor e interpretabilidad", "Sin CV ni Optuna, sin segmentación de valor (Clustering) ni explicabilidad individual SHAP."),
    ], font_size=11, space_after=5, lead_color=CORAL)

    # Columna derecha: Banner + Grid 2x2 KPI + Resumen TP1 vs TF1
    _add_rect(s2, Inches(6.78), Inches(1.15), Inches(6.07), Inches(0.42), NAVY, rounded=True, radius=0.15)
    _add_body_text(s2, Inches(6.92), Inches(1.22), Inches(5.80), Inches(0.28), "SALTO CUANTITATIVO EN TEST HOLDOUT (n = 1,057)", font_size=10.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER)

    _add_kpi_tile(s2, Inches(6.78), Inches(1.70), Inches(2.93), Inches(1.88), "PR-AUC Test (TF1)", "0.6719", "+0.0021 vs TP1 · Meta > 0.60", BLUE, BLUE_BG, BLUE)
    _add_kpi_tile(s2, Inches(9.92), Inches(1.70), Inches(2.93), Inches(1.88), "Recall Test (τ* = 0.20)", "81.14%", "+10.68 pp vs TP1 · Meta >= 75%", GREEN, GREEN_BG, GREEN)
    _add_kpi_tile(s2, Inches(6.78), Inches(3.72), Inches(2.93), Inches(1.88), "Value-Weighted Recall", "84.12%", "+10.01 pp vs TP1 ($ rescatados)", TEAL, TEAL_LIGHT, TEAL_DARK)
    _add_kpi_tile(s2, Inches(9.92), Inches(3.72), Inches(2.93), Inches(1.88), "Utilidad Neta Simulada", "+$41,600", "2.03× TP1 ($20,500)", GREEN, GREEN_BG, GREEN)

    _add_card(s2, Inches(6.78), Inches(5.74), Inches(6.07), Inches(1.20), accent_color=TEAL, accent_side="left", fill_color=TEAL_LIGHT)
    _add_body_text(
        s2, Inches(7.02), Inches(5.86), Inches(5.68), Inches(0.96),
        "Impacto Operativo Directo:\n"
        "• Fugas detectadas: 198 (TP1) → 228 de 281 clientes (+30 clientes retenibles).\n"
        "• De 3 brechas del TP1 se pasa a 4/4 criterios de éxito cumplidos.",
        font_size=10.8, color=NAVY, bold=False,
    )

    # -------------------------------------------------------------------------
    # SLIDE 3: EVOLUCIÓN TP1 -> TF1 Y FLUJO OPERATIVO VISUAL
    # -------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, prs, "2. Evolución TP1 → TF1 y Arquitectura Anti-Leakage", "Test Holdout (1,057 filas) bloqueado desde el día 1 hasta la evaluación final", 3, "BLOQUE 1 · EVOLUCIÓN")

    evo_tbl = [
        ["Dimensión", "TP1 (Semana 7)", "TF1 (Semana 15)", "Beneficio Técnico / Negocio"],
        ["Variables", "19 atributos crudos", "+8 variables de dominio (TelcoFeatureEngineer)", "Captura Fibra sin soporte y tramos de riesgo"],
        ["Validación", "Split único 70/15/15", "StratifiedKFold (5/10 folds) en Train+Val (5,986)", "Reporta μ ± σ y significancia con Wilcoxon"],
        ["Modelamiento", "LR + RF manuales", "LR, RF, LightGBM, XGBoost (Optuna) + Stacking", "Combina calibración lineal + Gradient Boosting"],
        ["Umbral", "Fijo 0.50 (Recall 70.5%)", "Auditoría OOF τ*=0.20 + Dinámicos (0.30/0.22/0.21)", "Supera Recall >= 75% sin campaña masiva"],
        ["Técnica Adicional", "Ninguna", "K-Means (k=3) vs GMM/Ward + PCA 2D (96.17%)", "Cruza riesgo con perfil de valor (Matriz 2×2)"],
        ["Uso y QA", "Scripts CLI en consola", "SHAP + Error Analysis + Streamlit + Pydantic + pytest", "Demo interactiva validada fuera del notebook"],
    ]
    _add_pptx_table(
        s3, Inches(0.48), Inches(1.12), Inches(12.37), Inches(4.02), evo_tbl,
        col_widths=[Inches(1.85), Inches(2.55), Inches(4.45), Inches(3.52)], font_size=10.5, bold_col0=True,
    )

    # Pipeline visual inferior en 5 pasos conectados
    _add_card(s3, Inches(0.48), Inches(5.28), Inches(12.37), Inches(1.67), "Flujo Operativo End-to-End en Producción (Cero Leakage)", accent_color=NAVY, accent_side="top", title_size=11)
    steps = [
        ("1", "Streamlit UI", "3 pestañas: Individual,\nBatch CSV y Simulador", BLUE),
        ("2", "Pydantic v2", "Validación de tipos,\nrangos y coherencia", TEAL),
        ("3", "Feature Eng.", "+8 variables fila-a-fila\n+ ColumnTransformer", BLUE),
        ("4", "Stacking + K-Means", "Inferencia desde\nartefactos .joblib", NAVY),
        ("5", "SHAP + Matriz 2×2", "Explicación <0.3s y\nacción P1/P2/P3", GREEN),
    ]
    start_x = Inches(0.72)
    box_w = Inches(2.14)
    gap_w = Inches(0.29)
    for idx, (num, stitle, sdesc, scolor) in enumerate(steps):
        sx = start_x + idx * (box_w + gap_w)
        sy = Inches(5.74)
        _add_rect(s3, sx, sy, box_w, Inches(1.06), SLATE_BG, border_rgb=scolor, border_pt=1.2, rounded=True, radius=0.08)
        _add_pill(s3, sx + Inches(0.10), sy + Inches(0.10), Inches(0.30), Inches(0.28), num, scolor, WHITE, font_size=9)
        _add_body_text(s3, sx + Inches(0.46), sy + Inches(0.11), box_w - Inches(0.54), Inches(0.28), stitle, font_size=10.2, color=NAVY, bold=True)
        _add_body_text(s3, sx + Inches(0.10), sy + Inches(0.44), box_w - Inches(0.20), Inches(0.56), sdesc, font_size=9.2, color=DARK_TEXT)
        if idx < len(steps) - 1:
            _add_body_text(s3, sx + box_w + Inches(0.02), sy + Inches(0.32), Inches(0.25), Inches(0.36), "➔", font_size=14, color=TEAL, bold=True, align=PP_ALIGN.CENTER)

    # -------------------------------------------------------------------------
    # SLIDE 4: MATRIZ DE DECISIONES DE HERRAMIENTAS
    # -------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, prs, "3. Matriz de Decisiones de Herramientas", "Selección tecnológica justificada frente a alternativas evaluadas", 4, "BLOQUE 1 · STACK")

    # Tira superior de 3 pilares
    pillars = [
        ("Cero Data Leakage", "Fit exclusivo en folds de Train+Val · Test bloqueado", TEAL_LIGHT, TEAL_DARK),
        ("Trazabilidad Completa", "25 trials Optuna/familia + MLflow local + CSVs", BLUE_BG, BLUE),
        ("Calidad Verificada", "Contratos Pydantic v2 + 6/6 pruebas pytest", GREEN_BG, GREEN),
    ]
    for i, (ptitle, psub, pbg, pfg) in enumerate(pillars):
        px = Inches(0.48 + i * 4.19)
        _add_card(s4, px, Inches(1.12), Inches(3.98), Inches(0.68), accent_color=pfg, accent_side="left", fill_color=pbg, border_color=pbg)
        _add_body_text(s4, px + Inches(0.20), Inches(1.19), Inches(3.68), Inches(0.24), ptitle, font_size=10.5, color=pfg, bold=True)
        _add_body_text(s4, px + Inches(0.20), Inches(1.44), Inches(3.68), Inches(0.28), psub, font_size=9.2, color=DARK_TEXT)

    tools_tbl = [
        ["Necesidad", "Herramienta Elegida", "Alternativa Descartada", "Justificación Técnica"],
        ["EDA", "Pandas + Seaborn / Matplotlib", "Profiling automático", "Análisis guiado por hipótesis de negocio e interpretación crítica"],
        ["Preparación / Contratos", "Pipeline + ColumnTransformer + Pydantic v2", "get_dummies manual", "Garantiza cero leakage en CV y valida esquemas antes de inferencia"],
        ["Modelamiento", "Stacking (LR + LGBM + XGB) + RF", "Modelo lineal o árbol único", "Combina calibración lineal y Boosting: líder en PR-AUC (0.6732) y ROC-AUC"],
        ["Experimentación", "Optuna + StratifiedKFold + MLflow", "GridSearch / split único", "Búsqueda bayesiana eficiente con trazabilidad local exportable a CSV"],
        ["Técnica Adicional", "K-Means (k=3) + PCA 2D (96.17%)", "GMM / Ward / cuantiles", "Mayor Silhouette en k accionable (0.4394) y soporte .predict() online"],
        ["Interpretabilidad", "SHAP PermutationExplainer", "Importancia Gini global", "Atribución aditiva global y local (Waterfall) agnóstica al Stacking"],
        ["Despliegue y QA", "Streamlit + Plotly + pytest", "API aislada sin interfaz", "Demo ejecutiva en 3 pestañas verificada automáticamente con AppTest"],
    ]
    _add_pptx_table(
        s4, Inches(0.48), Inches(1.94), Inches(12.37), Inches(4.98), tools_tbl,
        col_widths=[Inches(2.15), Inches(3.55), Inches(2.35), Inches(4.32)], font_size=10.2,
    )

    # -------------------------------------------------------------------------
    # SLIDE 5: EXPERIMENTACIÓN SISTEMÁTICA (OPTUNA, CV 10-FOLD, WILCOXON)
    # -------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, prs, "4. Experimentación Sistemática: Optuna, CV 10-Fold y Wilcoxon", "Evaluación rigurosa exclusivamente sobre Train + Validation (5,986 filas)", 5, "BLOQUE 2 · MODELOS")

    cv_tbl = [["Modelo (CV 10-Fold)", "PR-AUC (μ ± σ)", "ROC-AUC", "Brier"]]
    for _, r in data["cv10"].head(5).iterrows():
        cv_tbl.append([
            r["Modelo"].replace(" (Optuna)", ""),
            f"{r['PR-AUC_Mean']:.4f} ± {r['PR-AUC_Std']:.4f}",
            f"{r['ROC-AUC_Mean']:.4f}",
            f"{r['Brier Score_Mean']:.4f}",
        ])
    _add_pptx_table(
        s5, Inches(0.48), Inches(1.12), Inches(7.15), Inches(2.74), cv_tbl,
        col_widths=[Inches(3.10), Inches(1.75), Inches(1.15), Inches(1.15)], font_size=10.2, highlight_row=1,
    )

    # Top-Right: 2 cards (Ablation FE + Rigor Optuna)
    lr_false = data["ablation"].query("Modelo_Base == 'LogisticRegression' and Feature_Engineering_TF1 == False")["PR_AUC_Media"].iloc[0]
    lr_true = data["ablation"].query("Modelo_Base == 'LogisticRegression' and Feature_Engineering_TF1 == True")["PR_AUC_Media"].iloc[0]
    lgb_std_f = data["ablation"].query("Modelo_Base == 'LightGBM' and Feature_Engineering_TF1 == False")["PR_AUC_Std"].iloc[0]
    lgb_std_t = data["ablation"].query("Modelo_Base == 'LightGBM' and Feature_Engineering_TF1 == True")["PR_AUC_Std"].iloc[0]
    std_red = (1 - lgb_std_t / lgb_std_f) * 100

    _add_card(s5, Inches(7.80), Inches(1.12), Inches(5.05), Inches(1.29), "Ablation Study — TelcoFeatureEngineer (CV 5-Fold)", accent_color=TEAL, accent_side="left", title_size=11)
    _add_body_text(
        s5, Inches(8.02), Inches(1.48), Inches(4.68), Inches(0.84),
        f"• Regresión Logística: PR-AUC sube de {lr_false:.4f} → {lr_true:.4f}.\n"
        f"• LightGBM: desviación estándar baja {std_red:.0f}% ({lgb_std_f:.4f} → {lgb_std_t:.4f}).",
        font_size=10.2,
    )

    _add_card(s5, Inches(7.80), Inches(2.57), Inches(5.05), Inches(1.29), "Selección del Ensamble Stacking (Optuna 25 Trials)", accent_color=BLUE, accent_side="left", title_size=11)
    _add_body_text(
        s5, Inches(8.02), Inches(2.93), Inches(4.68), Inches(0.84),
        "• Combina calibración lineal (LR) + no-linealidad (LGBM + XGB).\n"
        "• Lidera PR-AUC (0.6732) y ROC-AUC (0.8515) con Brier sólido (0.1333).",
        font_size=10.2,
    )

    # Bottom-Left: Imagen amplia respetando proporción 3:1
    _add_image_card(
        s5, Inches(0.48), Inches(4.02), Inches(8.55), Inches(2.93),
        FIGURES_TF1_DIR / "cv_comparacion_modelos_tf1.png",
        title="Distribución en 10 Folds Estratificados (PR-AUC y ROC-AUC)",
        accent_color=NAVY,
    )

    # Bottom-Right: Scorecard Wilcoxon
    _add_card(s5, Inches(9.20), Inches(4.02), Inches(3.65), Inches(2.93), "Test Wilcoxon Pareado (α = 0.05)", accent_color=TEAL, accent_side="top", title_size=11)
    w_rows = [["Stacking vs.", "Δ PR-AUC", "p-valor"]]
    for _, r in data["wilcoxon"].iterrows():
        short_m = r["Modelo_Comparado"].replace(" (Optuna)", "").replace("Regresión Logística", "Reg. Logística")
        sig = "✓" if bool(r["Significativo_alpha_0.05"]) else "="
        w_rows.append([short_m, f"+{r['Delta_PR_AUC_Media']:.4f}", f"{r['Wilcoxon_p_value']:.4f} {sig}"])
    _add_pptx_table(
        s5, Inches(9.35), Inches(4.48), Inches(3.35), Inches(1.75), w_rows,
        col_widths=[Inches(1.35), Inches(0.95), Inches(1.05)], font_size=9.3,
    )
    _add_body_text(
        s5, Inches(9.35), Inches(6.32), Inches(3.35), Inches(0.54),
        "✓ Supera sig. a RF y LR; empate estadístico en cima con XGB/LGBM.",
        font_size=9.0, color=MUTED,
    )

    # -------------------------------------------------------------------------
    # SLIDE 6: CALIBRACIÓN OOF, PARADOJA BAYESIANA Y UMBRALES
    # -------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, prs, "5. Calibración OOF, Paradoja Bayesiana y Umbrales", "Optimización en Out-Of-Fold evitando campañas indiscriminadas", 6, "BLOQUE 2 · UMBRALES")

    _add_image_card(
        s6, Inches(0.48), Inches(1.12), Inches(12.37), Inches(3.88),
        FIGURES_TF1_DIR / "curva_umbral_utilidad.png",
        title="Curva de Utilidad Económica Simulada vs. Trade-off Recall / Value-Weighted Recall / Precision (OOF)",
        accent_color=NAVY,
    )

    cards_s6 = [
        ("1. Calibración OOF", "Brier Score = 0.1333", "Stacking sin post-calibración superó a Platt (0.1335) e Isotónica (0.1336). Probabilidades bien calibradas.", BLUE, WHITE),
        ("2. Paradoja 500:50", "Bayes puro: τ = 0.05", "Maximiza utilidad teórica pero alertaría al 75.7% de la cartera (Precision 34.5%): inviable operativamente.", CORAL, WHITE),
        ("3. Umbral Global τ* = 0.20", "OOF Recall 84.5% | Prec 50.2%", "Óptimo restringido a Recall >= 75% y Precision >= 50%. Utilidad OOF de +$280,100 vs -$71,450 en 0.50.", TEAL, TEAL_LIGHT),
        ("4. Umbrales Dinámicos", "C0: 0.30 · C1: 0.22 · C2: 0.21", "Ajustados por segmento de valor: más exigentes en Bajo Valor y más sensibles en Alto Valor.", GREEN, WHITE),
    ]
    for i, (ctitle, cbadge, cdesc, cacc, cfill) in enumerate(cards_s6):
        cx = Inches(0.48 + i * 3.14)
        _add_card(s6, cx, Inches(5.14), Inches(2.95), Inches(1.81), ctitle, accent_color=cacc, accent_side="top", fill_color=cfill, title_size=11)
        _add_pill(s6, cx + Inches(0.16), Inches(5.53), Inches(2.63), Inches(0.28), cbadge, cacc, WHITE, font_size=8.6)
        _add_body_text(s6, cx + Inches(0.16), Inches(5.89), Inches(2.63), Inches(0.98), cdesc, font_size=9.5, color=DARK_TEXT)

    # -------------------------------------------------------------------------
    # SLIDE 7: EVALUACIÓN ÚNICA EN TEST Y SENSIBILIDAD ECONÓMICA
    # -------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, prs, "6. Evaluación Única en Test (n = 1,057) y Sensibilidad Económica", "Desempeño verificado una sola vez sobre el Holdout y robustez en 3 escenarios", 7, "BLOQUE 2 · TEST")

    t_tbl = [["Modelo en Test Holdout", "PR-AUC", "Recall", "VW-Rec", "Prec.", "Utilidad ($)"]]
    for _, r in data["test"].iterrows():
        name_short = (
            r["Modelo"]
            .replace(" (LR+LGBM+XGB)", "")
            .replace(" (depth=10, umbral 0.50)", " (0.50)")
            .replace("Baseline Trivial (Dummy)", "Baseline Dummy")
            .replace("Baseline Heurístico (Mes-a-Mes & Tenure <= 6)", "Baseline Heurístico")
            .replace("TF1: Stacking Heterogéneo ", "TF1: Stacking ")
        )
        t_tbl.append([
            name_short,
            f"{r['PR-AUC']:.4f}",
            f"{r['Recall (Clase 1)']:.1%}",
            f"{r['Value-Weighted Recall']:.1%}",
            f"{r['Precision (Clase 1)']:.1%}",
            _fmt_usd(r["Valor Económico Neto ($)"]),
        ])
    _add_pptx_table(
        s7, Inches(0.48), Inches(1.12), Inches(8.20), Inches(2.80), t_tbl,
        col_widths=[Inches(3.40), Inches(0.88), Inches(0.85), Inches(0.90), Inches(0.85), Inches(1.32)],
        font_size=9.6, highlight_row=5,
    )

    _add_card(s7, Inches(8.85), Inches(1.12), Inches(4.00), Inches(1.32), "Salto Frente al TP1", accent_color=TEAL, accent_side="left", fill_color=TEAL_LIGHT, title_size=11.5)
    _add_body_text(
        s7, Inches(9.07), Inches(1.48), Inches(3.64), Inches(0.88),
        "• Captura 228 de 281 fugas (+30 clientes vs TP1).\n"
        "• Rescata el 84.1% del ingreso mensual en riesgo (VW-Recall).",
        font_size=10.2, color=NAVY,
    )

    _add_card(s7, Inches(8.85), Inches(2.60), Inches(4.00), Inches(1.32), "Dominancia Económica", accent_color=GREEN, accent_side="left", title_size=11.5)
    _add_body_text(
        s7, Inches(9.07), Inches(2.96), Inches(3.64), Inches(0.88),
        "• +$41,600 netos en escenario base (2.03× TP1).\n"
        "• Umbral fijo 0.50 en Stacking pierde -$22,450 por bajo Recall.",
        font_size=10.2,
    )

    _add_image_card(
        s7, Inches(0.48), Inches(4.06), Inches(6.75), Inches(2.89),
        FIGURES_TF1_DIR / "sensibilidad_economica.png",
        title="Comparativa Gráfica en 3 Escenarios Económicos",
        accent_color=NAVY,
    )

    _add_card(s7, Inches(7.40), Inches(4.06), Inches(5.45), Inches(2.89), "Scorecard de Sensibilidad Financiera (Test)", accent_color=BLUE, accent_side="top", title_size=11)
    sens_piv = data["sens"].pivot(index="Modelo", columns="Escenario_Key", values="Valor Económico Neto ($)")
    sens_tbl = [["Política en Test", "Base", "30% Efect.", "FP = $100"]]
    for m_key, m_lbl in [
        ("Baseline Heurístico", "Heurístico"),
        ("TP1: Random Forest (0.50)", "TP1: RF (0.50)"),
        ("TF1 Umbral Global (0.20)", "TF1 Global (0.20)"),
        ("TF1 Umbrales Dinámicos", "TF1 Dinámicos"),
    ]:
        if m_key in sens_piv.index:
            rv = sens_piv.loc[m_key]
            sens_tbl.append([
                m_lbl,
                _fmt_usd(rv["base"]),
                _fmt_usd(rv["pesimista_30pct"]),
                _fmt_usd(rv["agresivo_fp100"]),
            ])
    _add_pptx_table(
        s7, Inches(7.56), Inches(4.52), Inches(5.13), Inches(1.86), sens_tbl,
        col_widths=[Inches(1.88), Inches(1.05), Inches(1.10), Inches(1.10)], font_size=9.5, highlight_row=3,
    )
    _add_body_text(
        s7, Inches(7.56), Inches(6.46), Inches(5.13), Inches(0.40),
        "En todos los escenarios —aun con 30% de efectividad o doble costo FP— TF1 domina.",
        font_size=9.2, color=MUTED,
    )

    # -------------------------------------------------------------------------
    # SLIDE 8: CLUSTERING K-MEANS + PCA 2D + MATRIZ 2x2
    # -------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, prs, "7. Técnica Adicional: K-Means (k = 3) + PCA 2D", "Perfiles/proxies de valor para priorización comercial (Matriz Riesgo × Valor)", 8, "BLOQUE 3 · CLUSTERING")

    _add_image_card(
        s8, Inches(0.48), Inches(1.12), Inches(7.25), Inches(3.15),
        FIGURES_TF1_DIR / "clustering_pca_2d.png",
        title="Proyección PCA 2D (96.17% Varianza) y Distribución Real de Churn",
        accent_color=NAVY,
    )

    # Tabla de perfiles abajo-izquierda + nota metodológica
    p_tbl = [["Segmento (Proxy Valor)", "% Base", "Tenure", "Cargo Mes", "Churn Obs."]]
    for _, r in data["profiles"].iterrows():
        p_tbl.append([
            f"C{int(r['Cluster_ID'])}: {r['Cluster_Label']}",
            f"{r['Pct_Cartera']:.1%}",
            f"{r['Tenure_Medio']:.1f} m",
            f"${r['MonthlyCharges_Medio']:.2f}",
            f"{r['Tasa_Churn_Observada']:.1%}",
        ])
    _add_pptx_table(
        s8, Inches(0.48), Inches(4.40), Inches(7.25), Inches(1.82), p_tbl,
        col_widths=[Inches(2.75), Inches(1.00), Inches(1.05), Inches(1.25), Inches(1.20)], font_size=9.8,
    )
    _add_card(s8, Inches(0.48), Inches(6.32), Inches(7.25), Inches(0.63), accent_color=AMBER, accent_side="left", fill_color=AMBER_BG, border_color=AMBER_BG)
    _add_body_text(
        s8, Inches(0.70), Inches(6.40), Inches(6.90), Inches(0.48),
        "Rigor metodológico: sin costos/márgenes por cliente, los clusters son perfiles/proxies de valor (no CLV/RFM contable).",
        font_size=9.5, color=DARK_TEXT, bold=True,
    )

    # Columna derecha: Selección del algoritmo + Matriz de Acción 2x2
    _add_card(s8, Inches(7.90), Inches(1.12), Inches(4.95), Inches(1.42), "Comparativa de Algoritmos (k = 3)", accent_color=TEAL, accent_side="top", title_size=11)
    _add_bullets(s8, Inches(8.08), Inches(1.48), Inches(4.60), Inches(0.98), [
        ("Silhouette líder", "K-Means (0.4394) supera a Ward (0.4154) y GMM (0.4006)."),
        ("Uso online", "Soporta .predict() en tiempo real sobre Streamlit."),
    ], font_size=10, space_after=4)

    _add_card(s8, Inches(7.90), Inches(2.68), Inches(4.95), Inches(4.27), "Matriz de Acción Comercial (Riesgo × Valor)", accent_color=NAVY, accent_side="top", title_size=11.5)
    matrix_items = [
        ("P1 CRÍTICA", "C2 Alto Valor · Alto Riesgo", "Llamada ejecutiva VIP, revisión técnica prioritaria y oferta anual ($86.5/mes).", CORAL, CORAL_BG),
        ("P2 ALTA", "C1 Valor Medio · Alto Riesgo", "Foco de fuga (50.1%): bono de soporte técnico o migración contractual.", AMBER, AMBER_BG),
        ("P3 MEDIA", "C0 Bajo Valor · Alto Riesgo", "Retención digital automatizada de bajo costo (SMS / correo / autopay).", TEAL, TEAL_LIGHT),
        ("FIDELIZAR", "Bajo Riesgo (C0 / C1 / C2)", "Cross-selling en C2 consolidado sin descuentos innecesarios.", BLUE, BLUE_BG),
    ]
    for idx, (prio, seg, act, pcol, pbg) in enumerate(matrix_items):
        my = Inches(3.12 + idx * 0.94)
        _add_rect(s8, Inches(8.08), my, Inches(4.59), Inches(0.84), SLATE_BG, border_rgb=CARD_BORDER, border_pt=0.8, rounded=True, radius=0.06)
        _add_pill(s8, Inches(8.18), my + Inches(0.10), Inches(1.18), Inches(0.26), prio, pcol, WHITE, font_size=8.2)
        _add_body_text(s8, Inches(9.44), my + Inches(0.10), Inches(3.15), Inches(0.26), seg, font_size=9.8, color=NAVY, bold=True)
        _add_body_text(s8, Inches(8.18), my + Inches(0.41), Inches(4.40), Inches(0.38), act, font_size=8.9, color=DARK_TEXT)

    # -------------------------------------------------------------------------
    # SLIDE 9: INTERPRETABILIDAD SHAP GLOBAL Y LOCAL
    # -------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, prs, "8. Interpretabilidad Global y Local con SHAP", "Atribución transparente sobre el Stacking (PermutationExplainer · n = 200)", 9, "BLOQUE 3 · SHAP")

    _add_image_card(
        s9, Inches(0.48), Inches(1.12), Inches(4.48), Inches(4.80),
        FIGURES_TF1_DIR / "shap_global_beeswarm.png",
        title="SHAP Global (Beeswarm · Impacto en Churn)",
        accent_color=NAVY,
    )
    _add_image_card(
        s9, Inches(5.10), Inches(1.12), Inches(4.35), Inches(4.80),
        FIGURES_TF1_DIR / "shap_local_tp_critico.png",
        title="SHAP Local (Waterfall TP Crítico · P=0.52)",
        accent_color=TEAL,
    )

    # Panel derecho: Ranking Top 6 |SHAP| con barras proporcionales
    _add_card(s9, Inches(9.60), Inches(1.12), Inches(3.25), Inches(4.80), "Top 6 Drivers (|SHAP| Medio)", accent_color=BLUE, accent_side="top", title_size=11)
    top6 = data["shap_imp"].head(6).copy()
    max_shap = float(top6["Mean_Abs_SHAP"].max())
    short_names = {
        "tenure": "tenure (Antigüedad)",
        "ContractRiskTier": "ContractRiskTier (FE)",
        "InternetService_Fiber optic": "Fibra Óptica",
        "OnlineSecurity_No": "Sin Seguridad Online",
        "PaymentMethod_Electronic check": "Cheque Electrónico",
        "PaperlessBilling_Yes": "Facturación Digital",
        "HighRisk_Fiber_No_Support": "Fibra sin Soporte (FE)",
    }
    for idx, (_, r) in enumerate(top6.iterrows()):
        ry = Inches(1.56 + idx * 0.54)
        vname = short_names.get(r["Variable"], r["Variable"])
        val = float(r["Mean_Abs_SHAP"])
        _add_body_text(s9, Inches(9.76), ry, Inches(2.20), Inches(0.22), vname, font_size=9.3, color=NAVY, bold=True)
        _add_body_text(s9, Inches(11.90), ry, Inches(0.80), Inches(0.22), f"{val:.4f}", font_size=9.2, color=TEAL_DARK, bold=True, align=PP_ALIGN.RIGHT)
        _add_rect(s9, Inches(9.76), ry + Inches(0.25), Inches(2.92), Inches(0.14), SLATE_BG, rounded=True, radius=0.4)
        bar_w = max(Inches(0.25), Inches(2.92 * (val / max_shap)))
        _add_rect(s9, Inches(9.76), ry + Inches(0.25), bar_w, Inches(0.14), TEAL if idx < 2 else BLUE, rounded=True, radius=0.4)

    _add_rect(s9, Inches(9.76), Inches(4.92), Inches(2.93), Inches(0.84), AMBER_BG, rounded=True, radius=0.06)
    _add_body_text(
        s9, Inches(9.88), Inches(5.00), Inches(2.70), Inches(0.70),
        "Advertencia clave:\nSHAP mide atribución en el modelo, NO causalidad directa. Requiere piloto A/B.",
        font_size=9.0, color=DARK_TEXT, bold=True,
    )

    _add_card(s9, Inches(0.48), Inches(6.06), Inches(12.37), Inches(0.89), accent_color=TEAL, accent_side="left", fill_color=TEAL_LIGHT)
    _add_body_text(
        s9, Inches(0.72), Inches(6.18), Inches(11.95), Inches(0.65),
        "Consistencia Global–Local: las variables creadas por ingeniería (ContractRiskTier, HighRisk_Fiber_No_Support) aparecen en el Top 10 global "
        "y explican de forma accionable cada alerta individual en el Waterfall de Streamlit.",
        font_size=10.8, color=NAVY, bold=True,
    )

    # -------------------------------------------------------------------------
    # SLIDE 10: ERROR ANALYSIS EXHAUSTIVO EN TEST
    # -------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, prs, "9. Análisis Exhaustivo de Errores en Test (53 FN / 234 FP)", "Auditoría segmentada separando evidencia observada de hipótesis explicativas", 10, "BLOQUE 3 · ERRORES")

    _add_image_card(
        s10, Inches(0.48), Inches(1.12), Inches(7.35), Inches(5.83),
        FIGURES_TF1_DIR / "error_analysis_segmentos.png",
        title="Desempeño por Contrato, Antigüedad, Servicio de Internet y Cluster",
        caption="Matriz de confusión en Test (τ*=0.20): TP = 228  |  TN = 542  |  FP = 234  |  FN = 53",
        accent_color=NAVY,
    )

    diag_cards = [
        ("Alta Cobertura en Riesgo Crítico", GREEN, "Recall > 90% en segmentos vulnerables: Month-to-month (90.9%), Fibra Óptica (91.3%), 0–6m (91.1%) y Cluster C1 (94.1%)."),
        ("Evidencia en 53 Falsos Negativos", CORAL, "58.5% tienen contratos de 1 o 2 años y antigüedad media de 31.0 meses (Recall 21.2% en One year, 0% en Two year)."),
        ("Hipótesis Explicativa (No Causal)", AMBER, "Estas fugas responderían a eventos no registrados en corte transversal: fallas recientes, tickets o fin de contrato."),
        ("Evidencia en 234 Falsos Positivos", BLUE, "91.5% Month-to-month y 72.6% sin soporte: perfil de riesgo idéntico a desertores reales; útiles para prevención suave."),
    ]
    for idx, (dtitle, dcol, ddesc) in enumerate(diag_cards):
        dy = Inches(1.12 + idx * 1.49)
        _add_card(s10, Inches(8.00), dy, Inches(4.85), Inches(1.36), dtitle, accent_color=dcol, accent_side="left", title_size=11)
        _add_body_text(s10, Inches(8.22), dy + Inches(0.44), Inches(4.48), Inches(0.84), ddesc, font_size=9.9, color=DARK_TEXT)

    # -------------------------------------------------------------------------
    # SLIDE 11: DESPLIEGUE FUNCIONAL EN STREAMLIT (REDISEÑO TOTAL SIN VACÍOS)
    # -------------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, prs, "10. Despliegue Funcional: Aplicación Web en Streamlit", "Demostración interactiva en vivo conectada al pipeline serializado (2.5 min)", 11, "BLOQUE 4 · DEMO")

    tabs = [
        (
            "Pestaña 1 · Diagnóstico Individual",
            "Scoring + SHAP < 0.3s",
            TEAL,
            [
                ("Validación estricta", "Formulario controlado con esquemas Pydantic v2."),
                ("Perfiles rápidos", "3 botones demo (VIP Riesgo, Estándar, Consolidado)."),
                ("Política dual", "Semáforo con umbral Global (0.20) o Dinámico por Cluster."),
                ("Acción y XAI", "Ubicación en Matriz 2×2 y SHAP Waterfall en vivo."),
            ],
        ),
        (
            "Pestaña 2 · Scoring por Lotes",
            "Batch CSV / Offline 50",
            BLUE,
            [
                ("Carga flexible", "Sube CSV propio o usa muestra offline (50 filas Test)."),
                ("Impacto en ingresos", "Calcula dólares mensuales en riesgo por segmento."),
                ("Visualización Plotly", "Distribución interactiva de probabilidad vs cargo."),
                ("Exportable operativo", "Descarga de CSV priorizado P1/P2/P3 para Call Center."),
            ],
        ),
        (
            "Pestaña 3 · Simulador Financiero",
            "ROI en Tiempo Real",
            GREEN,
            [
                ("Palancas ejecutivas", "Sliders de Costo FN, Costo FP y Beneficio TP."),
                ("Sensibilidad en vivo", "Ajuste de % efectividad de campaña (30%–100%)."),
                ("Benchmark directo", "Recalcula utilidad frente a Dummy, Heurístico y TP1."),
                ("Decisión gerencial", "Identifica punto de equilibrio y política óptima."),
            ],
        ),
    ]
    for idx, (ttitle, tbadge, tcol, titems) in enumerate(tabs):
        tx = Inches(0.48 + idx * 4.19)
        _add_card(s11, tx, Inches(1.14), Inches(3.98), Inches(4.38), accent_color=None, fill_color=WHITE)
        _add_rect(s11, tx, Inches(1.14), Inches(3.98), Inches(0.68), tcol)
        _add_body_text(s11, tx + Inches(0.16), Inches(1.22), Inches(3.66), Inches(0.28), ttitle, font_size=11.8, color=WHITE, bold=True)
        _add_body_text(s11, tx + Inches(0.16), Inches(1.50), Inches(3.66), Inches(0.24), tbadge, font_size=9.2, color=RGBColor(230, 245, 250), bold=True)
        _add_bullets(s11, tx + Inches(0.18), Inches(1.98), Inches(3.62), Inches(3.38), titems, font_size=10.5, space_after=8)

    # Barra inferior: Comando reproducible + QA Pytest
    _add_rect(s11, Inches(0.48), Inches(5.68), Inches(7.70), Inches(1.26), DARK_TERM, rounded=True, radius=0.06)
    _add_pill(s11, Inches(0.68), Inches(5.84), Inches(2.25), Inches(0.28), "EJECUCIÓN LOCAL ÚNICA", TEAL, WHITE, font_size=8.5)
    _add_body_text(s11, Inches(0.68), Inches(6.20), Inches(7.30), Inches(0.34), "$  streamlit run app/streamlit_app.py", font_size=14, color=RGBColor(135, 228, 220), bold=True)
    _add_body_text(s11, Inches(0.68), Inches(6.58), Inches(7.30), Inches(0.24), "Conectado a models/pipeline_tf1_final.joblib y clustering_tf1.joblib (100% offline).", font_size=9.2, color=RGBColor(190, 205, 220))

    _add_card(s11, Inches(8.35), Inches(5.68), Inches(4.50), Inches(1.26), "Calidad Automatizada (pytest + AppTest)", accent_color=GREEN, accent_side="left", fill_color=GREEN_BG, border_color=GREEN_BG, title_size=11)
    _add_body_text(
        s11, Inches(8.58), Inches(6.05), Inches(4.12), Inches(0.78),
        "6 / 6 pruebas aprobadas: split reproducible, Feature Engineering sin NaN, Pydantic v2, inferencia end-to-end y renderizado de las 3 pestañas.",
        font_size=9.8, color=DARK_TEXT,
    )

    # -------------------------------------------------------------------------
    # SLIDE 12: CONCLUSIONES, LIMITACIONES Y TRABAJO FUTURO (CUADRANTES + ROADMAP)
    # -------------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, prs, "11. Conclusiones, Limitaciones y Trabajo Futuro", "Alcance riguroso: qué sí se concluye, qué no se afirma y hoja de ruta", 12, "BLOQUE 4 · CIERRE")

    quads = [
        (Inches(0.48), Inches(1.12), Inches(6.08), Inches(2.16), "¿Qué SÍ Puede Concluirse?", GREEN, GREEN_BG,
         "El sistema integrado TF1 supera al TP1 y baselines en Test: PR-AUC = 0.6719, Recall = 81.14% (+10.68 pp), rescate de ingresos = 84.12% y utilidad simulada = +$41,600 (2.03× TP1), siendo dominante en los 3 escenarios económicos."),
        (Inches(6.77), Inches(1.12), Inches(6.08), Inches(2.16), "¿Qué NO Puede Concluirse?", CORAL, CORAL_BG,
         "No prueba causalidad de las campañas de retención ni representa utilidad contable auditada. Los segmentos K-Means son proxies descriptivos de valor (facturación/vinculación), no CLV o RFM transaccional completo."),
        (Inches(0.48), Inches(3.42), Inches(6.08), Inches(2.06), "Limitaciones Principales del Estudio", AMBER, AMBER_BG,
         "Dataset transversal sin series temporales de uso, historial de tickets técnicos ni distinción entre churn voluntario e involuntario (morosidad). Menor sensibilidad en contratos largos de 1–2 años (58.5% de los FN)."),
        (Inches(6.77), Inches(3.42), Inches(6.08), Inches(2.06), "Riesgos de Uso Fuera de Contexto", NAVY, BLUE_BG,
         "Covariate shift y pérdida de validez del umbral operativo τ*=0.20 al trasladar el modelo a otra operadora o mix tarifario sin recalibración; riesgo de aplicar acciones punitivas si no se separa morosidad."),
    ]
    for qx, qy, qw, qh, qtitle, qacc, qbg, qbody in quads:
        _add_card(s12, qx, qy, qw, qh, accent_color=qacc, accent_side="left")
        _add_pill(s12, qx + Inches(0.22), qy + Inches(0.14), Inches(3.15), Inches(0.30), qtitle, qbg, qacc if qacc != NAVY else NAVY, font_size=10)
        _add_body_text(s12, qx + Inches(0.22), qy + Inches(0.54), qw - Inches(0.38), qh - Inches(0.64), qbody, font_size=10.5, color=DARK_TEXT)

    # Roadmap inferior de Trabajo Futuro
    _add_card(s12, Inches(0.48), Inches(5.64), Inches(12.37), Inches(1.31), "Hoja de Ruta — Trabajo Futuro Recomendado", accent_color=TEAL, accent_side="top", title_size=11)
    roadmap = [
        ("1", "Variables Longitudinales", "Series de consumo, tickets de soporte y análisis de supervivencia.", BLUE),
        ("2", "Piloto A/B (Uplift Modeling)", "Validar efectividad causal real de retención con grupo de control.", TEAL),
        ("3", "Monitoreo Continuo de Drift", "Alertas de covariate shift y recalibración periódica de τ*.", NAVY),
    ]
    for idx, (rnum, rtitle, rdesc, rcol) in enumerate(roadmap):
        rx = Inches(0.68 + idx * 4.06)
        _add_rect(s12, rx, Inches(6.06), Inches(3.85), Inches(0.76), SLATE_BG, border_rgb=CARD_BORDER, border_pt=0.8, rounded=True, radius=0.06)
        _add_pill(s12, rx + Inches(0.10), Inches(6.16), Inches(0.28), Inches(0.26), rnum, rcol, WHITE, font_size=8.8)
        _add_body_text(s12, rx + Inches(0.44), Inches(6.16), Inches(3.30), Inches(0.24), rtitle, font_size=10, color=NAVY, bold=True)
        _add_body_text(s12, rx + Inches(0.10), Inches(6.44), Inches(3.65), Inches(0.34), rdesc, font_size=9.0, color=DARK_TEXT)

    # -------------------------------------------------------------------------
    # SLIDE 13: PLAN DE CONTINGENCIA OFFLINE + BENCHMARK VECTORIAL NITIDO
    # -------------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, prs, "12. Plan de Contingencia Offline (Respaldo de Demo)", "Verificación 100% local independiente de red externa o proyector", 13, "RESPALDO OFFLINE")

    _add_card(s13, Inches(0.48), Inches(1.12), Inches(5.65), Inches(1.78), "Ejecución Autónoma y Suite Verificada", accent_color=TEAL, accent_side="left", title_size=11.5)
    _add_bullets(s13, Inches(0.70), Inches(1.50), Inches(5.25), Inches(1.30), [
        ("100% local", "Carga .joblib, muestra offline (50 Test) y fondo SHAP desde disco sin internet."),
        ("6/6 pytest OK", "Split, Feature Engineering, Pydantic, inferencia y AppTest verificados."),
    ], font_size=10.3, space_after=5)

    _add_card(s13, Inches(0.48), Inches(3.04), Inches(5.65), Inches(1.88), "Caso Respaldo 1: VIP en Alto Riesgo (P1)", accent_color=CORAL, accent_side="left", fill_color=WHITE, title_size=11.5)
    _add_bullets(s13, Inches(0.70), Inches(3.42), Inches(5.25), Inches(1.40), [
        ("Perfil", "Fibra sin soporte, Month-to-month, tenure = 4m, $98.5/mes, Cheque Elec."),
        ("Salida esperada", "P(Churn) > 0.75 (Alerta Roja) → Segmento C1/C2 → Retención VIP inmediata."),
    ], font_size=10.3, space_after=5, lead_color=CORAL)

    _add_card(s13, Inches(0.48), Inches(5.06), Inches(5.65), Inches(1.88), "Caso Respaldo 2: Consolidado Estable", accent_color=GREEN, accent_side="left", fill_color=WHITE, title_size=11.5)
    _add_bullets(s13, Inches(0.70), Inches(5.44), Inches(5.25), Inches(1.40), [
        ("Perfil", "Contrato Two year, DSL, TechSupport = Yes, tenure = 58m, Pago automático."),
        ("Salida esperada", "P(Churn) < 0.10 (Verde) → C2 Alto Valor → Cross-selling sin descuento."),
    ], font_size=10.3, space_after=5, lead_color=GREEN)

    # Columna derecha: Tabla limpia + Barras comparativas nativas de Utilidad Neta (sin solapes)
    _add_card(s13, Inches(6.30), Inches(1.12), Inches(6.55), Inches(3.15), "Benchmark Verificado en Test Holdout (n = 1,057)", accent_color=NAVY, accent_side="top", title_size=11.5)
    b_tbl = [["Modelo en Test", "PR-AUC", "Recall", "VW-Recall", "F1"]]
    for _, r in data["test"].iloc[2:].iterrows():
        lbl = (
            r["Modelo"]
            .replace(" (LR+LGBM+XGB)", "")
            .replace(" (depth=10, umbral 0.50)", " (0.50)")
            .replace("TF1: Stacking Heterogéneo ", "TF1: Stacking ")
        )
        b_tbl.append([
            lbl,
            f"{r['PR-AUC']:.4f}",
            f"{r['Recall (Clase 1)']:.1%}",
            f"{r['Value-Weighted Recall']:.1%}",
            f"{r['F1-Score']:.3f}",
        ])
    _add_pptx_table(
        s13, Inches(6.48), Inches(1.56), Inches(6.19), Inches(2.50), b_tbl,
        col_widths=[Inches(2.95), Inches(0.84), Inches(0.80), Inches(0.88), Inches(0.72)],
        font_size=9.8, highlight_row=3,
    )

    _add_card(s13, Inches(6.30), Inches(4.42), Inches(6.55), Inches(2.52), "Utilidad Económica Neta Simulada en Test ($)", accent_color=TEAL, accent_side="top", title_size=11.5)
    profit_bars = [
        ("TP1: RF (0.50)", 20500, BLUE),
        ("TF1: Stacking (0.50)", -22450, CORAL),
        ("TF1: Stacking (τ*=0.20)", 41600, TEAL),
        ("TF1: Dinámicos Cluster", 31900, GREEN),
    ]
    max_abs = 41600.0
    for idx, (plbl, pval, pcol) in enumerate(profit_bars):
        by = Inches(4.90 + idx * 0.48)
        _add_body_text(s13, Inches(6.48), by + Inches(0.03), Inches(2.05), Inches(0.28), plbl, font_size=9.5, color=NAVY, bold=(pval == 41600))
        _add_rect(s13, Inches(8.60), by + Inches(0.04), Inches(3.00), Inches(0.26), SLATE_BG, rounded=True, radius=0.3)
        bw = max(Inches(0.35), Inches(3.00 * (abs(pval) / max_abs)))
        _add_rect(s13, Inches(8.60), by + Inches(0.04), bw, Inches(0.26), pcol, rounded=True, radius=0.3)
        _add_body_text(
            s13, Inches(11.68), by + Inches(0.03), Inches(1.00), Inches(0.28),
            _fmt_usd(pval, show_plus=True),
            font_size=9.8, color=pcol, bold=True, align=PP_ALIGN.RIGHT,
        )

    prs.save(str(out_path))


def _compile_latex_pdf(tex_path: Path) -> bool:
    pdflatex_bin = shutil.which("pdflatex")
    if not pdflatex_bin or not tex_path.exists():
        return False
    for _ in range(3):
        proc = subprocess.run(
            [pdflatex_bin, "-interaction=nonstopmode", tex_path.name],
            cwd=str(tex_path.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            return False
    for ext in (".aux", ".log", ".lof", ".lot", ".out", ".toc"):
        aux = tex_path.with_suffix(ext)
        if aux.exists():
            aux.unlink()
    return True


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_data()
    tex_path = REPORTS_DIR / "Informe_TF1_Customer_Churn_Data_Mining_Tools.tex"
    pdf_path = REPORTS_DIR / "Informe_TF1_Customer_Churn_Data_Mining_Tools.pdf"
    pptx_path = REPORTS_DIR / "TF1_Customer_Churn_Data_Mining_Tools.pptx"

    if _compile_latex_pdf(tex_path):
        print(f"PDF compilado desde LaTeX ({pdf_path.stat().st_size:,} bytes): {pdf_path}")
    else:
        build_pdf(data, pdf_path)
        print(f"PDF generado vía ReportLab ({pdf_path.stat().st_size:,} bytes): {pdf_path}")

    build_pptx(data, pptx_path)
    print(f"PPTX generado ({pptx_path.stat().st_size:,} bytes): {pptx_path}")


if __name__ == "__main__":
    main()
