# visualization.py
# Advanced plot customization module for the Curve Fitting Streamlit App
# Place this file in the same directory as app.py

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import MultipleLocator, AutoMinorLocator, LogLocator
import numpy as np
import io

# ── Preset themes ────────────────────────────────────────────────────────────

THEMES = {
    "Default (white)": {
        "bg_color": "#ffffff", "grid_color": "#cccccc", "axis_color": "#000000",
        "line_color": "#d32f2f", "data_point_color": "#1976d2",
        "title_color": "#000000", "label_color": "#000000",
        "fig_bg_color": "#ffffff",
    },
    "Dark": {
        "bg_color": "#1e1e1e", "grid_color": "#444444", "axis_color": "#dddddd",
        "line_color": "#ff6b6b", "data_point_color": "#64b5f6",
        "title_color": "#ffffff", "label_color": "#cccccc",
        "fig_bg_color": "#121212",
    },
    "Seaborn": {
        "bg_color": "#eaeaf2", "grid_color": "#ffffff", "axis_color": "#555555",
        "line_color": "#4c72b0", "data_point_color": "#dd8452",
        "title_color": "#333333", "label_color": "#555555",
        "fig_bg_color": "#eaeaf2",
    },
    "Minimal / Clean": {
        "bg_color": "#ffffff", "grid_color": "#e0e0e0", "axis_color": "#888888",
        "line_color": "#222222", "data_point_color": "#888888",
        "title_color": "#222222", "label_color": "#666666",
        "fig_bg_color": "#ffffff",
    },
    "Blueprint": {
        "bg_color": "#0a1628", "grid_color": "#1e3a5f", "axis_color": "#4fc3f7",
        "line_color": "#00e5ff", "data_point_color": "#80cbc4",
        "title_color": "#e1f5fe", "label_color": "#b3e5fc",
        "fig_bg_color": "#060e1a",
    },
    "Warm Paper": {
        "bg_color": "#fdf6e3", "grid_color": "#e8dcc8", "axis_color": "#5c4a2a",
        "line_color": "#a0522d", "data_point_color": "#6b8e23",
        "title_color": "#3b2f1e", "label_color": "#5c4a2a",
        "fig_bg_color": "#fdf6e3",
    },
    "High Contrast": {
        "bg_color": "#000000", "grid_color": "#333333", "axis_color": "#ffffff",
        "line_color": "#ffff00", "data_point_color": "#00ff00",
        "title_color": "#ffffff", "label_color": "#ffffff",
        "fig_bg_color": "#000000",
    },
    "Custom": {},
}

FIGURE_SIZES = {
    "Standard (10x6)": (10, 6),
    "Square (8x8)": (8, 8),
    "Wide (14x6)": (14, 6),
    "Tall (8x10)": (8, 10),
    "Presentation (16x9)": (16, 9),
    "A4 landscape (11.7x8.3)": (11.7, 8.3),
    "Custom": None,
}

EXPORT_FORMATS = ["png", "pdf", "svg", "eps"]

MARKER_DISPLAY = {
    "Circle (o)": "o", "Triangle up (^)": "^", "Triangle down (v)": "v",
    "Square (s)": "s", "Diamond (D)": "D", "Thin diamond (d)": "d",
    "Star (*)": "*", "Plus (+)": "+", "Cross (x)": "x",
    "Pentagon (p)": "p", "Hexagon (h)": "h", "Octagon (8)": "8",
}

LINE_STYLES = {
    "Solid": "-",
    "Dashed": "--",
    "Dotted": ":",
    "Dash-dot": "-.",
}

SCALE_OPTIONS = ["linear", "log", "symlog", "logit"]

# ── Default colors for multi-line plots ──────────────────────────────────────

DEFAULT_LINE_COLORS = [
    "#d32f2f", "#1976d2", "#388e3c", "#f57c00", "#7b1fa2",
    "#0097a7", "#c62828", "#283593", "#e65100", "#4a148c",
    "#006064", "#827717", "#37474f", "#bf360c", "#1a237e",
]
DEFAULT_POINT_COLORS = [
    "#ef9a9a", "#90caf9", "#a5d6a7", "#ffcc80", "#ce93d8",
    "#80deea", "#ef5350", "#5c6bc0", "#ffa726", "#ab47bc",
    "#26c6da", "#d4e157", "#78909c", "#ff7043", "#3949ab",
]

# Parametric sub-modes available for visualization
PARAMETRIC_METHODS = [
    "Parametric Spline",
    "Path Interpolation",
    "Bezier Spline",
    "Catmull-Rom Spline",
    "Cubic Hermite Spline",
    "NURBS (Non-Uniform Rational B-Spline)",
    "Akima Spline",
    "PCHIP (Piecewise Cubic Hermite)",
]

# All fitting method categories
FUNCTIONAL_METHODS = [
    "Polynomial", "Exponential", "Logarithmic", "Compound Poly+Log",
    "Spline", "Savitzky-Golay", "LOWESS", "Exponential Smoothing",
    "Gaussian Smoothing", "Wavelet Denoising", "Random Forest",
]

ALL_VIZ_METHODS = FUNCTIONAL_METHODS + PARAMETRIC_METHODS


# ── Main UI ──────────────────────────────────────────────────────────────────

def visualization_ui(default_title="Curve Fit Plot"):
    """
    Renders UI controls for customizing matplotlib plots.
    Returns dict of parameters to be passed to apply_plot_customizations().
    """
    st.subheader("Plot Appearance Settings")
    params = {}

    # ── Theme ────────────────────────────────────────────────────────────────
    with st.expander("Theme Preset", expanded=True):
        theme_name = st.selectbox(
            "Apply a theme preset",
            list(THEMES.keys()), index=0,
            help="Quickly apply a coordinated color scheme. Choose 'Custom' to pick every color manually."
        )
        theme = THEMES[theme_name]

    def t(key, default):
        return theme.get(key, default) if theme else default

    # ── Figure size & layout ─────────────────────────────────────────────────
    with st.expander("Figure Size & Layout", expanded=False):
        size_label = st.selectbox("Figure size", list(FIGURE_SIZES.keys()), index=0)
        if size_label == "Custom":
            c1, c2 = st.columns(2)
            with c1:
                fw = st.number_input("Width (inches)", 4.0, 30.0, 10.0, 0.5)
            with c2:
                fh = st.number_input("Height (inches)", 2.0, 20.0, 6.0, 0.5)
            params['fig_size'] = (fw, fh)
        else:
            params['fig_size'] = FIGURE_SIZES[size_label]

        params['dpi'] = st.slider("DPI (display & export)", 72, 600, 150, step=1)
        params['tight_layout'] = st.checkbox("Auto tight layout", True)
        params['constrained_layout'] = st.checkbox("Constrained layout", False,
            help="Alternative to tight layout — avoids label clipping in complex figures.")

        c1, c2, c3, c4 = st.columns(4)
        with c1: params['subplot_left']   = st.slider("Left margin",   0.0, 0.5, 0.08, 0.01)
        with c2: params['subplot_right']  = st.slider("Right margin",  0.5, 1.0, 0.95, 0.01)
        with c3: params['subplot_top']    = st.slider("Top margin",    0.5, 1.0, 0.92, 0.01)
        with c4: params['subplot_bottom'] = st.slider("Bottom margin", 0.0, 0.5, 0.10, 0.01)

        params['fig_bg_color'] = st.color_picker("Figure background", t("fig_bg_color", "#ffffff"))

    # ── Title & labels ────────────────────────────────────────────────────────
    with st.expander("Title & Labels", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            params['title']       = st.text_input("Plot title", value=default_title)
            params['title_size']  = st.slider("Title font size", 8, 36, 16)
            params['title_color'] = st.color_picker("Title color", t("title_color", "#000000"))
            params['title_style'] = st.selectbox("Title weight/style",
                                                  ["normal", "bold", "italic", "bold italic"])
            params['title_pad']   = st.slider("Title padding (pts)", 0, 30, 10)
        with col2:
            params['xlabel']      = st.text_input("X-axis label", value="X")
            params['ylabel']      = st.text_input("Y-axis label", value="Y")
            params['label_size']  = st.slider("Axis label font size", 6, 28, 13)
            params['label_color'] = st.color_picker("Axis label color", t("label_color", "#000000"))
            params['font_family'] = st.selectbox("Font family",
                ["sans-serif", "serif", "monospace", "Arial", "Helvetica",
                 "DejaVu Sans", "Times New Roman", "Courier New", "Palatino"], index=0)
            params['font_size']   = st.slider("Tick label font size", 6, 24, 11)

    # ── Axis limits, scale & direction ───────────────────────────────────────
    with st.expander("Axis Limits, Scale & Direction", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**X Axis**")
            params['x_scale']  = st.selectbox("X scale", SCALE_OPTIONS, index=0, key="xs")
            params['x_min']    = st.number_input("X min (0 = auto)", value=0.0, format="%.6f", key="xmn")
            params['x_max']    = st.number_input("X max (0 = auto)", value=0.0, format="%.6f", key="xmx")
            params['invert_x'] = st.checkbox("Invert X axis", False)
            if params['x_scale'] == "symlog":
                params['x_sym_linthresh'] = st.number_input("symlog X threshold", value=1.0, format="%.4f")
            else:
                params['x_sym_linthresh'] = 1.0
        with col2:
            st.markdown("**Y Axis**")
            params['y_scale']  = st.selectbox("Y scale", SCALE_OPTIONS, index=0, key="ys")
            params['y_min']    = st.number_input("Y min (0 = auto)", value=0.0, format="%.6f", key="ymn")
            params['y_max']    = st.number_input("Y max (0 = auto)", value=0.0, format="%.6f", key="ymx")
            params['invert_y'] = st.checkbox("Invert Y axis", False)
            if params['y_scale'] == "symlog":
                params['y_sym_linthresh'] = st.number_input("symlog Y threshold", value=1.0, format="%.4f")
            else:
                params['y_sym_linthresh'] = 1.0

        params['aspect_ratio'] = st.selectbox("Aspect ratio", ["auto", "equal"], index=0,
            help="'equal' forces identical unit lengths on both axes.")

    # ── Grid & ticks ─────────────────────────────────────────────────────────
    with st.expander("Grid & Ticks", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            params['show_grid']       = st.checkbox("Show major grid", True)
            if params['show_grid']:
                params['grid_linestyle'] = st.selectbox("Major grid style",
                                                         list(LINE_STYLES.keys()), index=0, key="gls")
                params['grid_linewidth'] = st.slider("Major grid width", 0.2, 3.0, 0.8, 0.1)
                params['grid_alpha']     = st.slider("Major grid alpha", 0.0, 1.0, 0.7, 0.05)
            else:
                params['grid_linestyle'] = "Solid"
                params['grid_linewidth'] = 0.8
                params['grid_alpha'] = 0.7

            params['grid_color']      = st.color_picker("Grid color", t("grid_color", "#cccccc"))
            params['show_minor_grid'] = st.checkbox("Show minor grid", False) if params['show_grid'] else False
            if params['show_minor_grid']:
                params['minor_grid_alpha'] = st.slider("Minor grid alpha", 0.0, 1.0, 0.35, 0.05)
            else:
                params['minor_grid_alpha'] = 0.35

        with col2:
            st.markdown("**Tick spacing** (0 = automatic)")
            params['major_x_step'] = st.number_input("Major X step", value=0.0, min_value=0.0, format="%.4f")
            params['major_y_step'] = st.number_input("Major Y step", value=0.0, min_value=0.0, format="%.4f")
            params['minor_x_step'] = st.number_input("Minor X step", value=0.0, min_value=0.0, format="%.4f")
            params['minor_y_step'] = st.number_input("Minor Y step", value=0.0, min_value=0.0, format="%.4f")

            params['axis_color']      = st.color_picker("Axis & tick color", t("axis_color", "#000000"))
            params['tick_direction']  = st.selectbox("Tick direction", ["in", "out", "inout"], index=1)
            params['tick_length']     = st.slider("Major tick length", 2, 20, 6)
            params['tick_width']      = st.slider("Tick width", 0.5, 3.0, 1.0, 0.1)
            params['x_tick_rotation'] = st.slider("X tick label rotation (°)", 0, 90, 0, step=5)
            params['y_tick_rotation'] = st.slider("Y tick label rotation (°)", 0, 90, 0, step=5)

        params['show_top_spine']   = st.checkbox("Show top spine", True)
        params['show_right_spine'] = st.checkbox("Show right spine", True)

    # ── Fitted line ───────────────────────────────────────────────────────────
    with st.expander("Fitted Line Appearance", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            params['line_color']  = st.color_picker("Line color", t("line_color", "#d32f2f"))
            params['line_width']  = st.slider("Line width", 0.5, 8.0, 2.0, step=0.25)
            params['line_style']  = LINE_STYLES[st.selectbox("Line style", list(LINE_STYLES.keys()), index=0, key="lls")]
            params['line_alpha']  = st.slider("Line opacity", 0.1, 1.0, 1.0, 0.05)
            params['line_zorder'] = st.number_input("Draw order (zorder)", value=5, min_value=1, max_value=20)
        with col2:
            params['line_shadow'] = st.checkbox("Drop shadow on line", False,
                help="Adds a glow/shadow effect under the fitted line.")
            if params['line_shadow']:
                params['shadow_color'] = st.color_picker("Shadow color", "#888888")
                params['shadow_width'] = st.slider("Shadow width (pts)", 1, 12, 4)
            else:
                params['shadow_color'] = "#888888"
                params['shadow_width'] = 4

            params['fill_under_line'] = st.checkbox("Fill area under fitted line", False)
            if params['fill_under_line']:
                params['fill_color'] = st.color_picker("Fill color", "#ffcccc")
                params['fill_alpha'] = st.slider("Fill opacity", 0.05, 0.8, 0.2, 0.05)
            else:
                params['fill_color'] = "#ffcccc"
                params['fill_alpha'] = 0.2

    # ── Data points ──────────────────────────────────────────────────────────
    with st.expander("Data Points", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            params['data_point_color']  = st.color_picker("Marker fill color", t("data_point_color", "#1976d2"))
            params['data_point_size']   = st.slider("Marker area (pts²)", 4, 300, 45, step=1)
            params['data_point_alpha']  = st.slider("Marker opacity", 0.1, 1.0, 0.85, 0.05)
            params['data_point_zorder'] = st.number_input("Marker draw order", value=3, min_value=1, max_value=20)
            mk_choice = st.selectbox("Marker shape", list(MARKER_DISPLAY.keys()), index=0)
            params['data_point_marker'] = MARKER_DISPLAY[mk_choice]
        with col2:
            params['data_edge_color']  = st.color_picker("Marker edge color", "#ffffff")
            params['data_edge_width']  = st.slider("Marker edge width", 0.0, 3.0, 0.5, 0.1)
            params['show_errorbars']   = st.checkbox("Show error bars", False,
                help="Requires xerr/yerr arrays passed into apply_plot_customizations().")
            if params['show_errorbars']:
                params['errorbar_capsize']   = st.slider("Cap size", 0, 15, 4)
                params['errorbar_color']     = st.color_picker("Error bar color", "#555555")
                params['errorbar_linewidth'] = st.slider("Error bar width", 0.5, 3.0, 1.0, 0.1)
            else:
                params['errorbar_capsize'] = 4
                params['errorbar_color'] = "#555555"
                params['errorbar_linewidth'] = 1.0

    # ── Markers on fitted line ────────────────────────────────────────────────
    with st.expander("Markers on Fitted Line", expanded=False):
        params['show_markers'] = st.selectbox("Show markers on fitted line",
                                               ["None", "All points", "Every N points"], index=0)
        if params['show_markers'] != "None":
            col1, col2 = st.columns(2)
            with col1:
                mk2 = st.selectbox("Marker shape", list(MARKER_DISPLAY.keys()), index=0, key="fmk")
                params['marker']           = MARKER_DISPLAY[mk2]
                params['marker_size']      = st.slider("Marker size (fitted)", 3, 20, 6)
                params['marker_color']     = st.color_picker("Marker fill", "#d32f2f", key="fmc")
            with col2:
                params['marker_edge_color']= st.color_picker("Marker edge", "#ffffff", key="fmec")
                params['marker_edge_width']= st.slider("Marker edge width", 0.0, 3.0, 1.0, 0.1, key="fmew")
                if params['show_markers'] == "Every N points":
                    params['marker_every'] = st.number_input("Every N points", 1, 200, 10)
        else:
            params['marker'] = 'o'
            params['marker_size'] = 6
            params['marker_color'] = "#d32f2f"
            params['marker_edge_color'] = "#ffffff"
            params['marker_edge_width'] = 1.0
            params['marker_every'] = 10

    # ── Legend ────────────────────────────────────────────────────────────────
    with st.expander("Legend", expanded=False):
        params['show_legend'] = st.checkbox("Show legend", True)
        if params['show_legend']:
            col1, col2 = st.columns(2)
            with col1:
                params['legend_loc'] = st.selectbox("Location",
                    ["best", "upper right", "upper left", "lower right", "lower left",
                     "center right", "center left", "center", "upper center", "lower center",
                     "outside right", "outside bottom"], index=0)
                params['legend_fontsize']  = st.slider("Legend font size", 6, 24, 10)
                params['legend_title']     = st.text_input("Legend title", value="")
                params['legend_ncol']      = st.number_input("Columns", 1, 6, 1)
            with col2:
                params['legend_frameon']   = st.checkbox("Show frame", True)
                params['legend_alpha']     = st.slider("Background alpha", 0.0, 1.0, 0.8, 0.05)
                params['legend_edgecolor'] = st.color_picker("Frame color", "#cccccc")
                params['legend_facecolor'] = st.color_picker("Background color", "#ffffff", key="lgbg")
                params['legend_shadow']    = st.checkbox("Drop shadow", False)
        else:
            params['legend_loc'] = 'best'
            params['legend_fontsize'] = 10
            params['legend_title'] = ''
            params['legend_ncol'] = 1
            params['legend_frameon'] = True
            params['legend_alpha'] = 0.8
            params['legend_edgecolor'] = '#cccccc'
            params['legend_facecolor'] = '#ffffff'
            params['legend_shadow'] = False

    # ── Annotations & reference lines ────────────────────────────────────────
    with st.expander("Annotations & Reference Lines", expanded=False):
        params['show_r2_box'] = st.checkbox("Show metrics box on plot", True,
            help="Displays R² and fit quality as a text box inside the axes.")
        if params['show_r2_box']:
            params['r2_box_loc']      = st.selectbox("Metrics box corner",
                                                       ["upper left", "upper right",
                                                        "lower left", "lower right"], index=0)
            params['r2_box_fontsize'] = st.slider("Metrics box font size", 6, 18, 9)
            params['r2_box_bg']       = st.color_picker("Metrics box background", "#fffff0")
        else:
            params['r2_box_loc'] = "upper left"
            params['r2_box_fontsize'] = 9
            params['r2_box_bg'] = "#fffff0"

        st.markdown("**Horizontal reference line**")
        col1, col2 = st.columns(2)
        with col1:
            params['hline_enabled'] = st.checkbox("Add H-line", False)
            params['hline_y']       = st.number_input("Y position", value=0.0, format="%.4f",
                                                       key="hly") if params['hline_enabled'] else 0.0
        with col2:
            if params['hline_enabled']:
                params['hline_color'] = st.color_picker("H-line color", "#888888", key="hlc")
                params['hline_style'] = LINE_STYLES[st.selectbox("H-line style",
                                                     list(LINE_STYLES.keys()), index=1, key="hlls")]
                params['hline_width'] = st.slider("H-line width", 0.5, 4.0, 1.0, 0.25, key="hlw")
                params['hline_label'] = st.text_input("H-line label", value="", key="hll")
            else:
                params['hline_color'] = "#888888"
                params['hline_style'] = "--"
                params['hline_width'] = 1.0
                params['hline_label'] = ""

        st.markdown("**Vertical reference line**")
        col1, col2 = st.columns(2)
        with col1:
            params['vline_enabled'] = st.checkbox("Add V-line", False)
            params['vline_x']       = st.number_input("X position", value=0.0, format="%.4f",
                                                       key="vlx") if params['vline_enabled'] else 0.0
        with col2:
            if params['vline_enabled']:
                params['vline_color'] = st.color_picker("V-line color", "#888888", key="vlc")
                params['vline_style'] = LINE_STYLES[st.selectbox("V-line style",
                                                     list(LINE_STYLES.keys()), index=1, key="vlls")]
                params['vline_width'] = st.slider("V-line width", 0.5, 4.0, 1.0, 0.25, key="vlw")
                params['vline_label'] = st.text_input("V-line label", value="", key="vll")
            else:
                params['vline_color'] = "#888888"
                params['vline_style'] = "--"
                params['vline_width'] = 1.0
                params['vline_label'] = ""

    # ── Curve Smoothing ───────────────────────────────────────────────────────
    with st.expander("Curve Smoothing (fitted line rendering)", expanded=False):
        st.markdown(
            "Controls how the fitted/smoothed line is rendered — **independent of the fitting method itself**. "
            "Increasing resolution makes curves look crisper. Post-fit smoothing can remove jaggedness "
            "in noisy fits (e.g. Random Forest, Wavelet) without changing the underlying model."
        )
        col1, col2 = st.columns(2)
        with col1:
            params['curve_n_points'] = st.slider(
                "Curve resolution (points)", 50, 2000, 500, step=50,
                help="Number of X points used to draw the fitted line. Higher = smoother curves on screen."
            )
            params['post_smooth_method'] = st.selectbox(
                "Post-fit line smoothing",
                ["None", "Moving Average", "Gaussian", "Spline Resample"],
                index=0,
            )
        with col2:
            if params['post_smooth_method'] != "None":
                if params['post_smooth_method'] == "Moving Average":
                    params['post_smooth_window'] = st.slider("Window size (pts)", 3, 201, 11, step=2)
                    if params['post_smooth_window'] % 2 == 0:
                        params['post_smooth_window'] += 1
                    params['post_smooth_sigma'] = 1.0
                    params['post_smooth_spline_s'] = 0.0
                elif params['post_smooth_method'] == "Gaussian":
                    params['post_smooth_sigma'] = st.slider("Gaussian sigma (pts)", 1.0, 100.0, 10.0, step=1.0)
                    params['post_smooth_window'] = 5
                    params['post_smooth_spline_s'] = 0.0
                elif params['post_smooth_method'] == "Spline Resample":
                    params['post_smooth_spline_s'] = st.slider("Spline smoothing factor", 0.0, 1.0, 0.1, step=0.01)
                    params['post_smooth_window'] = 5
                    params['post_smooth_sigma'] = 1.0
                params['post_smooth_preserve_endpoints'] = st.checkbox("Preserve endpoints", True)
            else:
                params['post_smooth_window'] = 5
                params['post_smooth_sigma'] = 1.0
                params['post_smooth_spline_s'] = 0.0
                params['post_smooth_preserve_endpoints'] = True

    # ── Export ────────────────────────────────────────────────────────────────
    with st.expander("Export Settings", expanded=False):
        params['export_format']      = st.selectbox("File format", EXPORT_FORMATS, index=0)
        params['export_transparent'] = st.checkbox("Transparent background (PNG/SVG)", False)
        params['export_bbox_inches'] = st.selectbox("Bounding box on save", ["tight", "standard"], index=0)

    return params


# ── Plot Customization mode — full rendering logic (moved from app.py) ────────

def render_plot_customization_mode(lines, lines_param, fit_funcs, plot_funcs):
    """
    Full rendering logic for the Plot Customization mode.
    Supports both functional methods (Polynomial, Spline, etc.)
    and parametric methods (Parametric Spline, Bezier, etc.).

    Args:
        lines        : parsed lines from parse_excel (sorted, averaged)
        lines_param  : parsed lines from parse_excel (unsorted, raw — for parametric)
        fit_funcs    : dict of functional fitting functions
        plot_funcs   : dict of functional plot functions
    """
    from parametric_modes import generate_parametric_data
    from random_forest import random_forest_ui

    st.markdown(
        "Choose a fitting method (functional **or** parametric), customize the plot appearance, "
        "then select one or more lines to render together on a single graph — each with its own color."
    )

    # ── Method selection ─────────────────────────────────────────────────────
    method_category = st.radio(
        "Method category",
        ["Functional (curve fit)", "Parametric (non-functional curves)"],
        horizontal=True,
        key="viz_cat"
    )
    is_parametric = method_category.startswith("Parametric")

    fit_params = {}
    min_points_viz = 3

    if is_parametric:
        method = st.selectbox("Choose Parametric Method", PARAMETRIC_METHODS, key="viz_param_method")
        # Parametric smoothness controls
        st.markdown("---")
        st.markdown("**Parametric smoothing** — `0` = exact interpolation through every point.")
        smooth_mode = st.radio("Smoothness input mode",
                               ["Simple (0–10 scale)", "Raw s value (advanced)"],
                               horizontal=True, key="viz_param_smooth_mode")
        if smooth_mode == "Simple (0–10 scale)":
            simple_s = st.slider("Smoothness", 0.0, 10.0, 0.0, 0.1, key="viz_param_smooth")
            fit_params['smoothness'] = simple_s
            fit_params['smoothness_simple'] = True
        else:
            fit_params['smoothness'] = st.number_input("Raw s value", min_value=0.0, value=0.0,
                                                        step=0.5, format="%.2f", key="viz_param_raw_s")
            fit_params['smoothness_simple'] = False
        fit_params['n_points'] = st.number_input(
            "Smoothed points per line", min_value=10, max_value=2000, value=300, step=10,
            key="viz_param_npts"
        )
        fit_params['sub_mode'] = method
        min_points_viz = 2

    else:
        method = st.selectbox("Choose Functional Fitting Method", FUNCTIONAL_METHODS, key="viz_method")
        if method == "Polynomial":
            fit_params['degree'] = st.number_input("Polynomial Degree", 1, 10, 2, key="viz_deg")
            min_points_viz = fit_params['degree'] + 1
        elif method == "Spline":
            fit_params['degree'] = st.number_input("Spline Degree (1-5)", 1, 5, 3, key="viz_spldeg")
            min_points_viz = fit_params['degree'] + 1
        elif method == "Savitzky-Golay":
            fit_params['window'] = st.number_input("Window length (odd ≥3)", 3, 101, 5, step=2, key="viz_win")
            fit_params['polyorder'] = st.number_input("Polynomial order", 0, 5, 2, key="viz_po")
            min_points_viz = fit_params['window']
        elif method == "LOWESS":
            fit_params['frac'] = st.slider("LOWESS fraction", 0.1, 1.0, 0.3, 0.05, key="viz_frac")
        elif method == "Exponential Smoothing":
            fit_params['alpha'] = st.slider("Alpha", 0.0, 1.0, 0.5, 0.05, key="viz_alpha")
        elif method == "Gaussian Smoothing":
            fit_params['sigma'] = st.number_input("Sigma", 0.1, 10.0, 1.0, 0.1, key="viz_sigma")
        elif method == "Wavelet Denoising":
            fit_params['wavelet'] = st.selectbox("Wavelet", ['db4', 'haar', 'sym4', 'coif1'], key="viz_wav")
            fit_params['level'] = st.number_input("Level", 1, 5, 1, key="viz_lvl")
            fit_params['threshold'] = st.slider("Threshold", 0.0, 1.0, 0.1, 0.05, key="viz_thr")
        elif method == "Random Forest":
            fit_params = random_forest_ui()

    st.markdown("---")

    # ── Visualization appearance controls ────────────────────────────────────
    viz_params = visualization_ui(default_title="Curve Fit Plot")

    st.markdown("---")

    # ── Line selection table ─────────────────────────────────────────────────
    st.subheader("Line Selection")

    # Use appropriate line list depending on mode
    source_lines = lines_param if is_parametric else lines
    line_names = [l[0] for l in source_lines]

    include_all = st.checkbox("Include all lines", value=True, key="viz_include_all")

    hcols = st.columns([2, 1, 1, 1, 1, 1])
    hcols[0].markdown("**Line name**")
    hcols[1].markdown("**Include**")
    hcols[2].markdown("**Line color**")
    hcols[3].markdown("**Point color**")
    hcols[4].markdown("**Show fit**")
    hcols[5].markdown("**Show points**")
    st.divider()

    line_configs = []
    for i, name in enumerate(line_names):
        default_lc = DEFAULT_LINE_COLORS[i % len(DEFAULT_LINE_COLORS)]
        default_pc = DEFAULT_POINT_COLORS[i % len(DEFAULT_POINT_COLORS)]
        row = st.columns([2, 1, 1, 1, 1, 1])
        row[0].markdown(f"**{name}**")
        included = row[1].checkbox("", value=include_all, key=f"viz_inc_{i}",
                                   label_visibility="collapsed")
        lc = row[2].color_picker("", default_lc, key=f"viz_lc_{i}",
                                  label_visibility="collapsed")
        pc = row[3].color_picker("", default_pc, key=f"viz_pc_{i}",
                                  label_visibility="collapsed")
        show_fit = row[4].checkbox("", value=True, key=f"viz_sf_{i}",
                                   label_visibility="collapsed")
        show_pts = row[5].checkbox("", value=True, key=f"viz_sp_{i}",
                                   label_visibility="collapsed")
        if included:
            line_configs.append({
                'name': name,
                'line_color': lc,
                'point_color': pc,
                'show_points': show_pts,
                'show_fit': show_fit,
            })

    # ── Render button ────────────────────────────────────────────────────────
    if not line_configs:
        st.info("Select at least one line to render.")
        return

    if not st.button("Render Customized Plot"):
        return

    n_pts     = int(viz_params.get('curve_n_points', 500))
    sm_method = viz_params.get('post_smooth_method', 'None')
    fs        = viz_params.get('fig_size', (10, 6))

    fig_viz, ax_viz = plt.subplots(figsize=fs)

    metrics_entries = []
    any_drawn = False

    for cfg in line_configs:
        target = next((l for l in source_lines if l[0] == cfg['name']), None)
        if target is None:
            st.warning(f"Line '{cfg['name']}' not found, skipping.")
            continue

        x_v = np.array(target[1])
        y_v = np.array(target[2])

        if len(x_v) < min_points_viz:
            st.warning(f"Line '{cfg['name']}': not enough points for {method} (need {min_points_viz}), skipping.")
            continue

        # ── Original data points ─────────────────────────────────────────────
        if cfg['show_points']:
            ax_viz.scatter(
                x_v, y_v,
                color=cfg['point_color'],
                s=viz_params.get('data_point_size', 45),
                alpha=viz_params.get('data_point_alpha', 0.85),
                marker=viz_params.get('data_point_marker', 'o'),
                edgecolors=viz_params.get('data_edge_color', '#ffffff'),
                linewidths=viz_params.get('data_edge_width', 0.5),
                label=f"{cfg['name']} (data)",
                zorder=int(viz_params.get('data_point_zorder', 3)),
            )

        # ── Fit & draw ───────────────────────────────────────────────────────
        if cfg['show_fit']:
            if is_parametric:
                _render_parametric_line(
                    ax_viz, cfg, x_v, y_v,
                    fit_params, viz_params, n_pts,
                    line_configs, metrics_entries
                )
            else:
                _render_functional_line(
                    ax_viz, cfg, x_v, y_v,
                    method, fit_params, fit_funcs, plot_funcs,
                    viz_params, n_pts, line_configs, metrics_entries
                )

        any_drawn = True

    if not any_drawn:
        st.error("No lines could be plotted.")
        plt.close(fig_viz)
        return

    # ── Build metrics box ────────────────────────────────────────────────────
    m_text = None
    if metrics_entries:
        if is_parametric:
            if len(metrics_entries) == 1:
                e = metrics_entries[0]
                m_text = (f"Fit Score: {e['fit_score']:.1f}/100\n"
                          f"Avg Dist: {e['avg_distance']:.4f}\n"
                          f"NRMSE: {e['nrmse']:.2f}%\n"
                          f"Smoothness: {e['smoothness']:.6f}")
            else:
                lines_txt = []
                for e in metrics_entries:
                    lines_txt.append(f"{e['name']}: Score={e['fit_score']:.1f}, "
                                     f"Smooth={e['smoothness']:.4f}")
                m_text = "\n".join(lines_txt)
        else:
            if len(metrics_entries) == 1:
                m_text = f"R² = {metrics_entries[0]['r2']:.5f}"
            else:
                m_text = "\n".join(f"{e['name']}: R²={e['r2']:.4f}" for e in metrics_entries)
        if sm_method != 'None':
            m_text = (m_text or "") + f"\nPost-smooth: {sm_method}"

    apply_plot_customizations(fig_viz, ax_viz, viz_params, metrics_text=m_text)

    # ── Summary line ─────────────────────────────────────────────────────────
    smooth_info = ""
    if sm_method == "Moving Average":
        smooth_info = f" | Moving Avg w={viz_params.get('post_smooth_window', 11)}"
    elif sm_method == "Gaussian":
        smooth_info = f" | Gaussian σ={viz_params.get('post_smooth_sigma', 10):.0f}"
    elif sm_method == "Spline Resample":
        smooth_info = f" | Spline s={viz_params.get('post_smooth_spline_s', 0.1):.2f}"

    mode_label = f"Parametric: {method}" if is_parametric else method
    st.write(f"**{mode_label}** | {len(line_configs)} line(s) | {n_pts} pts resolution{smooth_info}")

    st.pyplot(fig_viz)
    show_export_button(fig_viz, viz_params,
                       filename_stem=f"custom_plot_{method.lower().replace(' ', '_')}")
    plt.close(fig_viz)


# ── Internal rendering helpers ────────────────────────────────────────────────

def _render_functional_line(ax, cfg, x_v, y_v, method, fit_params,
                             fit_funcs, plot_funcs, viz_params, n_pts,
                             line_configs, metrics_entries):
    """Fit a functional model and draw the line on ax."""
    try:
        coeffs_v, r2_v, desc_v = fit_funcs[method](x_v, y_v, **fit_params)
    except Exception as e:
        st.warning(f"Line '{cfg['name']}': fit failed — {e}")
        return

    if coeffs_v is None:
        st.warning(f"Line '{cfg['name']}': {desc_v}")
        return

    metrics_entries.append({'name': cfg['name'], 'r2': r2_v})

    # Extract rendered curve from temp figure
    try:
        fig_tmp = plot_funcs[method](x_v, y_v, coeffs_v, method, fit_params)
        ax_tmp  = fig_tmp.axes[0]
        line_xd, line_yd, line_label = None, None, desc_v
        for artist in ax_tmp.get_lines():
            xd_raw = np.array(artist.get_xdata())
            yd_raw = np.array(artist.get_ydata())
            if len(xd_raw) >= 2:
                xi = np.linspace(float(xd_raw.min()), float(xd_raw.max()), n_pts)
                yi = np.interp(xi, xd_raw, yd_raw)
                line_xd, line_yd = xi, yi
                line_label = artist.get_label() or desc_v
                break
        plt.close(fig_tmp)
    except Exception as e:
        st.warning(f"Line '{cfg['name']}': could not extract curve — {e}")
        return

    if line_xd is None:
        return

    line_xd, line_yd = smooth_rendered_line(line_xd, line_yd, viz_params)

    label = (f"{cfg['name']} ({desc_v}, R²={r2_v:.3f})"
             if len(line_configs) > 1 else line_label)
    _draw_line_on_ax(ax, line_xd, line_yd, label, cfg, viz_params)


def _render_parametric_line(ax, cfg, x_v, y_v, fit_params, viz_params,
                             n_pts, line_configs, metrics_entries):
    """Fit a parametric model and draw the curve on ax."""
    from parametric_modes import generate_parametric_data, calculate_fit_metrics

    # Build a single-line list for generate_parametric_data
    dummy_line = [(cfg['name'], x_v, y_v, False, False)]
    p = dict(fit_params)
    p['n_points'] = n_pts

    try:
        results = generate_parametric_data(dummy_line, p)
    except Exception as e:
        st.warning(f"Line '{cfg['name']}': parametric fit failed — {e}")
        return

    if not results:
        return

    _, xs, ys, err = results[0]
    if err or xs is None:
        st.warning(f"Line '{cfg['name']}': {err or 'no result'}")
        return

    # Apply post-fit visual smoothing (only meaningful for non-exact parametric)
    xs_s, ys_s = smooth_rendered_line(np.array(xs), np.array(ys), viz_params)

    # Compute metrics
    metrics = calculate_fit_metrics(x_v, y_v, xs_s, ys_s)
    metrics['name'] = cfg['name']
    metrics_entries.append(metrics)

    method = fit_params.get('sub_mode', 'Parametric')
    label = (f"{cfg['name']} ({method}, Score={metrics['fit_score']:.1f})"
             if len(line_configs) > 1 else f"{method} (Score={metrics['fit_score']:.1f})")
    _draw_line_on_ax(ax, xs_s, ys_s, label, cfg, viz_params)


def _draw_line_on_ax(ax, x, y, label, cfg, viz_params):
    """Apply all line styling and draw on ax."""
    plot_kw = dict(
        color=cfg['line_color'],
        lw=viz_params['line_width'],
        ls=viz_params['line_style'],
        alpha=viz_params.get('line_alpha', 1.0),
        label=label,
        zorder=int(viz_params.get('line_zorder', 5)),
    )
    show_m = viz_params.get('show_markers', 'None')
    if show_m in ("All points", "Every N points"):
        plot_kw['marker']          = viz_params.get('marker', 'o')
        plot_kw['markersize']      = viz_params.get('marker_size', 6)
        plot_kw['markerfacecolor'] = cfg['line_color']
        plot_kw['markeredgecolor'] = viz_params.get('marker_edge_color', '#ffffff')
        plot_kw['markeredgewidth'] = viz_params.get('marker_edge_width', 1.0)
        if show_m == "Every N points":
            plot_kw['markevery'] = int(viz_params.get('marker_every', 10))
    ax.plot(x, y, **plot_kw)


# ── Apply function ────────────────────────────────────────────────────────────

def apply_plot_customizations(fig, ax, params, r2=None, metrics_text=None):
    """
    Applies all visual customizations to an existing (fig, ax) pair.
    """
    ff = params.get('font_family', 'sans-serif')
    plt.rcParams['font.family'] = ff

    fig.patch.set_facecolor(params.get('fig_bg_color', params.get('bg_color', '#ffffff')))
    fs = params.get('fig_size')
    if fs:
        fig.set_size_inches(fs)
    fig.set_dpi(params.get('dpi', 150))

    ax.set_facecolor(params.get('bg_color', '#ffffff'))

    x_scale = params.get('x_scale', 'linear')
    y_scale = params.get('y_scale', 'linear')
    try:
        if x_scale == 'symlog':
            ax.set_xscale('symlog', linthresh=params.get('x_sym_linthresh', 1.0))
        else:
            ax.set_xscale(x_scale)
    except Exception:
        ax.set_xscale('linear')
    try:
        if y_scale == 'symlog':
            ax.set_yscale('symlog', linthresh=params.get('y_sym_linthresh', 1.0))
        else:
            ax.set_yscale(y_scale)
    except Exception:
        ax.set_yscale('linear')

    x_min, x_max = params.get('x_min', 0.0), params.get('x_max', 0.0)
    y_min, y_max = params.get('y_min', 0.0), params.get('y_max', 0.0)
    cur_xlim = ax.get_xlim()
    cur_ylim = ax.get_ylim()
    new_xmin = x_min if x_min != 0.0 else cur_xlim[0]
    new_xmax = x_max if x_max != 0.0 else cur_xlim[1]
    new_ymin = y_min if y_min != 0.0 else cur_ylim[0]
    new_ymax = y_max if y_max != 0.0 else cur_ylim[1]
    if new_xmin != cur_xlim[0] or new_xmax != cur_xlim[1]:
        ax.set_xlim(new_xmin, new_xmax)
    if new_ymin != cur_ylim[0] or new_ymax != cur_ylim[1]:
        ax.set_ylim(new_ymin, new_ymax)
    if params.get('invert_x'):
        ax.invert_xaxis()
    if params.get('invert_y'):
        ax.invert_yaxis()
    if params.get('aspect_ratio', 'auto') != 'auto':
        ax.set_aspect(params['aspect_ratio'])

    axis_color = params.get('axis_color', '#000000')
    tick_width  = params.get('tick_width', 1.0)
    for side, spine in ax.spines.items():
        if side == 'top' and not params.get('show_top_spine', True):
            spine.set_visible(False)
        elif side == 'right' and not params.get('show_right_spine', True):
            spine.set_visible(False)
        else:
            spine.set_visible(True)
            spine.set_edgecolor(axis_color)
            spine.set_linewidth(tick_width)

    tick_dir = params.get('tick_direction', 'out')
    tick_len  = params.get('tick_length', 6)
    ax.tick_params(which='major', direction=tick_dir, length=tick_len,
                   width=tick_width, colors=axis_color,
                   labelsize=params.get('font_size', 11), labelcolor=axis_color)
    ax.tick_params(which='minor', direction=tick_dir,
                   length=max(2, tick_len // 2),
                   width=max(0.4, tick_width * 0.6), colors=axis_color)

    x_rot = params.get('x_tick_rotation', 0)
    y_rot = params.get('y_tick_rotation', 0)
    if x_rot:
        plt.setp(ax.get_xticklabels(), rotation=x_rot, ha='right')
    if y_rot:
        plt.setp(ax.get_yticklabels(), rotation=y_rot, ha='right')

    maj_x = params.get('major_x_step', 0.0)
    maj_y = params.get('major_y_step', 0.0)
    min_x = params.get('minor_x_step', 0.0)
    min_y = params.get('minor_y_step', 0.0)
    show_minor = params.get('show_minor_grid', False)

    if x_scale == 'linear':
        if maj_x and maj_x > 0:
            ax.xaxis.set_major_locator(MultipleLocator(maj_x))
        if min_x and min_x > 0:
            ax.xaxis.set_minor_locator(MultipleLocator(min_x))
        elif show_minor:
            ax.xaxis.set_minor_locator(AutoMinorLocator())
    elif x_scale == 'log':
        ax.xaxis.set_major_locator(LogLocator())

    if y_scale == 'linear':
        if maj_y and maj_y > 0:
            ax.yaxis.set_major_locator(MultipleLocator(maj_y))
        if min_y and min_y > 0:
            ax.yaxis.set_minor_locator(MultipleLocator(min_y))
        elif show_minor:
            ax.yaxis.set_minor_locator(AutoMinorLocator())
    elif y_scale == 'log':
        ax.yaxis.set_major_locator(LogLocator())

    grid_color = params.get('grid_color', '#cccccc')
    grid_ls    = LINE_STYLES.get(params.get('grid_linestyle', 'Solid'), '-')
    grid_lw    = params.get('grid_linewidth', 0.8)
    grid_alpha = params.get('grid_alpha', 0.7)

    ax.set_axisbelow(True)
    if params.get('show_grid', True):
        ax.grid(True, which='major', color=grid_color, linestyle=grid_ls,
                linewidth=grid_lw, alpha=grid_alpha, zorder=0)
    else:
        ax.grid(False)

    if show_minor:
        ax.minorticks_on()
        ax.grid(True, which='minor', color=grid_color, linestyle=':',
                linewidth=max(0.2, grid_lw * 0.45),
                alpha=params.get('minor_grid_alpha', 0.35), zorder=0)

    title = params.get('title', '')
    if title:
        ts = params.get('title_style', 'normal')
        ax.set_title(
            title,
            fontsize=params.get('title_size', 16),
            color=params.get('title_color', '#000000'),
            pad=params.get('title_pad', 10),
            fontfamily=ff,
            fontweight='bold' if 'bold' in ts else 'normal',
            fontstyle='italic' if 'italic' in ts else 'normal',
        )

    lkw = dict(fontsize=params.get('label_size', 13),
               color=params.get('label_color', '#000000'),
               fontfamily=ff)
    ax.set_xlabel(params.get('xlabel', 'X'), **lkw)
    ax.set_ylabel(params.get('ylabel', 'Y'), **lkw)

    if params.get('line_shadow', False):
        sw = params.get('shadow_width', 4)
        sc = params.get('shadow_color', '#888888')
        for artist in ax.get_lines():
            artist.set_path_effects([
                pe.withStroke(linewidth=artist.get_linewidth() + sw,
                              foreground=sc, alpha=0.45),
                pe.Normal()
            ])

    if params.get('fill_under_line', False):
        for artist in ax.get_lines():
            xd, yd = artist.get_xdata(), artist.get_ydata()
            if len(xd) > 1:
                ax.fill_between(
                    xd, yd,
                    alpha=params.get('fill_alpha', 0.2),
                    color=params.get('fill_color', '#ffcccc'),
                    zorder=int(params.get('line_zorder', 5)) - 1
                )
                break

    if params.get('hline_enabled', False):
        lbl = params.get('hline_label', '') or None
        ax.axhline(y=params.get('hline_y', 0.0),
                   color=params.get('hline_color', '#888888'),
                   linestyle=params.get('hline_style', '--'),
                   linewidth=params.get('hline_width', 1.0),
                   label=lbl, zorder=2)
    if params.get('vline_enabled', False):
        lbl = params.get('vline_label', '') or None
        ax.axvline(x=params.get('vline_x', 0.0),
                   color=params.get('vline_color', '#888888'),
                   linestyle=params.get('vline_style', '--'),
                   linewidth=params.get('vline_width', 1.0),
                   label=lbl, zorder=2)

    if params.get('show_r2_box', True) and (r2 is not None or metrics_text is not None):
        loc_coords = {
            "upper left":  (0.03, 0.97, 'top',    'left'),
            "upper right": (0.97, 0.97, 'top',    'right'),
            "lower left":  (0.03, 0.03, 'bottom', 'left'),
            "lower right": (0.97, 0.03, 'bottom', 'right'),
        }
        bx, by, bva, bha = loc_coords.get(
            params.get('r2_box_loc', 'upper left'), (0.03, 0.97, 'top', 'left'))
        text = metrics_text if metrics_text is not None else f"R² = {r2:.5f}"
        ax.text(
            bx, by, text,
            transform=ax.transAxes,
            fontsize=params.get('r2_box_fontsize', 9),
            verticalalignment=bva,
            horizontalalignment=bha,
            fontfamily=ff,
            color=params.get('axis_color', '#000000'),
            bbox=dict(boxstyle='round,pad=0.45',
                      facecolor=params.get('r2_box_bg', '#fffff0'),
                      edgecolor=params.get('axis_color', '#000000'),
                      alpha=0.85),
            zorder=10,
        )

    if params.get('show_legend', True):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            loc = params.get('legend_loc', 'best')
            leg_kw = dict(
                fontsize=params.get('legend_fontsize', 10),
                ncols=params.get('legend_ncol', 1),
                frameon=params.get('legend_frameon', True),
                framealpha=params.get('legend_alpha', 0.8),
                edgecolor=params.get('legend_edgecolor', '#cccccc'),
                facecolor=params.get('legend_facecolor', '#ffffff'),
                shadow=params.get('legend_shadow', False),
            )
            legend_title = params.get('legend_title', '')
            if legend_title:
                leg_kw['title'] = legend_title
            if loc == "outside right":
                ax.legend(handles, labels, bbox_to_anchor=(1.02, 1),
                          loc='upper left', **leg_kw)
            elif loc == "outside bottom":
                ax.legend(handles, labels, bbox_to_anchor=(0.5, -0.18),
                          loc='upper center', **leg_kw)
            else:
                ax.legend(handles, labels, loc=loc, **leg_kw)
    else:
        leg = ax.get_legend()
        if leg:
            leg.remove()

    if params.get('constrained_layout', False):
        fig.set_constrained_layout(True)
    elif params.get('tight_layout', True):
        try:
            fig.tight_layout()
        except Exception:
            pass
    else:
        fig.subplots_adjust(
            left=params.get('subplot_left', 0.08),
            right=params.get('subplot_right', 0.95),
            top=params.get('subplot_top', 0.92),
            bottom=params.get('subplot_bottom', 0.10),
        )


# ── Curve smoothing helper ────────────────────────────────────────────────────

def smooth_rendered_line(x, y, params):
    """
    Applies a post-fit visual smoothing pass to already-computed (x, y) curve arrays.
    Does NOT change the underlying model — only affects rendering.
    """
    method = params.get('post_smooth_method', 'None')
    if method == 'None' or len(x) < 5:
        return x, y

    preserve = params.get('post_smooth_preserve_endpoints', True)
    y_first, y_last = y[0], y[-1]

    if method == 'Moving Average':
        w = int(params.get('post_smooth_window', 11))
        w = max(3, w if w % 2 == 1 else w + 1)
        pad = w // 2
        y_pad = np.pad(y, pad, mode='reflect')
        kernel = np.ones(w) / w
        y_out = np.convolve(y_pad, kernel, mode='valid')[:len(y)]
        x_out = x

    elif method == 'Gaussian':
        from scipy.ndimage import gaussian_filter1d
        sigma = float(params.get('post_smooth_sigma', 10.0))
        y_out = gaussian_filter1d(y, sigma=sigma, mode='reflect')
        x_out = x

    elif method == 'Spline Resample':
        from scipy.interpolate import UnivariateSpline
        s_factor = float(params.get('post_smooth_spline_s', 0.1))
        s_scaled = s_factor * len(x) * float(np.var(y))
        try:
            spl = UnivariateSpline(x, y, s=s_scaled, k=3)
            x_out = np.linspace(x[0], x[-1], len(x))
            y_out = spl(x_out)
        except Exception:
            x_out, y_out = x, y
    else:
        return x, y

    if preserve and len(y_out) >= 2:
        y_out[0]  = y_first
        y_out[-1] = y_last

    return x_out, y_out


# ── Export helpers ────────────────────────────────────────────────────────────

def export_figure(fig, params):
    """
    Serialize the figure to a BytesIO buffer in the chosen format.
    Returns (buf, mime_type, file_extension).
    """
    fmt         = params.get('export_format', 'png')
    transparent = params.get('export_transparent', False)
    bbox        = params.get('export_bbox_inches', 'tight')
    dpi         = params.get('dpi', 150)

    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, transparent=transparent,
                bbox_inches=bbox if bbox == 'tight' else None)
    buf.seek(0)

    mime_map = {
        'png': 'image/png',
        'pdf': 'application/pdf',
        'svg': 'image/svg+xml',
        'eps': 'application/postscript',
    }
    return buf, mime_map.get(fmt, 'application/octet-stream'), fmt


def show_export_button(fig, params, filename_stem="plot"):
    """
    Renders a Streamlit download button for the current figure.
    """
    buf, mime, ext = export_figure(fig, params)
    st.download_button(
        label=f"Download plot as .{ext}",
        data=buf,
        file_name=f"{filename_stem}.{ext}",
        mime=mime,
    )
