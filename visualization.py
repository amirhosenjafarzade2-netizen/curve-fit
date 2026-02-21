# visualization.py
# Advanced plot customization module for the Curve Fitting Streamlit App
# Place this file in the same directory as app.py

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import MultipleLocator, AutoMinorLocator, LogLocator
import numpy as np
import io

# ── Preset themes ─────────────────────────────────────────────────────────────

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

# ── Default colours ────────────────────────────────────────────────────────────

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

# ── Method lists ───────────────────────────────────────────────────────────────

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

FUNCTIONAL_METHODS = [
    "Polynomial", "Exponential", "Logarithmic", "Compound Poly+Log",
    "Spline", "Savitzky-Golay", "LOWESS", "Exponential Smoothing",
    "Gaussian Smoothing", "Wavelet Denoising", "Random Forest",
]

ALL_VIZ_METHODS = FUNCTIONAL_METHODS + PARAMETRIC_METHODS


# ─────────────────────────────────────────────────────────────────────────────
# visualization_ui
# ─────────────────────────────────────────────────────────────────────────────

def visualization_ui(default_title="Curve Fit Plot"):
    """
    Renders all plot-appearance controls.
    Returns a dict of parameters consumed by apply_plot_customizations() and
    the rendering helpers.
    """
    st.subheader("Plot Appearance Settings")
    params = {}

    # ── Theme ─────────────────────────────────────────────────────────────────
    with st.expander("Theme Preset", expanded=True):
        theme_name = st.selectbox(
            "Apply a theme preset", list(THEMES.keys()), index=0,
            help="Quickly apply a coordinated colour scheme. 'Custom' = set every colour manually."
        )
        theme = THEMES[theme_name]

    def t(key, default):
        return theme.get(key, default) if theme else default

    # ── Figure size & layout ──────────────────────────────────────────────────
    with st.expander("Figure Size & Layout", expanded=False):
        size_label = st.selectbox("Figure size", list(FIGURE_SIZES.keys()), index=0)
        if size_label == "Custom":
            c1, c2 = st.columns(2)
            with c1: fw = st.number_input("Width (inches)", 4.0, 30.0, 10.0, 0.5)
            with c2: fh = st.number_input("Height (inches)", 2.0, 20.0, 6.0, 0.5)
            params['fig_size'] = (fw, fh)
        else:
            params['fig_size'] = FIGURE_SIZES[size_label]

        params['dpi']                = st.slider("DPI (display & export)", 72, 600, 150, step=1)
        params['tight_layout']       = st.checkbox("Auto tight layout", True)
        params['constrained_layout'] = st.checkbox("Constrained layout", False)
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
            params['title_color'] = st.color_picker("Title colour", t("title_color", "#000000"))
            params['title_style'] = st.selectbox("Title weight/style",
                                                  ["normal", "bold", "italic", "bold italic"])
            params['title_pad']   = st.slider("Title padding (pts)", 0, 30, 10)
        with col2:
            params['xlabel']      = st.text_input("X-axis label", value="X")
            params['ylabel']      = st.text_input("Y-axis label", value="Y")
            params['label_size']  = st.slider("Axis label font size", 6, 28, 13)
            params['label_color'] = st.color_picker("Axis label colour", t("label_color", "#000000"))
            params['font_family'] = st.selectbox("Font family",
                ["sans-serif", "serif", "monospace", "Arial", "Helvetica",
                 "DejaVu Sans", "Times New Roman", "Courier New", "Palatino"], index=0)
            params['font_size']   = st.slider("Tick label font size", 6, 24, 11)

    # ── Axis limits, scale & direction ────────────────────────────────────────
    with st.expander("Axis Limits, Scale & Direction", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**X Axis**")
            params['x_scale']  = st.selectbox("X scale", SCALE_OPTIONS, index=0, key="xs")
            params['x_min']    = st.number_input("X min (0 = auto)", value=0.0, format="%.6f", key="xmn")
            params['x_max']    = st.number_input("X max (0 = auto)", value=0.0, format="%.6f", key="xmx")
            params['invert_x'] = st.checkbox("Invert X axis", False)
            params['x_sym_linthresh'] = (
                st.number_input("symlog X threshold", value=1.0, format="%.4f")
                if params['x_scale'] == "symlog" else 1.0
            )
        with col2:
            st.markdown("**Y Axis**")
            params['y_scale']  = st.selectbox("Y scale", SCALE_OPTIONS, index=0, key="ys")
            params['y_min']    = st.number_input("Y min (0 = auto)", value=0.0, format="%.6f", key="ymn")
            params['y_max']    = st.number_input("Y max (0 = auto)", value=0.0, format="%.6f", key="ymx")
            params['invert_y'] = st.checkbox("Invert Y axis", False)
            params['y_sym_linthresh'] = (
                st.number_input("symlog Y threshold", value=1.0, format="%.4f")
                if params['y_scale'] == "symlog" else 1.0
            )
        params['aspect_ratio'] = st.selectbox("Aspect ratio", ["auto", "equal"], index=0)

    # ── Grid & ticks ──────────────────────────────────────────────────────────
    with st.expander("Grid & Ticks", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            params['show_grid'] = st.checkbox("Show major grid", True)
            if params['show_grid']:
                params['grid_linestyle'] = st.selectbox("Major grid style",
                                                         list(LINE_STYLES.keys()), index=0, key="gls")
                params['grid_linewidth'] = st.slider("Major grid width", 0.2, 3.0, 0.8, 0.1)
                params['grid_alpha']     = st.slider("Major grid alpha", 0.0, 1.0, 0.7, 0.05)
            else:
                params['grid_linestyle'] = "Solid"
                params['grid_linewidth'] = 0.8
                params['grid_alpha']     = 0.7
            params['grid_color']       = st.color_picker("Grid colour", t("grid_color", "#cccccc"))
            params['show_minor_grid']  = st.checkbox("Show minor grid", False) if params['show_grid'] else False
            params['minor_grid_alpha'] = (
                st.slider("Minor grid alpha", 0.0, 1.0, 0.35, 0.05)
                if params['show_minor_grid'] else 0.35
            )
        with col2:
            st.markdown("**Tick spacing** (0 = automatic)")
            params['major_x_step']    = st.number_input("Major X step", value=0.0, min_value=0.0, format="%.4f")
            params['major_y_step']    = st.number_input("Major Y step", value=0.0, min_value=0.0, format="%.4f")
            params['minor_x_step']    = st.number_input("Minor X step", value=0.0, min_value=0.0, format="%.4f")
            params['minor_y_step']    = st.number_input("Minor Y step", value=0.0, min_value=0.0, format="%.4f")
            params['axis_color']      = st.color_picker("Axis & tick colour", t("axis_color", "#000000"))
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
            params['line_color']  = st.color_picker("Line colour", t("line_color", "#d32f2f"))
            params['line_width']  = st.slider("Line width", 0.5, 8.0, 2.0, step=0.25)
            params['line_style']  = LINE_STYLES[
                st.selectbox("Line style", list(LINE_STYLES.keys()), index=0, key="lls")]
            params['line_alpha']  = st.slider("Line opacity", 0.1, 1.0, 1.0, 0.05)
            params['line_zorder'] = st.number_input("Draw order (zorder)", value=5, min_value=1, max_value=20)
        with col2:
            params['line_shadow'] = st.checkbox("Drop shadow on line", False)
            if params['line_shadow']:
                params['shadow_color'] = st.color_picker("Shadow colour", "#888888")
                params['shadow_width'] = st.slider("Shadow width (pts)", 1, 12, 4)
            else:
                params['shadow_color'] = "#888888"
                params['shadow_width'] = 4
            params['fill_under_line'] = st.checkbox("Fill area under fitted line", False)
            if params['fill_under_line']:
                params['fill_color'] = st.color_picker("Fill colour", "#ffcccc")
                params['fill_alpha'] = st.slider("Fill opacity", 0.05, 0.8, 0.2, 0.05)
            else:
                params['fill_color'] = "#ffcccc"
                params['fill_alpha'] = 0.2

    # ── Data points ───────────────────────────────────────────────────────────
    with st.expander("Data Points", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            params['data_point_color']  = st.color_picker("Marker fill colour", t("data_point_color", "#1976d2"))
            params['data_point_size']   = st.slider("Marker area (pts²)", 4, 300, 45, step=1)
            params['data_point_alpha']  = st.slider("Marker opacity", 0.1, 1.0, 0.85, 0.05)
            params['data_point_zorder'] = st.number_input("Marker draw order", value=3, min_value=1, max_value=20)
            mk_choice = st.selectbox("Marker shape", list(MARKER_DISPLAY.keys()), index=0)
            params['data_point_marker'] = MARKER_DISPLAY[mk_choice]
        with col2:
            params['data_edge_color'] = st.color_picker("Marker edge colour", "#ffffff")
            params['data_edge_width'] = st.slider("Marker edge width", 0.0, 3.0, 0.5, 0.1)
            params['show_errorbars']  = st.checkbox("Show error bars", False)
            if params['show_errorbars']:
                params['errorbar_capsize']   = st.slider("Cap size", 0, 15, 4)
                params['errorbar_color']     = st.color_picker("Error bar colour", "#555555")
                params['errorbar_linewidth'] = st.slider("Error bar width", 0.5, 3.0, 1.0, 0.1)
            else:
                params['errorbar_capsize']   = 4
                params['errorbar_color']     = "#555555"
                params['errorbar_linewidth'] = 1.0

    # ── Markers on fitted line ────────────────────────────────────────────────
    with st.expander("Markers on Fitted Line", expanded=False):
        params['show_markers'] = st.selectbox("Show markers on fitted line",
                                               ["None", "All points", "Every N points"], index=0)
        if params['show_markers'] != "None":
            col1, col2 = st.columns(2)
            with col1:
                mk2 = st.selectbox("Marker shape", list(MARKER_DISPLAY.keys()), index=0, key="fmk")
                params['marker']       = MARKER_DISPLAY[mk2]
                params['marker_size']  = st.slider("Marker size (fitted)", 3, 20, 6)
                params['marker_color'] = st.color_picker("Marker fill", "#d32f2f", key="fmc")
            with col2:
                params['marker_edge_color'] = st.color_picker("Marker edge", "#ffffff", key="fmec")
                params['marker_edge_width'] = st.slider("Marker edge width", 0.0, 3.0, 1.0, 0.1, key="fmew")
                if params['show_markers'] == "Every N points":
                    params['marker_every'] = st.number_input("Every N points", 1, 200, 10)
                else:
                    params['marker_every'] = 10
        else:
            params['marker']            = 'o'
            params['marker_size']       = 6
            params['marker_color']      = "#d32f2f"
            params['marker_edge_color'] = "#ffffff"
            params['marker_edge_width'] = 1.0
            params['marker_every']      = 10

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
                params['legend_fontsize'] = st.slider("Legend font size", 6, 24, 10)
                params['legend_title']    = st.text_input("Legend title", value="")
                params['legend_ncol']     = st.number_input("Columns", 1, 6, 1)
            with col2:
                params['legend_frameon']   = st.checkbox("Show frame", True)
                params['legend_alpha']     = st.slider("Background alpha", 0.0, 1.0, 0.8, 0.05)
                params['legend_edgecolor'] = st.color_picker("Frame colour", "#cccccc")
                params['legend_facecolor'] = st.color_picker("Background colour", "#ffffff", key="lgbg")
                params['legend_shadow']    = st.checkbox("Drop shadow", False)
            params['legend_use_display_names'] = st.checkbox(
                "Use custom display names in legend entries", True, key="leg_use_disp",
                help="Uses the display name you set per-line instead of the auto-generated fit description."
            )
            st.markdown("**Custom text box near legend**")
            params['legend_custom_text'] = st.text_area(
                "Text to display in a box next to the legend (leave empty to skip)",
                value="", key="leg_custom_text", height=80,
                help="Use \\n for line breaks. Displayed as a styled box on the plot, near the legend."
            ).replace('\\n', '\n')
            if params['legend_custom_text'].strip():
                lcol1, lcol2 = st.columns(2)
                with lcol1:
                    params['legend_custom_text_corner'] = st.selectbox(
                        "Box corner", ["upper left", "upper right", "lower left", "lower right"],
                        index=1, key="leg_ctxt_corner")
                    params['legend_custom_text_bg']     = st.color_picker("Box background", "#fffff0", key="leg_ctxt_bg")
                with lcol2:
                    params['legend_custom_text_fs']     = st.slider("Font size", 6, 18, 9, key="leg_ctxt_fs")
                    params['legend_custom_text_color']  = st.color_picker("Text colour", "#000000", key="leg_ctxt_fc")
                    params['legend_custom_text_alpha']  = st.slider("Box alpha", 0.1, 1.0, 0.88, 0.05, key="leg_ctxt_alpha")
            else:
                params['legend_custom_text_corner'] = "upper right"
                params['legend_custom_text_bg']     = "#fffff0"
                params['legend_custom_text_fs']     = 9
                params['legend_custom_text_color']  = "#000000"
                params['legend_custom_text_alpha']  = 0.88
        else:
            params['legend_loc']               = 'best'
            params['legend_fontsize']          = 10
            params['legend_title']             = ''
            params['legend_ncol']              = 1
            params['legend_frameon']           = True
            params['legend_alpha']             = 0.8
            params['legend_edgecolor']         = '#cccccc'
            params['legend_facecolor']         = '#ffffff'
            params['legend_shadow']            = False
            params['legend_use_display_names'] = True

    # ── Annotations & Reference Lines ─────────────────────────────────────────
    with st.expander("Annotations & Reference Lines", expanded=False):

        # Auto metrics box
        params['show_r2_box'] = st.checkbox("Show auto metrics box (R² / fit score)", True,
            help="Automatically populated with R² (functional) or fit scores (parametric).")
        if params['show_r2_box']:
            params['r2_box_loc']      = st.selectbox("Metrics box corner",
                                                       ["upper left", "upper right",
                                                        "lower left", "lower right"], index=0)
            params['r2_box_fontsize'] = st.slider("Metrics box font size", 6, 18, 9)
            params['r2_box_bg']       = st.color_picker("Metrics box background", "#fffff0")
        else:
            params['r2_box_loc']      = "upper left"
            params['r2_box_fontsize'] = 9
            params['r2_box_bg']       = "#fffff0"

        st.divider()
        st.markdown("**Quick annotation box**")
        params['annot_custom_text'] = st.text_area(
            "Write anything to display as a box on the plot (leave empty to skip)",
            value="", key="annot_custom_text", height=90,
            help="Use \\n for line breaks. Styled box placed on the plot axes."
        ).replace('\\n', '\n')
        if params['annot_custom_text'].strip():
            acol1, acol2 = st.columns(2)
            with acol1:
                params['annot_custom_corner'] = st.selectbox(
                    "Box corner", ["upper left", "upper right", "lower left", "lower right"],
                    index=0, key="annot_corner")
                params['annot_custom_bg']     = st.color_picker("Box background", "#e8f4f8", key="annot_bg")
            with acol2:
                params['annot_custom_fs']     = st.slider("Font size", 6, 18, 9, key="annot_fs")
                params['annot_custom_color']  = st.color_picker("Text colour", "#000000", key="annot_fc")
                params['annot_custom_alpha']  = st.slider("Box alpha", 0.1, 1.0, 0.88, 0.05, key="annot_alpha")
        else:
            params['annot_custom_corner'] = "upper left"
            params['annot_custom_bg']     = "#e8f4f8"
            params['annot_custom_fs']     = 9
            params['annot_custom_color']  = "#000000"
            params['annot_custom_alpha']  = 0.88

        st.divider()

        # ── Custom text annotation boxes ──────────────────────────────────────
        st.markdown("**Custom annotation boxes**")
        st.caption(
            "Write any text you want displayed in a box on the plot. "
            "Use `\\n` inside the text area for line breaks. "
            "You can also pull in auto-metrics and line names dynamically."
        )

        num_cboxes = int(st.number_input(
            "Number of custom annotation boxes", min_value=0, max_value=5, value=0, step=1,
            key="num_cboxes"
        ))
        params['custom_boxes'] = []

        for bi in range(num_cboxes):
            st.markdown(f"**Box {bi + 1}**")
            row1 = st.columns([3, 1, 1])
            with row1[0]:
                text_raw = st.text_area(
                    f"Box {bi+1} content",
                    value="", key=f"cbox_text_{bi}", height=90,
                    help="Plain text. Use \\n for newlines. Leave empty to build from dynamic options below."
                )
            with row1[1]:
                corner    = st.selectbox("Corner", ["upper left", "upper right",
                                                     "lower left", "lower right"],
                                          index=bi % 4, key=f"cbox_corner_{bi}")
                bg_col    = st.color_picker("Background", "#fffff0", key=f"cbox_bg_{bi}")
                alpha_box = st.slider("Box alpha", 0.1, 1.0, 0.88, 0.05, key=f"cbox_alpha_{bi}")
            with row1[2]:
                fs = st.slider("Font size", 6, 18, 9, key=f"cbox_fs_{bi}")
                fc = st.color_picker("Text colour", "#000000", key=f"cbox_fc_{bi}")

            row2 = st.columns(3)
            with row2[0]:
                inc_metrics = st.checkbox("Append auto metrics", False, key=f"cbox_inc_metrics_{bi}",
                                          help="Appends the R²/fit score block to this box.")
            with row2[1]:
                inc_names   = st.checkbox("Append line names", False, key=f"cbox_inc_names_{bi}",
                                          help="Lists each line's display name and its metric.")
            with row2[2]:
                inc_colors  = st.checkbox("Show colour swatch next to names", False,
                                          key=f"cbox_inc_colors_{bi}",
                                          help="Prefix each name with a coloured bullet (●).")

            if text_raw.strip() or inc_metrics or inc_names:
                params['custom_boxes'].append({
                    'text':        text_raw.replace('\\n', '\n'),
                    'corner':      corner,
                    'bg':          bg_col,
                    'fontsize':    fs,
                    'color':       fc,
                    'alpha':       alpha_box,
                    'inc_metrics': inc_metrics,
                    'inc_names':   inc_names,
                    'inc_colors':  inc_colors,
                })
            st.divider()

        # ── Reference lines ───────────────────────────────────────────────────
        st.markdown("**Horizontal reference line**")
        col1, col2 = st.columns(2)
        with col1:
            params['hline_enabled'] = st.checkbox("Add H-line", False)
            params['hline_y'] = (
                st.number_input("Y position", value=0.0, format="%.4f", key="hly")
                if params['hline_enabled'] else 0.0
            )
        with col2:
            if params['hline_enabled']:
                params['hline_color'] = st.color_picker("H-line colour", "#888888", key="hlc")
                params['hline_style'] = LINE_STYLES[
                    st.selectbox("H-line style", list(LINE_STYLES.keys()), index=1, key="hlls")]
                params['hline_width'] = st.slider("H-line width", 0.5, 4.0, 1.0, 0.25, key="hlw")
                params['hline_label'] = st.text_input("H-line label", value="", key="hll")
            else:
                params['hline_color'] = "#888888"; params['hline_style'] = "--"
                params['hline_width'] = 1.0;       params['hline_label'] = ""

        st.markdown("**Vertical reference line**")
        col1, col2 = st.columns(2)
        with col1:
            params['vline_enabled'] = st.checkbox("Add V-line", False)
            params['vline_x'] = (
                st.number_input("X position", value=0.0, format="%.4f", key="vlx")
                if params['vline_enabled'] else 0.0
            )
        with col2:
            if params['vline_enabled']:
                params['vline_color'] = st.color_picker("V-line colour", "#888888", key="vlc")
                params['vline_style'] = LINE_STYLES[
                    st.selectbox("V-line style", list(LINE_STYLES.keys()), index=1, key="vlls")]
                params['vline_width'] = st.slider("V-line width", 0.5, 4.0, 1.0, 0.25, key="vlw")
                params['vline_label'] = st.text_input("V-line label", value="", key="vll")
            else:
                params['vline_color'] = "#888888"; params['vline_style'] = "--"
                params['vline_width'] = 1.0;       params['vline_label'] = ""

    # ── Line Name Labels ──────────────────────────────────────────────────────
    with st.expander("Line Name Labels on Plot", expanded=False):
        st.markdown(
            "Draws a floating name label **directly on or beside each fitted curve**, "
            "independent of the legend. The display name set in the Line Selection table is used."
        )

        st.markdown("**Custom line name box**")
        params['linename_custom_text'] = st.text_area(
            "Write anything to display as a box in this section on the plot (leave empty to skip)",
            value="", key="linename_custom_text", height=80,
            help="Use \\n for line breaks. Shown as a styled text box on the plot."
        ).replace('\\n', '\n')
        if params['linename_custom_text'].strip():
            lncol1, lncol2 = st.columns(2)
            with lncol1:
                params['linename_custom_corner'] = st.selectbox(
                    "Box corner", ["upper left", "upper right", "lower left", "lower right"],
                    index=3, key="lnbox_corner")
                params['linename_custom_bg']     = st.color_picker("Box background", "#fff8e1", key="lnbox_bg")
            with lncol2:
                params['linename_custom_fs']     = st.slider("Font size", 6, 18, 9, key="lnbox_fs")
                params['linename_custom_color']  = st.color_picker("Text colour", "#000000", key="lnbox_fc")
                params['linename_custom_alpha']  = st.slider("Box alpha", 0.1, 1.0, 0.88, 0.05, key="lnbox_alpha")
        else:
            params['linename_custom_corner'] = "lower right"
            params['linename_custom_bg']     = "#fff8e1"
            params['linename_custom_fs']     = 9
            params['linename_custom_color']  = "#000000"
            params['linename_custom_alpha']  = 0.88

        st.divider()
        params['linelabel_enabled'] = st.checkbox("Enable on-curve line name labels", False)

        if params['linelabel_enabled']:
            col1, col2 = st.columns(2)
            with col1:
                params['linelabel_position'] = st.selectbox(
                    "Label position",
                    ["Above line", "Below line",
                     "Middle of line (gap in curve)", "Right end of line"],
                    index=3,
                    help=(
                        "**Above / Below**: label appears at the curve midpoint, offset vertically.\n"
                        "**Middle (gap)**: a blank segment is cut from the centre of the line and "
                        "the name is written inside it.\n"
                        "**Right end**: label appears just past the last point of the curve."
                    )
                )
                params['linelabel_fontsize']        = st.slider("Label font size", 6, 24, 10, key="lnlfs")
                params['linelabel_color']           = st.color_picker("Label colour (global default)",
                                                                        "#000000", key="lnlc")
                params['linelabel_use_line_color']  = st.checkbox(
                    "Match label colour to its line colour", True, key="lnl_usecol")
            with col2:
                params['linelabel_distance'] = st.slider(
                    "Vertical offset (fraction of Y range)", 0.0, 0.20, 0.02, 0.005, key="lnldist",
                    help="How far above/below the curve the label floats (Above/Below modes)."
                )
                params['linelabel_gap_frac'] = st.slider(
                    "Gap width (fraction of curve length)", 0.02, 0.50, 0.14, 0.01, key="lnlgap",
                    help="Fraction of the curve blanked out for the Middle-gap label."
                )
                params['linelabel_fontweight'] = st.selectbox(
                    "Font weight", ["normal", "bold"], index=0, key="lnlfw")
                params['linelabel_fontstyle']  = st.selectbox(
                    "Font style",  ["normal", "italic"], index=0, key="lnlfs2")
                params['linelabel_show_in_legend']    = st.checkbox(
                    "Also show label in legend", True, key="lnl_in_leg")
                params['linelabel_show_in_custombox'] = st.checkbox(
                    "Let custom boxes append line names", True, key="lnl_in_box")
        else:
            params['linelabel_position']           = "Right end of line"
            params['linelabel_fontsize']           = 10
            params['linelabel_color']              = "#000000"
            params['linelabel_use_line_color']     = True
            params['linelabel_distance']           = 0.02
            params['linelabel_gap_frac']           = 0.14
            params['linelabel_fontweight']         = "normal"
            params['linelabel_fontstyle']          = "normal"
            params['linelabel_show_in_legend']     = True
            params['linelabel_show_in_custombox']  = True

    # ── Curve Smoothing ───────────────────────────────────────────────────────
    with st.expander("Curve Smoothing (fitted line rendering)", expanded=False):
        st.markdown(
            "Controls the **rendered appearance** of fitted lines — "
            "independent of the underlying model."
        )
        col1, col2 = st.columns(2)
        with col1:
            params['curve_n_points']     = st.slider("Curve resolution (points)", 50, 2000, 500, step=50)
            params['post_smooth_method'] = st.selectbox(
                "Post-fit line smoothing",
                ["None", "Moving Average", "Gaussian", "Spline Resample"], index=0)
        with col2:
            if params['post_smooth_method'] != "None":
                if params['post_smooth_method'] == "Moving Average":
                    params['post_smooth_window'] = st.slider("Window size (pts)", 3, 201, 11, step=2)
                    if params['post_smooth_window'] % 2 == 0:
                        params['post_smooth_window'] += 1
                    params['post_smooth_sigma']    = 1.0
                    params['post_smooth_spline_s'] = 0.0
                elif params['post_smooth_method'] == "Gaussian":
                    params['post_smooth_sigma']    = st.slider("Gaussian sigma (pts)", 1.0, 100.0, 10.0, 1.0)
                    params['post_smooth_window']   = 5
                    params['post_smooth_spline_s'] = 0.0
                elif params['post_smooth_method'] == "Spline Resample":
                    params['post_smooth_spline_s'] = st.slider("Spline smoothing factor", 0.0, 1.0, 0.1, 0.01)
                    params['post_smooth_window']   = 5
                    params['post_smooth_sigma']    = 1.0
                params['post_smooth_preserve_endpoints'] = st.checkbox("Preserve endpoints", True)
            else:
                params['post_smooth_window']             = 5
                params['post_smooth_sigma']              = 1.0
                params['post_smooth_spline_s']           = 0.0
                params['post_smooth_preserve_endpoints'] = True

    # ── Export ────────────────────────────────────────────────────────────────
    with st.expander("Export Settings", expanded=False):
        params['export_format']      = st.selectbox("File format", EXPORT_FORMATS, index=0)
        params['export_transparent'] = st.checkbox("Transparent background (PNG/SVG)", False)
        params['export_bbox_inches'] = st.selectbox("Bounding box on save", ["tight", "standard"], index=0)

    return params


# ─────────────────────────────────────────────────────────────────────────────
# render_plot_customization_mode
# ─────────────────────────────────────────────────────────────────────────────

def render_plot_customization_mode(lines, lines_param, fit_funcs, plot_funcs):
    """
    Full rendering logic for the Plot Customization mode.
    Supports both functional (Polynomial, Spline …) and parametric methods.
    """
    from parametric_modes import generate_parametric_data
    from random_forest import random_forest_ui

    st.markdown(
        "Choose a fitting method (functional **or** parametric), customise the plot appearance, "
        "then select one or more lines to render together on a single graph."
    )

    # ── Method selection ──────────────────────────────────────────────────────
    method_category = st.radio(
        "Method category",
        ["Functional (curve fit)", "Parametric (non-functional curves)"],
        horizontal=True, key="viz_cat"
    )
    is_parametric  = method_category.startswith("Parametric")
    fit_params     = {}
    min_points_viz = 3

    if is_parametric:
        method = st.selectbox("Choose Parametric Method", PARAMETRIC_METHODS, key="viz_param_method")
        st.markdown("---")
        st.markdown("**Parametric smoothing** — `0` = exact interpolation through every point.")
        smooth_mode = st.radio("Smoothness input mode",
                               ["Simple (0–10 scale)", "Raw s value (advanced)"],
                               horizontal=True, key="viz_param_smooth_mode")
        if smooth_mode == "Simple (0–10 scale)":
            fit_params['smoothness']        = st.slider("Smoothness", 0.0, 10.0, 0.0, 0.1, key="viz_param_smooth")
            fit_params['smoothness_simple'] = True
        else:
            fit_params['smoothness']        = st.number_input("Raw s value", min_value=0.0, value=0.0,
                                                               step=0.5, format="%.2f", key="viz_param_raw_s")
            fit_params['smoothness_simple'] = False
        fit_params['n_points']  = st.number_input("Smoothed points per line", 10, 2000, 300, 10, key="viz_param_npts")
        fit_params['sub_mode']  = method
        min_points_viz          = 2
    else:
        method = st.selectbox("Choose Functional Fitting Method", FUNCTIONAL_METHODS, key="viz_method")
        if method == "Polynomial":
            fit_params['degree'] = st.number_input("Polynomial Degree", 1, 10, 2, key="viz_deg")
            min_points_viz       = fit_params['degree'] + 1
        elif method == "Spline":
            fit_params['degree'] = st.number_input("Spline Degree (1-5)", 1, 5, 3, key="viz_spldeg")
            min_points_viz       = fit_params['degree'] + 1
        elif method == "Savitzky-Golay":
            fit_params['window']    = st.number_input("Window length (odd ≥3)", 3, 101, 5, step=2, key="viz_win")
            fit_params['polyorder'] = st.number_input("Polynomial order", 0, 5, 2, key="viz_po")
            min_points_viz          = fit_params['window']
        elif method == "LOWESS":
            fit_params['frac']  = st.slider("LOWESS fraction", 0.1, 1.0, 0.3, 0.05, key="viz_frac")
        elif method == "Exponential Smoothing":
            fit_params['alpha'] = st.slider("Alpha", 0.0, 1.0, 0.5, 0.05, key="viz_alpha")
        elif method == "Gaussian Smoothing":
            fit_params['sigma'] = st.number_input("Sigma", 0.1, 10.0, 1.0, 0.1, key="viz_sigma")
        elif method == "Wavelet Denoising":
            fit_params['wavelet']   = st.selectbox("Wavelet", ['db4', 'haar', 'sym4', 'coif1'], key="viz_wav")
            fit_params['level']     = st.number_input("Level", 1, 5, 1, key="viz_lvl")
            fit_params['threshold'] = st.slider("Threshold", 0.0, 1.0, 0.1, 0.05, key="viz_thr")
        elif method == "Random Forest":
            fit_params = random_forest_ui()

    st.markdown("---")

    # ── Appearance controls ───────────────────────────────────────────────────
    viz_params = visualization_ui(default_title="Curve Fit Plot")
    st.markdown("---")

    # ── Line selection table ──────────────────────────────────────────────────
    st.subheader("Line Selection")
    st.caption(
        "Set a **display name** for each line — used as label on the plot, in the legend, "
        "and in annotation boxes. Leave blank to keep the original name. "
        "The colour swatch on the right shows the assigned line colour and style."
    )

    source_lines = lines_param if is_parametric else lines
    line_names   = [l[0] for l in source_lines]
    include_all  = st.checkbox("Include all lines", value=True, key="viz_include_all")

    # Header row
    hcols = st.columns([2, 2, 1, 1, 1, 1, 1, 1])
    for col, hdr in zip(hcols, [
        "**Line name**", "**Display name**", "**Include**",
        "**Line colour**", "**Point colour**", "**Show fit**", "**Show pts**", "**Style preview**"
    ]):
        col.markdown(hdr)
    st.divider()

    line_configs = []
    for i, name in enumerate(line_names):
        default_lc = DEFAULT_LINE_COLORS[i  % len(DEFAULT_LINE_COLORS)]
        default_pc = DEFAULT_POINT_COLORS[i % len(DEFAULT_POINT_COLORS)]
        row = st.columns([2, 2, 1, 1, 1, 1, 1, 1])

        row[0].markdown(f"**{name}**")
        display_name = row[1].text_input("", value=name, key=f"viz_dn_{i}",
                                          label_visibility="collapsed",
                                          placeholder="display name")
        included  = row[2].checkbox("", value=include_all, key=f"viz_inc_{i}",
                                    label_visibility="collapsed")
        lc        = row[3].color_picker("", default_lc, key=f"viz_lc_{i}",
                                        label_visibility="collapsed")
        pc        = row[4].color_picker("", default_pc, key=f"viz_pc_{i}",
                                        label_visibility="collapsed")
        show_fit  = row[5].checkbox("", value=True,  key=f"viz_sf_{i}",
                                    label_visibility="collapsed")
        show_pts  = row[6].checkbox("", value=True,  key=f"viz_sp_{i}",
                                    label_visibility="collapsed")

        # Style preview cell: show the line's colour hex + dash pattern as small text
        ls_symbol = viz_params.get('line_style', '-')
        ls_name   = {v: k for k, v in LINE_STYLES.items()}.get(ls_symbol, 'Solid')
        row[7].markdown(
            f"<span style='color:{lc};font-size:18px;font-weight:bold;'>━━</span> "
            f"<span style='font-size:10px;color:#666;'>{ls_name}</span>",
            unsafe_allow_html=True
        )

        if included:
            line_configs.append({
                'name':         name,
                'display_name': display_name.strip() or name,
                'line_color':   lc,
                'point_color':  pc,
                'show_points':  show_pts,
                'show_fit':     show_fit,
            })

    if not line_configs:
        st.info("Select at least one line to render.")
        return

    if not st.button("Render Customised Plot"):
        return

    # ── Render ────────────────────────────────────────────────────────────────
    n_pts     = int(viz_params.get('curve_n_points', 500))
    sm_method = viz_params.get('post_smooth_method', 'None')
    fs        = viz_params.get('fig_size', (10, 6))

    fig_viz, ax_viz = plt.subplots(figsize=fs)

    # drawn_lines: list of (display_name, x_arr, y_arr, line_color)
    drawn_lines     = []
    metrics_entries = []   # dicts with name/display_name/r2 or fit_score etc.
    any_drawn       = False

    for cfg in line_configs:
        target = next((l for l in source_lines if l[0] == cfg['name']), None)
        if target is None:
            st.warning(f"Line '{cfg['name']}' not found, skipping.")
            continue

        x_v = np.array(target[1])
        y_v = np.array(target[2])

        if len(x_v) < min_points_viz:
            st.warning(f"Line '{cfg['name']}': not enough points for {method} "
                       f"(need {min_points_viz}), skipping.")
            continue

        # Data points
        if cfg['show_points']:
            ax_viz.scatter(
                x_v, y_v,
                color=cfg['point_color'],
                s=viz_params.get('data_point_size', 45),
                alpha=viz_params.get('data_point_alpha', 0.85),
                marker=viz_params.get('data_point_marker', 'o'),
                edgecolors=viz_params.get('data_edge_color', '#ffffff'),
                linewidths=viz_params.get('data_edge_width', 0.5),
                label=f"{cfg['display_name']} (data)",
                zorder=int(viz_params.get('data_point_zorder', 3)),
            )

        # Fitted curve
        if cfg['show_fit']:
            if is_parametric:
                result = _render_parametric_line(
                    ax_viz, cfg, x_v, y_v,
                    fit_params, viz_params, n_pts,
                    line_configs, metrics_entries
                )
            else:
                result = _render_functional_line(
                    ax_viz, cfg, x_v, y_v,
                    method, fit_params, fit_funcs, plot_funcs,
                    viz_params, n_pts, line_configs, metrics_entries
                )
            if result is not None:
                drawn_lines.append((cfg['display_name'], result[0], result[1], cfg['line_color']))

        any_drawn = True

    if not any_drawn:
        st.error("No lines could be plotted.")
        plt.close(fig_viz)
        return

    # On-curve line-name labels
    if viz_params.get('linelabel_enabled', False) and drawn_lines:
        _apply_line_labels(ax_viz, drawn_lines, viz_params)

    # Auto metrics text
    auto_metrics_text = _build_metrics_text(metrics_entries, is_parametric, sm_method)

    # Standard axes / legend / metrics box customisation
    apply_plot_customizations(fig_viz, ax_viz, viz_params, metrics_text=auto_metrics_text)

    # User-defined custom annotation boxes (drawn after tight_layout)
    _apply_custom_boxes(ax_viz, viz_params, metrics_entries, auto_metrics_text,
                        line_configs, is_parametric)

    # Summary line
    smooth_info = _smooth_info_str(sm_method, viz_params)
    mode_label  = f"Parametric: {method}" if is_parametric else method
    st.write(f"**{mode_label}** | {len(line_configs)} line(s) | {n_pts} pts{smooth_info}")

    st.pyplot(fig_viz)
    show_export_button(fig_viz, viz_params,
                       filename_stem=f"custom_plot_{method.lower().replace(' ', '_')}")
    plt.close(fig_viz)


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _render_functional_line(ax, cfg, x_v, y_v, method, fit_params,
                             fit_funcs, plot_funcs, viz_params, n_pts,
                             line_configs, metrics_entries):
    """Fit, draw, and return (x_arr, y_arr) — or None on failure."""
    try:
        coeffs_v, r2_v, desc_v = fit_funcs[method](x_v, y_v, **fit_params)
    except Exception as e:
        st.warning(f"Line '{cfg['name']}': fit failed — {e}")
        return None
    if coeffs_v is None:
        st.warning(f"Line '{cfg['name']}': {desc_v}")
        return None

    metrics_entries.append({'name': cfg['name'], 'display_name': cfg['display_name'], 'r2': r2_v})

    try:
        fig_tmp = plot_funcs[method](x_v, y_v, coeffs_v, method, fit_params)
        ax_tmp  = fig_tmp.axes[0]
        line_xd = line_yd = None
        line_label = desc_v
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
        return None

    if line_xd is None:
        return None

    line_xd, line_yd = smooth_rendered_line(line_xd, line_yd, viz_params)

    use_dn = viz_params.get('legend_use_display_names', True)
    if use_dn:
        leg_lbl = (f"{cfg['display_name']} ({desc_v}, R²={r2_v:.3f})"
                   if len(line_configs) > 1 else cfg['display_name'])
    else:
        leg_lbl = line_label

    _draw_line_on_ax(ax, line_xd, line_yd, leg_lbl, cfg, viz_params)
    return (line_xd, line_yd)


def _render_parametric_line(ax, cfg, x_v, y_v, fit_params, viz_params,
                             n_pts, line_configs, metrics_entries):
    """Fit parametric, draw, and return (x_arr, y_arr) — or None on failure."""
    from parametric_modes import generate_parametric_data, calculate_fit_metrics

    dummy = [(cfg['name'], x_v, y_v, False, False)]
    p     = dict(fit_params);  p['n_points'] = n_pts
    try:
        results = generate_parametric_data(dummy, p)
    except Exception as e:
        st.warning(f"Line '{cfg['name']}': parametric fit failed — {e}")
        return None
    if not results:
        return None

    _, xs, ys, err = results[0]
    if err or xs is None:
        st.warning(f"Line '{cfg['name']}': {err or 'no result'}")
        return None

    xs_s, ys_s = smooth_rendered_line(np.array(xs), np.array(ys), viz_params)
    metrics = calculate_fit_metrics(x_v, y_v, xs_s, ys_s)
    metrics['name']         = cfg['name']
    metrics['display_name'] = cfg['display_name']
    metrics_entries.append(metrics)

    sub_method = fit_params.get('sub_mode', 'Parametric')
    use_dn     = viz_params.get('legend_use_display_names', True)
    dn         = cfg['display_name'] if use_dn else sub_method
    leg_lbl    = (f"{dn} ({sub_method}, Score={metrics['fit_score']:.1f})"
                  if len(line_configs) > 1 else f"{dn} (Score={metrics['fit_score']:.1f})")

    _draw_line_on_ax(ax, xs_s, ys_s, leg_lbl, cfg, viz_params)
    return (xs_s, ys_s)


def _draw_line_on_ax(ax, x, y, label, cfg, viz_params):
    """Apply line styling and draw."""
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


def _apply_line_labels(ax, drawn_lines, viz_params):
    """Draw floating name labels directly on or beside each curve."""
    position   = viz_params.get('linelabel_position', 'Right end of line')
    fontsize   = viz_params.get('linelabel_fontsize', 10)
    base_color = viz_params.get('linelabel_color', '#000000')
    use_lc     = viz_params.get('linelabel_use_line_color', True)
    distance   = viz_params.get('linelabel_distance', 0.02)
    gap_frac   = viz_params.get('linelabel_gap_frac', 0.14)
    fontweight = viz_params.get('linelabel_fontweight', 'normal')
    fontstyle  = viz_params.get('linelabel_fontstyle', 'normal')

    ylim  = ax.get_ylim()
    y_rng = (ylim[1] - ylim[0]) if ylim[1] != ylim[0] else 1.0
    y_off = distance * y_rng

    xlim  = ax.get_xlim()
    x_rng = (xlim[1] - xlim[0]) if xlim[1] != xlim[0] else 1.0

    for display_name, x_arr, y_arr, line_color in drawn_lines:
        if x_arr is None or len(x_arr) < 2:
            continue
        color  = line_color if use_lc else base_color
        txt_kw = dict(
            fontsize=fontsize, color=color,
            fontweight=fontweight, fontstyle=fontstyle,
            clip_on=True, zorder=12
        )

        if position == "Above line":
            mid = len(x_arr) // 2
            ax.text(x_arr[mid], y_arr[mid] + y_off, display_name,
                    ha='center', va='bottom', **txt_kw)

        elif position == "Below line":
            mid = len(x_arr) // 2
            ax.text(x_arr[mid], y_arr[mid] - y_off, display_name,
                    ha='center', va='top', **txt_kw)

        elif position == "Middle of line (gap in curve)":
            n    = len(x_arr)
            half = int(n * gap_frac / 2)
            mid  = n // 2
            lo   = max(0, mid - half)
            hi   = min(n - 1, mid + half)
            # Overwrite the gap segment with the axes background colour
            bg = ax.get_facecolor()
            lw = viz_params.get('line_width', 2.0)
            ax.plot(x_arr[lo:hi+1], y_arr[lo:hi+1],
                    color=bg, lw=lw + 4, zorder=int(viz_params.get('line_zorder', 5)) + 1,
                    solid_capstyle='butt')
            ax.text(x_arr[mid], y_arr[mid], display_name,
                    ha='center', va='center', **txt_kw)

        elif position == "Right end of line":
            ax.text(x_arr[-1] + x_rng * 0.012, y_arr[-1], display_name,
                    ha='left', va='center', **txt_kw)


def _build_metrics_text(metrics_entries, is_parametric, sm_method):
    """Build the string for the auto R²/fit-score metrics box."""
    if not metrics_entries:
        return None

    if is_parametric:
        if len(metrics_entries) == 1:
            e   = metrics_entries[0]
            txt = (f"Fit Score: {e['fit_score']:.1f}/100\n"
                   f"Avg Dist: {e['avg_distance']:.4f}\n"
                   f"NRMSE: {e['nrmse']:.2f}%\n"
                   f"Smoothness: {e['smoothness']:.6f}")
        else:
            txt = "\n".join(
                f"{e['display_name']}: Score={e['fit_score']:.1f}, "
                f"Smooth={e['smoothness']:.4f}"
                for e in metrics_entries
            )
    else:
        if len(metrics_entries) == 1:
            txt = f"R² = {metrics_entries[0]['r2']:.5f}"
        else:
            txt = "\n".join(
                f"{e['display_name']}: R²={e['r2']:.4f}"
                for e in metrics_entries
            )

    if sm_method != 'None':
        txt += f"\nPost-smooth: {sm_method}"
    return txt


def _apply_custom_boxes(ax, viz_params, metrics_entries, auto_metrics_text,
                        line_configs, is_parametric):
    """Render all user-defined custom annotation boxes on ax."""
    custom_boxes = viz_params.get('custom_boxes', [])
    if not custom_boxes:
        return

    LOC = {
        "upper left":  (0.03, 0.97, 'top',    'left'),
        "upper right": (0.97, 0.97, 'top',    'right'),
        "lower left":  (0.03, 0.03, 'bottom', 'left'),
        "lower right": (0.97, 0.03, 'bottom', 'right'),
    }
    corner_count: dict = {}

    for box in custom_boxes:
        corner = box.get('corner', 'upper left')
        bx, by, bva, bha = LOC.get(corner, (0.03, 0.97, 'top', 'left'))

        # Offset successive boxes at the same corner so they don't overlap
        idx                = corner_count.get(corner, 0)
        corner_count[corner] = idx + 1
        sign = -1 if 'upper' in corner else 1
        by   = by + sign * idx * 0.20   # shift 20 % per extra box

        parts = []
        if box.get('text', '').strip():
            parts.append(box['text'])

        if box.get('inc_metrics') and auto_metrics_text:
            parts.append(auto_metrics_text)

        if box.get('inc_names') and metrics_entries:
            show_col = box.get('inc_colors', False)
            for e in metrics_entries:
                dn  = e.get('display_name', e['name'])
                if is_parametric:
                    metric_str = f"score={e['fit_score']:.1f}"
                else:
                    metric_str = f"R²={e['r2']:.4f}"
                bullet = "● " if show_col else "• "
                parts.append(f"{bullet}{dn}  {metric_str}")

        if not parts:
            continue

        ax.text(
            bx, by, "\n".join(parts),
            transform=ax.transAxes,
            fontsize=box.get('fontsize', 9),
            verticalalignment=bva,
            horizontalalignment=bha,
            color=box.get('color', '#000000'),
            bbox=dict(
                boxstyle='round,pad=0.5',
                facecolor=box.get('bg', '#fffff0'),
                edgecolor=box.get('color', '#000000'),
                alpha=box.get('alpha', 0.88),
            ),
            zorder=15,
            clip_on=False,
        )


def _render_simple_text_box(ax, params, text_key, corner_key, bg_key, fs_key, color_key, alpha_key, ff):
    """Render a single user-written text box on ax if the text is non-empty."""
    text = params.get(text_key, '').strip()
    if not text:
        return
    LOC = {
        "upper left":  (0.03, 0.97, 'top',    'left'),
        "upper right": (0.97, 0.97, 'top',    'right'),
        "lower left":  (0.03, 0.03, 'bottom', 'left'),
        "lower right": (0.97, 0.03, 'bottom', 'right'),
    }
    corner = params.get(corner_key, 'upper left')
    bx, by, bva, bha = LOC.get(corner, (0.03, 0.97, 'top', 'left'))
    ax.text(
        bx, by, text,
        transform=ax.transAxes,
        fontsize=params.get(fs_key, 9),
        verticalalignment=bva,
        horizontalalignment=bha,
        fontfamily=ff,
        color=params.get(color_key, '#000000'),
        bbox=dict(
            boxstyle='round,pad=0.5',
            facecolor=params.get(bg_key, '#fffff0'),
            edgecolor=params.get(color_key, '#000000'),
            alpha=params.get(alpha_key, 0.88),
        ),
        zorder=14,
        clip_on=False,
    )


def _smooth_info_str(sm_method, viz_params):
    if sm_method == "Moving Average":
        return f" | Moving Avg w={viz_params.get('post_smooth_window', 11)}"
    if sm_method == "Gaussian":
        return f" | Gaussian σ={viz_params.get('post_smooth_sigma', 10):.0f}"
    if sm_method == "Spline Resample":
        return f" | Spline s={viz_params.get('post_smooth_spline_s', 0.1):.2f}"
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# apply_plot_customizations
# ─────────────────────────────────────────────────────────────────────────────

def apply_plot_customizations(fig, ax, params, r2=None, metrics_text=None):
    """
    Applies all visual customisations to an existing (fig, ax) pair.

    Args:
        fig:          matplotlib Figure
        ax:           matplotlib Axes
        params:       dict from visualization_ui()
        r2:           optional float — shown in the auto metrics box
        metrics_text: optional str   — overrides r2 in the metrics box
    """
    ff = params.get('font_family', 'sans-serif')
    plt.rcParams['font.family'] = ff

    # Figure background & size
    fig.patch.set_facecolor(params.get('fig_bg_color', params.get('bg_color', '#ffffff')))
    if params.get('fig_size'):
        fig.set_size_inches(params['fig_size'])
    fig.set_dpi(params.get('dpi', 150))
    ax.set_facecolor(params.get('bg_color', '#ffffff'))

    # Axis scales
    for ax_char, scale_key, lt_key in [('x', 'x_scale', 'x_sym_linthresh'),
                                        ('y', 'y_scale', 'y_sym_linthresh')]:
        scale = params.get(scale_key, 'linear')
        try:
            if scale == 'symlog':
                getattr(ax, f'set_{ax_char}scale')('symlog', linthresh=params.get(lt_key, 1.0))
            else:
                getattr(ax, f'set_{ax_char}scale')(scale)
        except Exception:
            getattr(ax, f'set_{ax_char}scale')('linear')

    # Axis limits
    cur_xl, cur_yl = ax.get_xlim(), ax.get_ylim()
    x_min = params.get('x_min', 0.0); x_max = params.get('x_max', 0.0)
    y_min = params.get('y_min', 0.0); y_max = params.get('y_max', 0.0)
    new_xl = (x_min if x_min != 0.0 else cur_xl[0], x_max if x_max != 0.0 else cur_xl[1])
    new_yl = (y_min if y_min != 0.0 else cur_yl[0], y_max if y_max != 0.0 else cur_yl[1])
    if new_xl != cur_xl: ax.set_xlim(*new_xl)
    if new_yl != cur_yl: ax.set_ylim(*new_yl)
    if params.get('invert_x'): ax.invert_xaxis()
    if params.get('invert_y'): ax.invert_yaxis()
    if params.get('aspect_ratio', 'auto') != 'auto':
        ax.set_aspect(params['aspect_ratio'])

    # Spines
    axis_color = params.get('axis_color', '#000000')
    tick_width  = params.get('tick_width', 1.0)
    for side, spine in ax.spines.items():
        if side == 'top'   and not params.get('show_top_spine',   True): spine.set_visible(False)
        elif side == 'right' and not params.get('show_right_spine', True): spine.set_visible(False)
        else:
            spine.set_visible(True)
            spine.set_edgecolor(axis_color)
            spine.set_linewidth(tick_width)

    # Ticks
    tick_dir = params.get('tick_direction', 'out')
    tick_len  = params.get('tick_length', 6)
    ax.tick_params(which='major', direction=tick_dir, length=tick_len,
                   width=tick_width, colors=axis_color,
                   labelsize=params.get('font_size', 11), labelcolor=axis_color)
    ax.tick_params(which='minor', direction=tick_dir,
                   length=max(2, tick_len // 2),
                   width=max(0.4, tick_width * 0.6), colors=axis_color)
    if params.get('x_tick_rotation', 0):
        plt.setp(ax.get_xticklabels(), rotation=params['x_tick_rotation'], ha='right')
    if params.get('y_tick_rotation', 0):
        plt.setp(ax.get_yticklabels(), rotation=params['y_tick_rotation'], ha='right')

    # Tick locators
    x_scale    = params.get('x_scale', 'linear')
    y_scale    = params.get('y_scale', 'linear')
    show_minor = params.get('show_minor_grid', False)
    for axis_obj, scale, maj_s, min_s in [
        (ax.xaxis, x_scale, params.get('major_x_step', 0.0), params.get('minor_x_step', 0.0)),
        (ax.yaxis, y_scale, params.get('major_y_step', 0.0), params.get('minor_y_step', 0.0)),
    ]:
        if scale == 'linear':
            if maj_s and maj_s > 0: axis_obj.set_major_locator(MultipleLocator(maj_s))
            if min_s and min_s > 0: axis_obj.set_minor_locator(MultipleLocator(min_s))
            elif show_minor:        axis_obj.set_minor_locator(AutoMinorLocator())
        elif scale == 'log':
            axis_obj.set_major_locator(LogLocator())

    # Grid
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

    # Title
    if params.get('title', ''):
        ts = params.get('title_style', 'normal')
        ax.set_title(
            params['title'],
            fontsize=params.get('title_size', 16),
            color=params.get('title_color', '#000000'),
            pad=params.get('title_pad', 10),
            fontfamily=ff,
            fontweight='bold'  if 'bold'   in ts else 'normal',
            fontstyle='italic' if 'italic' in ts else 'normal',
        )

    # Axis labels
    lkw = dict(fontsize=params.get('label_size', 13),
               color=params.get('label_color', '#000000'), fontfamily=ff)
    ax.set_xlabel(params.get('xlabel', 'X'), **lkw)
    ax.set_ylabel(params.get('ylabel', 'Y'), **lkw)

    # Line shadow
    if params.get('line_shadow', False):
        sw, sc = params.get('shadow_width', 4), params.get('shadow_color', '#888888')
        for artist in ax.get_lines():
            artist.set_path_effects([
                pe.withStroke(linewidth=artist.get_linewidth() + sw, foreground=sc, alpha=0.45),
                pe.Normal()
            ])

    # Fill under line
    if params.get('fill_under_line', False):
        for artist in ax.get_lines():
            xd, yd = artist.get_xdata(), artist.get_ydata()
            if len(xd) > 1:
                ax.fill_between(xd, yd,
                                alpha=params.get('fill_alpha', 0.2),
                                color=params.get('fill_color', '#ffcccc'),
                                zorder=int(params.get('line_zorder', 5)) - 1)
                break

    # Reference lines
    if params.get('hline_enabled', False):
        ax.axhline(y=params.get('hline_y', 0.0),
                   color=params.get('hline_color', '#888888'),
                   linestyle=params.get('hline_style', '--'),
                   linewidth=params.get('hline_width', 1.0),
                   label=params.get('hline_label') or None, zorder=2)
    if params.get('vline_enabled', False):
        ax.axvline(x=params.get('vline_x', 0.0),
                   color=params.get('vline_color', '#888888'),
                   linestyle=params.get('vline_style', '--'),
                   linewidth=params.get('vline_width', 1.0),
                   label=params.get('vline_label') or None, zorder=2)

    # Auto metrics / R² box
    if params.get('show_r2_box', True) and (r2 is not None or metrics_text is not None):
        LOC = {
            "upper left":  (0.03, 0.97, 'top',    'left'),
            "upper right": (0.97, 0.97, 'top',    'right'),
            "lower left":  (0.03, 0.03, 'bottom', 'left'),
            "lower right": (0.97, 0.03, 'bottom', 'right'),
        }
        bx, by, bva, bha = LOC.get(params.get('r2_box_loc', 'upper left'),
                                    (0.03, 0.97, 'top', 'left'))
        text = metrics_text if metrics_text is not None else f"R² = {r2:.5f}"
        ax.text(bx, by, text, transform=ax.transAxes,
                fontsize=params.get('r2_box_fontsize', 9),
                verticalalignment=bva, horizontalalignment=bha,
                fontfamily=ff, color=params.get('axis_color', '#000000'),
                bbox=dict(boxstyle='round,pad=0.45',
                          facecolor=params.get('r2_box_bg', '#fffff0'),
                          edgecolor=params.get('axis_color', '#000000'),
                          alpha=0.85),
                zorder=10)

    # Legend
    if params.get('show_legend', True):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            loc    = params.get('legend_loc', 'best')
            leg_kw = dict(
                fontsize=params.get('legend_fontsize', 10),
                ncols=params.get('legend_ncol', 1),
                frameon=params.get('legend_frameon', True),
                framealpha=params.get('legend_alpha', 0.8),
                edgecolor=params.get('legend_edgecolor', '#cccccc'),
                facecolor=params.get('legend_facecolor', '#ffffff'),
                shadow=params.get('legend_shadow', False),
            )
            if params.get('legend_title', ''):
                leg_kw['title'] = params['legend_title']
            if loc == "outside right":
                ax.legend(handles, labels, bbox_to_anchor=(1.02, 1), loc='upper left', **leg_kw)
            elif loc == "outside bottom":
                ax.legend(handles, labels, bbox_to_anchor=(0.5, -0.18), loc='upper center', **leg_kw)
            else:
                ax.legend(handles, labels, loc=loc, **leg_kw)
    else:
        if ax.get_legend():
            ax.get_legend().remove()

    # ── Simple custom text boxes (Legend / Annotations / Line Name sections) ──
    _render_simple_text_box(ax, params, 'legend_custom_text',
                            'legend_custom_text_corner', 'legend_custom_text_bg',
                            'legend_custom_text_fs', 'legend_custom_text_color',
                            'legend_custom_text_alpha', ff)
    _render_simple_text_box(ax, params, 'annot_custom_text',
                            'annot_custom_corner', 'annot_custom_bg',
                            'annot_custom_fs', 'annot_custom_color',
                            'annot_custom_alpha', ff)
    _render_simple_text_box(ax, params, 'linename_custom_text',
                            'linename_custom_corner', 'linename_custom_bg',
                            'linename_custom_fs', 'linename_custom_color',
                            'linename_custom_alpha', ff)

    # Layout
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


# ─────────────────────────────────────────────────────────────────────────────
# Curve smoothing helper
# ─────────────────────────────────────────────────────────────────────────────

def smooth_rendered_line(x, y, params):
    """
    Post-fit visual smoothing pass on the rendered (x, y) arrays.
    Does NOT change the underlying model.
    """
    method = params.get('post_smooth_method', 'None')
    if method == 'None' or len(x) < 5:
        return x, y

    preserve        = params.get('post_smooth_preserve_endpoints', True)
    y_first, y_last = y[0], y[-1]

    if method == 'Moving Average':
        w     = max(3, int(params.get('post_smooth_window', 11)))
        if w % 2 == 0: w += 1
        pad   = w // 2
        y_out = np.convolve(np.pad(y, pad, mode='reflect'),
                            np.ones(w) / w, mode='valid')[:len(y)]
        x_out = x

    elif method == 'Gaussian':
        from scipy.ndimage import gaussian_filter1d
        y_out = gaussian_filter1d(y, sigma=float(params.get('post_smooth_sigma', 10.0)),
                                  mode='reflect')
        x_out = x

    elif method == 'Spline Resample':
        from scipy.interpolate import UnivariateSpline
        s_scaled = float(params.get('post_smooth_spline_s', 0.1)) * len(x) * float(np.var(y))
        try:
            spl   = UnivariateSpline(x, y, s=s_scaled, k=3)
            x_out = np.linspace(x[0], x[-1], len(x))
            y_out = spl(x_out)
        except Exception:
            x_out, y_out = x, y
    else:
        return x, y

    if preserve and len(y_out) >= 2:
        y_out[0] = y_first;  y_out[-1] = y_last

    return x_out, y_out


# ─────────────────────────────────────────────────────────────────────────────
# Export helpers
# ─────────────────────────────────────────────────────────────────────────────

def export_figure(fig, params):
    """Serialise figure to BytesIO. Returns (buf, mime_type, extension)."""
    fmt         = params.get('export_format', 'png')
    transparent = params.get('export_transparent', False)
    bbox        = params.get('export_bbox_inches', 'tight')
    dpi         = params.get('dpi', 150)
    buf         = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, transparent=transparent,
                bbox_inches=bbox if bbox == 'tight' else None)
    buf.seek(0)
    mime_map = {'png': 'image/png', 'pdf': 'application/pdf',
                'svg': 'image/svg+xml', 'eps': 'application/postscript'}
    return buf, mime_map.get(fmt, 'application/octet-stream'), fmt


def show_export_button(fig, params, filename_stem="plot"):
    """Renders a Streamlit download button for the current figure."""
    buf, mime, ext = export_figure(fig, params)
    st.download_button(
        label=f"Download plot as .{ext}",
        data=buf,
        file_name=f"{filename_stem}.{ext}",
        mime=mime,
    )
