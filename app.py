# app.py - Main Streamlit app for curve fitting
# Run with: streamlit run app.py
# Requirements: streamlit, pandas, numpy, scikit-learn, scipy, xlsxwriter, matplotlib, openpyxl, statsmodels, pywavelets
# Install via: pip install -r requirements.txt

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import random
from utils import suggest_best_method, fit_polynomial, fit_exponential, fit_logarithmic, fit_compound_poly_log, fit_spline, fit_savgol, fit_lowess, fit_exponential_smoothing, fit_gaussian_smoothing, fit_wavelet_denoising
from plotting import plot_fit
from data_input import load_data_ui
from random_forest import fit_random_forest, plot_random_forest, random_forest_ui
from smooth_data import smooth_data_ui, generate_smoothed_data, create_smoothed_excel
from outlier_cleaner import outlier_cleaner_ui, detect_outliers, plot_cleaned_data, create_cleaned_excel
from parametric_modes import parametric_ui, generate_parametric_data, plot_parametric, create_parametric_excel, compare_parametric_modes
from visualization import (
    visualization_ui, apply_plot_customizations, smooth_rendered_line,
    show_export_button, render_plot_customization_mode
)

# Custom CSS
st.markdown("""
<style>
.stButton > button {
    background-color: #4CAF50;
    color: white;
    border: none;
    border-radius: 5px;
    padding: 8px 16px;
    margin: 5px;
    font-size: 14px;
    font-weight: 500;
    transition: background-color 0.3s;
}
.stButton > button:hover {
    background-color: #45a049;
}
.stButton > button:focus {
    outline: none;
    box-shadow: 0 0 5px rgba(0, 0, 0, 0.3);
}
.stExpander {
    border: 1px solid #d3d3d3;
    border-radius: 5px;
    background-color: #f9f9f9;
    padding: 10px;
    margin-bottom: 10px;
}
.stExpander > div > div {
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

st.title("Curve Fitting App")

# Single collapsible window for all guides
with st.expander("View Guides", expanded=False):
    guide_options = [
        "General Instructions",
        "Excel Format Guide",
        "Curve Fit Formulas",
        "Outlier Detection Guide",
        "Parametric Fitting Guide",
        "Plot Customization Guide",
    ]
    selected_guide = st.selectbox("Select a Guide", guide_options)

    if selected_guide == "General Instructions":
        st.markdown("""
        1. Choose a data source: (a) Excel multi-line format (line name in column A with B empty, then x in A and y in B below it; next line after an empty row), (b) Excel with selected columns and rows (pick the X column, one or more Y columns and a row range), (c) Excel with custom cell ranges (e.g. X = A2:A40, Y = C2:C40, one table row per line), or (d) paste x and y values directly.
        2. Choose a mode: Curve Fit (single method with parameters), Visual Comparison with Graphs (compare all methods), Download Smoothed Data (generate smoothed curves), Outlier Detection and Cleaning (remove outliers and fit), Parametric Fitting (fit non-functional curves like circles or vertical lines), or Plot Customization (advanced rendering with functional or parametric methods).
        3. For Curve Fit, select a fitting method and parameters. For Visual Comparison, choose all lines or n random lines to compare methods. For Download Smoothed Data, select a method, parameters, and number of points. For Outlier Detection, choose an outlier detection method or number of outliers. For Parametric Fitting, select a sub-mode (e.g., Parametric Spline, Path Interpolation) and parameters.
        4. For functional modes (Curve Fit, Visual Comparison, etc.), optionally enable averaging of y values for duplicate x values to enable splines and smoothing methods.
        5. For functional modes, optionally view suggestions for the best method based on Adjusted R² (only Polynomial, Exponential, Logarithmic, and Compound Poly+Log compared).
        6. Fit curves, view graphs, or download the output Excel.
        """)
    elif selected_guide == "Excel Format Guide":
        st.markdown("""
        **Input options:**
        - **Multi-line format**: Line name in column A (B empty), then x in A, y in B below it, blank row, next line. Pick the sheet if the workbook has several.
        - **Select columns and rows**: Choose the X column, one or more Y columns (each becomes a line) and the first/last row. Tick the header option if the first row holds names.
        - **Custom cell ranges**: One table row per line with Excel ranges such as `A2:A40` (column) or `A1:K1` (row). X and Y ranges must be the same length; ranges past the end of the data are clipped.
        - **Paste**: Paste two columns (x then y per row, e.g. copied from Excel) or separate x and y lists. Tabs, spaces, commas and semicolons are accepted, as are decimal commas (1,5). You can paste several lines.

        **Output Excel Guide (Curve Fit, Visual Comparison):**
        - **Columns**: 'Line Name', then coefficients/parameters, followed by R².
        - **Smoothed Data, Outlier Cleaning, and Parametric Fitting Excel Format**: Similar to input: Line name in column A (B empty), then x in A, y in B below it, empty row, next line, etc.
        """)
    elif selected_guide == "Curve Fit Formulas":
        st.markdown("""
        - **Polynomial**: Coefficients from highest degree to constant (e.g., degree 2: a_2, a_1, a_0 for y = a_2*x^2 + a_1*x + a_0).
        - **Exponential**: a, b, c for y = a * exp(b*x) + c.
        - **Logarithmic**: a, b for y = a * log(x) + b (requires x > 0; points with x ≤ 0 are ignored).
        - **Compound Poly+Log**: a, b, c for y = a*x^2 + b*log(x) + c (requires x > 0; points with x ≤ 0 are ignored).
        - **Spline**: Spline coefficients followed by knots (variable length; interpret with scipy.interpolate.UnivariateSpline). Requires strictly increasing x values unless duplicates are averaged.
        - **Savitzky-Golay**: window_length, polyorder. Requires strictly increasing x values unless duplicates are averaged.
        - **LOWESS**: frac. Requires strictly increasing x values unless duplicates are averaged.
        - **Exponential Smoothing**: alpha. Requires strictly increasing x values unless duplicates are averaged.
        - **Gaussian Smoothing**: sigma. Requires strictly increasing x values unless duplicates are averaged.
        - **Wavelet Denoising**: wavelet_name, level, threshold. Requires strictly increasing x values unless duplicates are averaged.
        - **Random Forest**: n_estimators (number of trees).
        """)
    elif selected_guide == "Outlier Detection Guide":
        st.markdown("""
        - **Purpose**: Detects and removes outliers using Z-score, IQR, Isolation Forest, or a fixed number, then fits curves to cleaned data.
        - **Parameters**:
          - **Z-score**: Threshold (e.g., 3.0) for absolute Z-score.
          - **IQR**: Multiplier (e.g., 1.5) for interquartile range bounds.
          - **Isolation Forest**: Contamination (proportion of outliers, e.g., 0.1).
          - **Fixed Number**: Number of outliers to remove (based on residuals from preliminary fit).
          - Select fitting method and parameters for cleaned data.
        - **Output**: Excel with cleaned data (line name in A, B empty, x in A, y in B, empty rows).
        """)
    elif selected_guide == "Parametric Fitting Guide":
        st.markdown("""
        - **Purpose**: Fits non-functional curves (e.g., circles, vertical lines, loops) by treating x and y as parametric functions of t (x=f(t), y=g(t)).
        - **Sub-Modes**:
          - **Parametric Spline**: Fits a smooth B-spline curve through points, preserving order.
          - **Path Interpolation**: Interpolates points along the path based on arc length.
          - **Bezier Spline**: Fits a B-spline approximating Bezier-like curves.
          - **Catmull-Rom Spline**: Passes through all control points, great for animation paths.
          - **Cubic Hermite Spline**: Fits using explicit tangent vectors at each point.
          - **NURBS**: Non-Uniform Rational B-Spline with uniform weights.
          - **Akima Spline**: Locally-determined smooth interpolation, robust to outliers.
          - **PCHIP**: Piecewise Cubic Hermite Interpolating Polynomial — shape-preserving.
        - **Parameters**:
          - Number of smoothed points per line.
          - Smoothness (0 = exact interpolation, higher = smoother).
        - **Output**: Excel with smoothed parametric data (line name in A, B empty, x in A, y in B, empty rows).
        - **Note**: Points are not sorted by x, and duplicates are preserved to maintain curve geometry.
        """)
    elif selected_guide == "Plot Customization Guide":
        st.markdown("""
        - **Purpose**: Full visual control over the rendered plot, supporting both functional and parametric fitting methods on a single shared graph.
        - **Method categories**:
          - **Functional**: Polynomial, Exponential, Logarithmic, Compound Poly+Log, Spline, Savitzky-Golay, LOWESS, Exponential Smoothing, Gaussian Smoothing, Wavelet Denoising, Random Forest.
          - **Parametric**: Parametric Spline, Path Interpolation, Bezier Spline, Catmull-Rom Spline, Cubic Hermite Spline, NURBS, Akima Spline, PCHIP.
        - **Per-line controls**: Include/exclude each line, set individual line and point colors, toggle fit and data point visibility.
        - **Appearance**: Theme presets, figure size, axis scales, grid/tick controls, legend, reference lines, metrics box, drop shadow, fill-under-curve, and more.
        - **Post-fit smoothing**: Visual-only smoothing (Moving Average, Gaussian, Spline Resample) applied after fitting, independent of the model.
        - **Export**: Download the rendered plot as PNG, PDF, SVG, or EPS.
        """)

average_duplicates = st.checkbox(
    "Average y values for duplicate x values (enables splines and other smoothing methods for functional modes)",
    value=True
)

data = load_data_ui(average_duplicates)

if data is not None:
    try:
        lines, lines_param, skipped_lines = data
        if not lines:
            st.error("No valid lines found.")
        else:
            st.success(f"Found {len(lines)} valid lines.")
            if skipped_lines and not average_duplicates:
                st.warning(
                    f"Skipped {len(skipped_lines)} lines due to duplicate x values "
                    f"(not suitable for splines or smoothing methods): {', '.join(skipped_lines)}"
                )

            show_suggestions = st.radio(
                "Show suggested best method for each line? (Functional modes only)",
                ["No", "Yes"], index=0
            )

            mode = st.radio("Select Mode", [
                "Curve Fit",
                "Visual Comparison with Graphs",
                "Download Smoothed Data",
                "Outlier Detection and Cleaning",
                "Parametric Fitting",
                "Plot Customization",
            ])

            # Shared fit and plot function dicts
            fit_funcs = {
                "Polynomial": fit_polynomial,
                "Exponential": fit_exponential,
                "Logarithmic": fit_logarithmic,
                "Compound Poly+Log": fit_compound_poly_log,
                "Spline": fit_spline,
                "Savitzky-Golay": fit_savgol,
                "LOWESS": fit_lowess,
                "Exponential Smoothing": fit_exponential_smoothing,
                "Gaussian Smoothing": fit_gaussian_smoothing,
                "Wavelet Denoising": fit_wavelet_denoising,
                "Random Forest": fit_random_forest,
            }
            plot_funcs = {
                "Polynomial": plot_fit,
                "Exponential": plot_fit,
                "Logarithmic": plot_fit,
                "Compound Poly+Log": plot_fit,
                "Spline": plot_fit,
                "Savitzky-Golay": plot_fit,
                "LOWESS": plot_fit,
                "Exponential Smoothing": plot_fit,
                "Gaussian Smoothing": plot_fit,
                "Wavelet Denoising": plot_fit,
                "Random Forest": plot_random_forest,
            }

            # ── Curve Fit ────────────────────────────────────────────────────
            if mode == "Curve Fit":
                if st.session_state.get('method') in ["Logarithmic", "Compound Poly+Log"]:
                    st.info("Points with x ≤ 0 will be ignored for Logarithmic and Compound Poly+Log methods.")

                if show_suggestions == "Yes":
                    st.subheader("Suggested Best Method (Based on Adjusted R²)")
                    st.markdown("Note: Only Polynomial, Exponential, Logarithmic, and Compound Poly+Log are compared.")
                    for line_name, x, y, has_duplicates, has_invalid_x in lines:
                        if len(x) > 1:
                            try:
                                best_method, coeffs, r2, adj_r2, desc, _ = suggest_best_method(x, y, has_invalid_x)
                                st.write(f"Line '{line_name}': Best = {best_method} ({desc}), "
                                         f"R² = {r2:.4f}, Adj R² = {adj_r2:.4f}")
                            except ValueError as e:
                                st.warning(f"Line '{line_name}': Skipped — {e}")

                method_options = list(fit_funcs.keys())
                method = st.selectbox("Choose Fitting Method", method_options, key="method")

                params = {}
                min_points = 3
                if method == "Polynomial":
                    params['degree'] = st.number_input("Polynomial Degree", min_value=1, max_value=10, value=2)
                    min_points = params['degree'] + 1
                elif method == "Spline":
                    params['degree'] = st.number_input("Spline Degree (1-5, 3=cubic)", min_value=1, max_value=5, value=3)
                    min_points = params['degree'] + 1
                elif method == "Savitzky-Golay":
                    params['window'] = st.number_input("Window length (odd number >=3)", min_value=3, max_value=101, value=5, step=2)
                    params['polyorder'] = st.number_input("Polynomial order", min_value=0, max_value=5, value=2)
                    min_points = params['window']
                elif method == "LOWESS":
                    params['frac'] = st.slider("Fraction of data for local fit", 0.1, 1.0, 0.3, 0.05)
                elif method == "Exponential Smoothing":
                    params['alpha'] = st.slider("Smoothing factor (alpha)", 0.0, 1.0, 0.5, 0.05)
                elif method == "Gaussian Smoothing":
                    params['sigma'] = st.number_input("Gaussian sigma", 0.1, 10.0, 1.0, 0.1)
                elif method == "Wavelet Denoising":
                    params['wavelet'] = st.selectbox("Wavelet family", ['db4', 'haar', 'sym4', 'coif1'])
                    params['level'] = st.number_input("Decomposition level", 1, 5, 1)
                    params['threshold'] = st.slider("Threshold factor", 0.0, 1.0, 0.1, 0.05)
                elif method == "Random Forest":
                    params = random_forest_ui()
                    min_points = 3

                filtered_lines = [l for l in lines if len(l[1]) >= min_points]
                if len(filtered_lines) < len(lines):
                    st.warning(f"Some lines skipped (need at least {min_points} points for {method}).")

                if st.button("Fit Curves"):
                    results = []
                    st.subheader("Fit Results and Graphs")
                    for line_name, x, y, has_duplicates, has_invalid_x in filtered_lines:
                        try:
                            if method in ["Spline", "Savitzky-Golay", "LOWESS", "Exponential Smoothing",
                                          "Gaussian Smoothing", "Wavelet Denoising"] and has_duplicates and not average_duplicates:
                                st.warning(f"Line '{line_name}': Skipped for {method} — duplicate x values.")
                                continue
                            coeffs, r2, model_desc = fit_funcs[method](x, y, **params)
                            if coeffs is not None:
                                results.append([line_name] + coeffs + [r2])
                                st.write(f"Line '{line_name}': {model_desc}, R² = {r2:.4f}")
                                fig = plot_funcs[method](x, y, coeffs, method, params)
                                st.pyplot(fig)
                                plt.close(fig)
                            else:
                                st.warning(f"Line '{line_name}': {model_desc}")
                        except ValueError as e:
                            st.warning(f"Line '{line_name}': Failed — {e}")

                    if results:
                        max_coeffs = max(len(r) - 2 for r in results)
                        columns = ['Line Name'] + [f'param_{i}' for i in range(max_coeffs)] + ['R2']
                        output_df = pd.DataFrame(results, columns=columns)
                        output = io.BytesIO()
                        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                            output_df.to_excel(writer, index=False, sheet_name='Fits')
                        output.seek(0)
                        st.download_button(
                            "Download Output Excel", output,
                            f"{method.lower().replace(' ', '_')}_fits.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    else:
                        st.error("No fits could be performed.")

            # ── Visual Comparison ────────────────────────────────────────────
            elif mode == "Visual Comparison with Graphs":
                st.subheader("Visual Comparison with Graphs")
                st.markdown("Shows plots for polynomials (degrees 1-10) and all other methods using default parameters.")

                comparison_type = st.radio("Compare", ["All lines", "Random n lines"])
                if comparison_type == "Random n lines":
                    n = st.number_input("Number of random lines", 1, len(lines), min(5, len(lines)))
                    selected_lines = random.sample(lines, min(n, len(lines)))
                else:
                    selected_lines = lines

                method_params_list = []
                for deg in range(1, 11):
                    method_params_list.append(("Polynomial", {"degree": deg}))
                method_params_list.extend([
                    ("Exponential", {}),
                    ("Logarithmic", {}),
                    ("Compound Poly+Log", {}),
                    ("Spline", {"degree": 3}),
                    ("Savitzky-Golay", {"window": 5, "polyorder": 2}),
                    ("LOWESS", {"frac": 0.3}),
                    ("Exponential Smoothing", {"alpha": 0.5}),
                    ("Gaussian Smoothing", {"sigma": 1.0}),
                    ("Wavelet Denoising", {"wavelet": "db4", "level": 1, "threshold": 0.1}),
                    ("Random Forest", {"n_estimators": 100}),
                ])

                if st.button("Compare All Methods"):
                    results = []
                    st.subheader("Visual Comparison Results")
                    for line_name, x, y, has_duplicates, has_invalid_x in selected_lines:
                        st.markdown(f"### Line: {line_name}")
                        if len(x) < 3:
                            st.warning(f"Line '{line_name}': Skipped — need at least 3 points.")
                            continue
                        for method, params in method_params_list:
                            min_points = 3
                            if method == "Polynomial":
                                min_points = params['degree'] + 1
                            elif method == "Spline":
                                min_points = params['degree'] + 1
                            elif method == "Savitzky-Golay":
                                min_points = params['window']
                            if len(x) < min_points:
                                st.warning(f"Line '{line_name}' - {method}: Skipped — need {min_points} points.")
                                continue
                            try:
                                if method in ["Spline", "Savitzky-Golay", "LOWESS", "Exponential Smoothing",
                                              "Gaussian Smoothing", "Wavelet Denoising"] and has_duplicates and not average_duplicates:
                                    st.warning(f"Line '{line_name}' - {method}: Skipped — duplicate x values.")
                                    continue
                                coeffs, r2, model_desc = fit_funcs[method](x, y, **params)
                                if coeffs is not None:
                                    results.append([line_name, model_desc] + coeffs + [r2])
                                    st.write(f"{model_desc}, R² = {r2:.4f}")
                                    fig = plot_funcs[method](x, y, coeffs, method, params)
                                    st.pyplot(fig)
                                    plt.close(fig)
                                else:
                                    st.warning(f"Line '{line_name}' - {method}: {model_desc}")
                            except ValueError as e:
                                st.warning(f"Line '{line_name}' - {method}: Failed — {e}")

                    if results:
                        max_coeffs = max(len(r) - 3 for r in results)
                        columns = ['Line Name', 'Method'] + [f'param_{i}' for i in range(max_coeffs)] + ['R2']
                        output_df = pd.DataFrame(results, columns=columns)
                        output = io.BytesIO()
                        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                            output_df.to_excel(writer, index=False, sheet_name='Comparison_Fits')
                        output.seek(0)
                        st.download_button(
                            "Download Comparison Excel", output,
                            "comparison_fits.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    else:
                        st.error("No fits could be performed.")

            # ── Download Smoothed Data ───────────────────────────────────────
            elif mode == "Download Smoothed Data":
                st.subheader("Download Smoothed Data")
                st.markdown("Select a fitting method and parameters to generate smoothed curves, then download.")

                method_options = list(fit_funcs.keys())
                method = st.selectbox("Choose Fitting Method", method_options, key="method")
                params = smooth_data_ui()
                params['average_duplicates'] = average_duplicates

                if st.button("Generate and Download Smoothed Data"):
                    smoothed_results = generate_smoothed_data(lines, method, params, fit_funcs)
                    output = create_smoothed_excel(smoothed_results)
                    for line_name, _, _, error_message in smoothed_results:
                        if error_message:
                            st.warning(f"Line '{line_name}': {error_message}")
                    st.download_button(
                        "Download Smoothed Data Excel", output,
                        f"{method.lower().replace(' ', '_')}_smoothed_data.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )

            # ── Outlier Detection and Cleaning ───────────────────────────────
            elif mode == "Outlier Detection and Cleaning":
                st.subheader("Outlier Detection and Cleaning")
                st.markdown("Select an outlier detection method, then fit curves to the cleaned data.")

                params = outlier_cleaner_ui()
                method = params.pop('fit_method')
                detection_method = params['detection_method']
                min_points = 3
                if method == "Polynomial":
                    min_points = params.get('degree', 2) + 1
                elif method == "Spline":
                    min_points = params.get('degree', 3) + 1
                elif method == "Savitzky-Golay":
                    min_points = params.get('window', 5)

                filtered_lines = [l for l in lines if len(l[1]) >= min_points]
                if len(filtered_lines) < len(lines):
                    st.warning(f"Some lines skipped — need at least {min_points} points for {method}.")

                if st.button("Detect Outliers and Fit"):
                    cleaned_results = []
                    fit_results = []
                    st.subheader("Outlier Detection and Fit Results")
                    for line_name, x, y, has_duplicates, has_invalid_x in filtered_lines:
                        try:
                            if method in ["Spline", "Savitzky-Golay", "LOWESS", "Exponential Smoothing",
                                          "Gaussian Smoothing", "Wavelet Denoising"] and has_duplicates and not average_duplicates:
                                st.warning(f"Line '{line_name}': Skipped — duplicate x values for {method}.")
                                cleaned_results.append((line_name, None, None, f"Skipped — duplicate x values for {method}"))
                                continue
                            fit_func = fit_funcs[method]
                            mask, outlier_indices = detect_outliers(
                                x, y, detection_method, params,
                                fit_func if detection_method == "Fixed Number" else None
                            )
                            if mask is None:
                                st.warning(f"Line '{line_name}': {outlier_indices}")
                                cleaned_results.append((line_name, None, None, outlier_indices))
                                continue
                            x_clean, y_clean = x[mask], y[mask]
                            cleaned_results.append((line_name, x_clean, y_clean, None))
                            st.write(f"Line '{line_name}': Removed {len(outlier_indices)} outliers")
                            if len(x_clean) >= min_points:
                                coeffs, r2, model_desc = fit_func(
                                    x_clean, y_clean,
                                    **{k: v for k, v in params.items()
                                       if k not in ['detection_method', 'fit_method']}
                                )
                                if coeffs is not None:
                                    fit_results.append((line_name, coeffs, r2, model_desc))
                                    st.write(f"Line '{line_name}': {model_desc}, R² = {r2:.4f}")
                                    fig = plot_cleaned_data(x, y, mask, coeffs, method, params)
                                    st.pyplot(fig)
                                    plt.close(fig)
                                else:
                                    st.warning(f"Line '{line_name}': Failed to fit {method} on cleaned data")
                            else:
                                st.warning(f"Line '{line_name}': Not enough points after outlier removal (need {min_points})")
                        except Exception as e:
                            st.warning(f"Line '{line_name}': Failed — {e}")
                            cleaned_results.append((line_name, None, None, str(e)))

                    if cleaned_results:
                        output = create_cleaned_excel(cleaned_results)
                        st.download_button(
                            "Download Cleaned Data Excel", output,
                            "cleaned_data.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    if fit_results:
                        max_coeffs = max(len(r[1]) for r in fit_results if r[1] is not None)
                        columns = ['Line Name', 'Model Desc'] + [f'param_{i}' for i in range(max_coeffs)] + ['R2']
                        output_df = pd.DataFrame(
                            [[r[0], r[3]] + r[1] + [r[2]] for r in fit_results],
                            columns=columns
                        )
                        output = io.BytesIO()
                        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                            output_df.to_excel(writer, index=False, sheet_name='Cleaned_Fits')
                        output.seek(0)
                        st.download_button(
                            "Download Cleaned Fits Excel", output,
                            "cleaned_fits.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    if not cleaned_results and not fit_results:
                        st.error("No data could be processed.")

            # ── Parametric Fitting ───────────────────────────────────────────
            elif mode == "Parametric Fitting":
                st.subheader("Parametric and Path Fitting")
                st.markdown(
                    "This mode treats data as parametric curves or paths (non-functional, preserves point order). "
                    "Generates smoothed/interpolated points along the curve/path."
                )

                if not lines_param:
                    st.error("No valid lines found for parametric fitting.")
                else:
                    st.success(f"Found {len(lines_param)} valid lines for parametric fitting.")

                compare_parametric = st.checkbox("Enable Parametric Visual Comparison", value=False)
                params = parametric_ui()

                if compare_parametric:
                    compare_parametric_modes(lines_param)
                else:
                    if st.button("Generate and Plot Parametric Data"):
                        parametric_results = generate_parametric_data(lines_param, params)
                        sub_mode = params['sub_mode']

                        st.subheader("Parametric Results")
                        for line_name, x_smooth, y_smooth, error_message in parametric_results:
                            if error_message:
                                st.warning(f"Line '{line_name}': {error_message}")
                            else:
                                orig_line = next((l for l in lines_param if l[0] == line_name), None)
                                if orig_line:
                                    fig = plot_parametric(orig_line[1], orig_line[2], x_smooth, y_smooth, sub_mode)
                                    st.pyplot(fig)
                                    plt.close(fig)

                        if parametric_results:
                            output = create_parametric_excel(parametric_results)
                            st.download_button(
                                "Download Parametric Data Excel", output,
                                f"{sub_mode.lower().replace(' ', '_')}_parametric_data.xlsx",
                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                            )

            # ── Plot Customization ───────────────────────────────────────────
            elif mode == "Plot Customization":
                st.subheader("Plot Customization")
                # All logic is fully encapsulated in visualization.py
                render_plot_customization_mode(
                    lines=lines,
                    lines_param=lines_param,
                    fit_funcs=fit_funcs,
                    plot_funcs=plot_funcs,
                )

    except ValueError as e:
        st.error(f"Failed to process data: {str(e)}")
