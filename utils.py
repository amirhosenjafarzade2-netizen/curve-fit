# utils.py - Utility functions for parsing and fitting

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
from statsmodels.nonparametric.smoothers_lowess import lowess
import pywt

def _warn(warnings, message):
    """Collect a warning message (or print it if no collector was supplied)."""
    if warnings is None:
        print(f"Warning: {message}")
    else:
        warnings.append(message)

def _to_float(value):
    """Convert a cell value to float; returns NaN if it is not numeric. Accepts decimal commas in text cells."""
    if value is None:
        return np.nan
    if isinstance(value, str):
        value = value.strip().replace(',', '.')
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

def build_line(name, x_raw, y_raw, min_points=2, average_duplicates=True, sort_by_x=True, has_invalid_x=False):
    """
    Single cleaning routine shared by every input path (Excel multi-line, column/range selection, pasted data).
    Args:
        name: Line name
        x_raw, y_raw: Sequences of x / y values (non-numeric / non-finite pairs are dropped)
        min_points: Minimum number of valid points required
        average_duplicates: If True, average y-values for duplicate x-values
        sort_by_x: If True sort by x (functional modes); if False keep the original order (parametric modes)
        has_invalid_x: Flag carried through if the caller already dropped invalid cells
    Returns:
        (line_name, x, y, has_duplicates, has_invalid_x) or None if fewer than min_points valid points remain
    """
    x = pd.to_numeric(pd.Series(x_raw), errors='coerce').to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(y_raw), errors='coerce').to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < min_points:
        return None
    if average_duplicates:
        # sort=False keeps first-appearance order so parametric data is never reordered
        grouped = pd.DataFrame({'x': x, 'y': y}).groupby('x', as_index=False, sort=sort_by_x).mean()
        x = grouped['x'].to_numpy()
        y = grouped['y'].to_numpy()
    elif sort_by_x:
        order = np.argsort(x, kind='stable')
        x, y = x[order], y[order]
    if len(x) < min_points:
        return None
    has_duplicates = len(np.unique(x)) != len(x)
    return (name, x, y, has_duplicates, has_invalid_x)

def extract_raw_lines(df, warnings=None):
    """
    Split a sheet in the multi-line layout into raw lines.
    Layout: line name in column A (column B empty), then x in A / y in B below it; a new name starts the next line.
    Returns: list of (line_name, x_values, y_values, has_invalid_x)
    """
    if df.shape[1] == 0:
        return []
    col_a = df.iloc[:, 0].tolist()
    col_b = df.iloc[:, 1].tolist() if df.shape[1] > 1 else [np.nan] * len(col_a)
    n_rows = len(col_a)
    raw_lines = []
    row = 0
    while row < n_rows:
        if not pd.isna(col_a[row]) and pd.isna(col_b[row]):
            line_name = str(col_a[row]).strip()
            x_data, y_data = [], []
            invalid_x = False
            row += 1
            while row < n_rows and not pd.isna(col_a[row]) and not pd.isna(col_b[row]):
                x_val, y_val = _to_float(col_a[row]), _to_float(col_b[row])
                if np.isnan(x_val) or np.isnan(y_val):
                    _warn(warnings, f"Line '{line_name}' has an invalid x or y at row {row + 1}: x={col_a[row]}, y={col_b[row]}")
                    invalid_x = True
                else:
                    x_data.append(x_val)
                    y_data.append(y_val)
                row += 1
            raw_lines.append((line_name, x_data, y_data, invalid_x))
        else:
            row += 1
    return raw_lines

def parse_lines_from_dataframe(df, min_points=2, average_duplicates=True, sort_by_x=True, warnings=None):
    """
    Parse a sheet (DataFrame read with header=None) in the multi-line layout.
    Returns:
        lines: List of tuples (line_name, x_data, y_data, has_duplicates, has_invalid_x)
        skipped_lines: Line names with duplicate x values that were not averaged
    """
    lines = []
    skipped_lines = []
    for line_name, x_data, y_data, invalid_x in extract_raw_lines(df, warnings):
        line = build_line(line_name, x_data, y_data, min_points, average_duplicates, sort_by_x, invalid_x)
        if line is None:
            _warn(warnings, f"Line '{line_name}' skipped: only {len(x_data)} valid points (need at least {min_points}).")
            continue
        if line[3] and not average_duplicates:
            _warn(warnings, f"Line '{line_name}' has duplicate x values, may be skipped for Spline, Savitzky-Golay, LOWESS, "
                            f"Exponential Smoothing, Gaussian Smoothing, or Wavelet Denoising.")
            skipped_lines.append(line_name)
        lines.append(line)
    return lines, skipped_lines

def parse_excel(uploaded_file, min_points=2, average_duplicates=True, sort_by_x=True, sheet_name=0, warnings=None):
    """
    Parse an Excel file in the multi-line layout (kept for backward compatibility).
    Args:
        uploaded_file: Excel file object
        min_points: Minimum number of valid points required for a line
        average_duplicates: If True, average y-values for duplicate x-values
        sort_by_x: If True, sort data by x-values (functional modes); if False, preserve original order (parametric modes)
        sheet_name: Sheet to read (name or index)
    Returns:
        lines: List of tuples (line_name, x_data, y_data, has_duplicates, has_invalid_x)
        skipped_lines: List of line names skipped due to issues
    """
    try:
        df = pd.read_excel(uploaded_file, header=None, engine='openpyxl', sheet_name=sheet_name)
    except Exception as e:
        raise ValueError(f"Failed to read Excel file: {str(e)}")
    return parse_lines_from_dataframe(df, min_points, average_duplicates, sort_by_x, warnings)

def suggest_best_poly_degree(x, y, max_degree=10):
    best_degree = 1
    best_r2 = -float('inf')
    n_points = len(x)
    max_degree = min(max_degree, n_points - 1)
    for degree in range(1, max_degree + 1):
        if n_points > degree:
            coeffs = np.polyfit(x, y, deg=degree)
            poly = np.poly1d(coeffs)
            y_pred = poly(x)
            r2 = r2_score(y, y_pred)
            if r2 > best_r2:
                best_r2 = r2
                best_degree = degree
    return best_degree, best_r2

def calculate_adjusted_r2(r2, n, p):
    if n > p + 1:
        return 1 - (1 - r2) * (n - 1) / (n - p - 1)
    return -float('inf')

def suggest_best_method(x, y, has_invalid_x):
    """
    Suggest the best fitting method based on Adjusted R².
    Only Polynomial, Exponential, Logarithmic, and Compound Poly+Log are compared.
    Spline, Savitzky-Golay, LOWESS, Exponential Smoothing, Gaussian Smoothing, and Wavelet Denoising
    are excluded as they are smoothing methods, not parametric fits for model comparison.
    """
    results = []
    n = len(x)
    
    # Polynomial
    try:
        best_poly_degree, best_poly_r2 = suggest_best_poly_degree(x, y)
        coeffs, r2, desc = fit_polynomial(x, y, degree=best_poly_degree)
        p = best_poly_degree + 1
        adj_r2 = calculate_adjusted_r2(r2, n, p)
        results.append(("Polynomial", coeffs, r2, adj_r2, f"Polynomial (degree {best_poly_degree})", {'degree': best_poly_degree}))
    except Exception as e:
        print(f"Polynomial suggestion failed: {str(e)}")
    
    # Exponential
    try:
        coeffs, r2, desc = fit_exponential(x, y)
        if coeffs:
            p = len(coeffs)
            adj_r2 = calculate_adjusted_r2(r2, n, p)
            results.append(("Exponential", coeffs, r2, adj_r2, desc, {}))
    except Exception as e:
        print(f"Exponential suggestion failed: {str(e)}")
    
    # Logarithmic (filter x > 0)
    if not has_invalid_x:
        try:
            valid = x > 0
            x_valid = x[valid]
            y_valid = y[valid]
            if len(x_valid) >= 2:
                coeffs, r2, desc = fit_logarithmic(x_valid, y_valid)
                if coeffs:
                    p = len(coeffs)
                    adj_r2 = calculate_adjusted_r2(r2, len(x_valid), p)
                    results.append(("Logarithmic", coeffs, r2, adj_r2, desc, {}))
        except Exception as e:
            print(f"Logarithmic suggestion failed: {str(e)}")
    
    # Compound Poly+Log (filter x > 0)
    if not has_invalid_x:
        try:
            valid = x > 0
            x_valid = x[valid]
            y_valid = y[valid]
            if len(x_valid) >= 3:
                coeffs, r2, desc = fit_compound_poly_log(x_valid, y_valid)
                if coeffs:
                    p = len(coeffs)
                    adj_r2 = calculate_adjusted_r2(r2, len(x_valid), p)
                    results.append(("Compound Poly+Log", coeffs, r2, adj_r2, desc, {}))
        except Exception as e:
            print(f"Compound Poly+Log suggestion failed: {str(e)}")
    
    # Select best or default to Polynomial if all fail
    if results:
        best_result = max(results, key=lambda x: x[3])
    else:
        best_result = ("Polynomial", None, 0, -float('inf'), "Polynomial failed", {'degree': 1})
    return best_result

def fit_polynomial(x, y, degree):
    try:
        if len(x) <= degree:
            raise ValueError("Insufficient points for polynomial degree")
        coeffs = np.polyfit(x, y, deg=degree)
        poly = np.poly1d(coeffs)
        y_pred = poly(x)
        r2 = r2_score(y, y_pred)
        return coeffs.tolist(), r2, f"Polynomial (degree {degree})"
    except Exception as e:
        return None, None, f"Polynomial fit failed: {str(e)}"

def fit_exponential(x, y):
    def exp_model(x, a, b, c):
        return a * np.exp(b * x) + c
    try:
        if len(x) < 3:
            raise ValueError("Insufficient points for exponential fit")
        popt, _ = curve_fit(exp_model, x, y, p0=[1, 0.1, 1], maxfev=10000)
        y_pred = exp_model(x, *popt)
        r2 = r2_score(y, y_pred)
        return popt.tolist(), r2, "Exponential: y = a * exp(b*x) + c"
    except Exception as e:
        return None, None, f"Exponential fit failed: {str(e)}"

def fit_logarithmic(x, y):
    def log_model(x, a, b):
        return a * np.log(x) + b
    try:
        valid = x > 0
        x_valid = x[valid]
        y_valid = y[valid]
        if len(x_valid) < 2:
            return None, None, "Logarithmic fit failed: insufficient valid points (x > 0)"
        popt, _ = curve_fit(log_model, x_valid, y_valid, p0=[1, 1])
        y_pred = log_model(x_valid, *popt)
        r2 = r2_score(y_valid, y_pred)
        return popt.tolist(), r2, "Logarithmic: y = a * log(x) + b"
    except Exception as e:
        return None, None, f"Logarithmic fit failed: {str(e)}"

def fit_compound_poly_log(x, y):
    def poly_log_model(x, a, b, c):
        return a * x**2 + b * np.log(x) + c
    try:
        valid = x > 0
        x_valid = x[valid]
        y_valid = y[valid]
        if len(x_valid) < 3:
            return None, None, "Compound Poly+Log fit failed: insufficient valid points (x > 0)"
        popt, _ = curve_fit(poly_log_model, x_valid, y_valid, p0=[1, 1, 1])
        y_pred = poly_log_model(x_valid, *popt)
        r2 = r2_score(y_valid, y_pred)
        return popt.tolist(), r2, "Compound Poly+Log: y = a*x^2 + b*log(x) + c"
    except Exception as e:
        return None, None, f"Compound Poly+Log fit failed: {str(e)}"

def fit_spline(x, y, degree=3):
    try:
        if len(x) < degree + 1:
            raise ValueError(f"Insufficient points for spline degree {degree}")
        spline = UnivariateSpline(x, y, k=degree, s=0)
        y_pred = spline(x)
        r2 = r2_score(y, y_pred)
        coeffs = spline.get_coeffs().tolist()
        knots = spline.get_knots().tolist()
        return coeffs + knots, r2, f"Spline (degree {degree}): coeffs then knots"
    except ValueError as e:
        return None, None, f"Spline fit failed: {str(e)}"

def fit_savgol(x, y, window=5, polyorder=2):
    try:
        if len(x) < max(3, window):
            raise ValueError(f"Insufficient points ({len(x)}) for Savitzky-Golay with window {window}")
        if window % 2 == 0:
            raise ValueError("Window length must be odd")
        if window <= polyorder:
            raise ValueError("Window length must be greater than polynomial order")
        if polyorder < 0:
            raise ValueError("Polynomial order must be non-negative")
        if window > len(y):
            raise ValueError("Window length exceeds data length")
        smoothed_y = savgol_filter(y, window, polyorder)
        r2 = r2_score(y, smoothed_y)
        return [window, polyorder], r2, f"Savitzky-Golay (window {window}, order {polyorder})"
    except Exception as e:
        return None, None, f"Savitzky-Golay fit failed: {str(e)}"

def fit_lowess(x, y, frac=0.3):
    try:
        if len(x) < 3:
            raise ValueError(f"Insufficient points ({len(x)}) for LOWESS")
        if not 0 < frac < 1:
            raise ValueError("Fraction must be strictly between 0 and 1")
        smoothed_y = lowess(y, x, frac=frac, return_sorted=False)
        r2 = r2_score(y, smoothed_y)
        return [frac], r2, f"LOWESS (frac {frac})"
    except Exception as e:
        return None, None, f"LOWESS fit failed: {str(e)}"

def fit_exponential_smoothing(x, y, alpha=0.5):
    try:
        if len(x) < 3:
            raise ValueError(f"Insufficient points ({len(x)}) for Exponential Smoothing")
        if not 0 < alpha <= 1:
            raise ValueError("Alpha must be strictly between 0 and 1")
        smoothed_y = pd.Series(y).ewm(alpha=alpha).mean().values
        r2 = r2_score(y, smoothed_y)
        return [alpha], r2, f"Exponential Smoothing (alpha {alpha})"
    except Exception as e:
        return None, None, f"Exponential Smoothing fit failed: {str(e)}"

def fit_gaussian_smoothing(x, y, sigma=1.0):
    try:
        if len(x) < 3:
            raise ValueError(f"Insufficient points ({len(x)}) for Gaussian Smoothing")
        if sigma <= 0:
            raise ValueError("Sigma must be positive")
        smoothed_y = gaussian_filter1d(y, sigma)
        r2 = r2_score(y, smoothed_y)
        return [sigma], r2, f"Gaussian Smoothing (sigma {sigma})"
    except Exception as e:
        return None, None, f"Gaussian Smoothing fit failed: {str(e)}"

def fit_wavelet_denoising(x, y, wavelet='db4', level=1, threshold=0.1):
    try:
        if len(x) < 3:
            raise ValueError(f"Insufficient points ({len(x)}) for Wavelet Denoising")
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        if wavelet not in pywt.wavelist():
            raise ValueError(f"Invalid wavelet: {wavelet}")
        max_level = pywt.dwt_max_level(len(y), wavelet)
        if level > max_level:
            raise ValueError(f"Decomposition level {level} exceeds maximum {max_level} for wavelet {wavelet}")
        coeffs_wave = pywt.wavedec(y, wavelet, level=level)
        for i in range(1, len(coeffs_wave)):
            coeffs_wave[i] = pywt.threshold(coeffs_wave[i], threshold * np.max(coeffs_wave[i]), mode='soft')
        smoothed_y = pywt.waverec(coeffs_wave, wavelet)
        if len(smoothed_y) > len(y):
            smoothed_y = smoothed_y[:len(y)]
        elif len(smoothed_y) < len(y):
            smoothed_y = np.pad(smoothed_y, (0, len(y) - len(smoothed_y)), mode='edge')
        r2 = r2_score(y, smoothed_y)
        return [wavelet, level, threshold], r2, f"Wavelet Denoising ({wavelet}, level {level}, threshold {threshold})"
    except Exception as e:
        return None, None, f"Wavelet Denoising fit failed: {str(e)}"
