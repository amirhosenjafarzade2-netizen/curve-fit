# data_input.py - Data loading UI for the Curve Fitting App
#
# Four ways to provide data:
#   1. Excel, multi-line format      (line name in A, x in A / y in B below it, blank row between lines)
#   2. Excel, select columns & rows  (one X column, one or more Y columns, shared row range)
#   3. Excel, custom cell ranges     (any number of lines, each with its own X and Y range, e.g. A2:A40 / C2:C40)
#   4. Paste x and y values          (type or paste straight from Excel / CSV / a list)
#
# Every path ends in the same (lines, lines_param, skipped_lines) triple the rest of the app already uses:
#   lines       -> sorted by x, duplicates averaged if requested (functional modes)
#   lines_param -> original point order and duplicates preserved (parametric modes)

import io
import re

import numpy as np
import pandas as pd
import streamlit as st
from openpyxl.utils import get_column_letter, range_boundaries

from utils import build_line, parse_lines_from_dataframe

SOURCE_MULTI = "Excel file - multi-line format"
SOURCE_COLUMNS = "Excel file - select columns and rows"
SOURCE_RANGES = "Excel file - custom cell ranges"
SOURCE_PASTE = "Paste x and y values"
SOURCES = [SOURCE_MULTI, SOURCE_COLUMNS, SOURCE_RANGES, SOURCE_PASTE]

LAYOUT_PAIRS = "Two columns (one x, y pair per row)"
LAYOUT_LISTS = "Separate X list and Y list"


# ══════════════════════════════════════════════════════════════════════════════
# Pure parsing helpers (no Streamlit) - these are easy to unit test
# ══════════════════════════════════════════════════════════════════════════════

def _to_float(token):
    """Parse one pasted token. Accepts '1.5', '1,5' (decimal comma), '1e-3' and trailing separators."""
    t = str(token).strip().strip(',').strip().replace(' ', '')
    if t.count(',') == 1:
        t = t.replace(',', '.')
    try:
        return float(t)
    except ValueError:
        return np.nan


def _split_pair_row(row):
    """Split one 'x y' row on tab / semicolon / whitespace / comma. Returns a list of tokens."""
    row = row.strip()
    if '\t' in row or ';' in row:
        return [t.strip() for t in re.split(r'[\t;]+', row) if t.strip()]
    tokens = row.split()
    if len(tokens) == 2:
        return tokens                      # "1 2", "1, 2" or "1,5 2,5" (decimal commas)
    return [t.strip() for t in row.split(',') if t.strip()]   # "1,2" or "1 , 2"


def parse_xy_pairs(text):
    """
    Parse pasted text with one x,y pair per row.
    Returns: (x_values, y_values, problems) where problems is a list of human-readable messages.
    A first row that is entirely text is treated as a header and skipped.
    """
    x_vals, y_vals, problems = [], [], []
    rows = [r for r in text.splitlines() if r.strip()]
    for i, row in enumerate(rows):
        tokens = _split_pair_row(row)
        if len(tokens) != 2:
            problems.append(f"row {i + 1} has {len(tokens)} values (expected 2): '{row.strip()[:40]}'")
            continue
        x, y = _to_float(tokens[0]), _to_float(tokens[1])
        if np.isnan(x) or np.isnan(y):
            if i == 0 and np.isnan(x) and np.isnan(y):
                continue                   # header row such as "x  y"
            problems.append(f"row {i + 1} is not numeric: '{row.strip()[:40]}'")
            continue
        x_vals.append(x)
        y_vals.append(y)
    return x_vals, y_vals, problems


def _tokenize_list(text):
    text = text.strip()
    if not text:
        return []
    if not re.search(r'[\s;]', text):                        # "1,2,3" -> comma separated
        return [t for t in text.split(',') if t.strip()]
    tokens = [t.strip(',') for t in re.split(r'[\s;]+', text)]
    out = []
    for t in tokens:
        if not t:
            continue
        # "1,5" alone is a decimal comma; "1,2,3" is a list
        if ',' in t and not re.fullmatch(r'[-+]?\d+,\d+(?:[eE][-+]?\d+)?', t):
            out.extend(p for p in t.split(',') if p)
        else:
            out.append(t)
    return out


def parse_number_list(text):
    """
    Parse a pasted list of numbers separated by newlines, spaces, tabs, semicolons or commas.
    Returns: (values, problems)
    """
    values, problems = [], []
    for i, tok in enumerate(_tokenize_list(text)):
        v = _to_float(tok)
        if np.isnan(v):
            problems.append(f"value {i + 1} is not numeric: '{tok[:20]}'")
        else:
            values.append(v)
    return values, problems


def parse_cell_range(df, ref):
    """
    Read an Excel-style range such as 'A2:A50' (one column) or 'A1:K1' (one row) from a sheet DataFrame.
    Ranges that run past the used area of the sheet are clipped, so 'A2:A1000' is fine.
    Returns: pandas Series with a fresh 0..n-1 index.
    """
    ref = str(ref).strip().replace('$', '').upper()
    if not ref or ref == 'NAN':
        raise ValueError("range is empty")
    try:
        c1, r1, c2, r2 = range_boundaries(ref)
    except Exception:
        raise ValueError(f"'{ref}' is not a valid range (example: A2:A50)")
    if c1 is None or c2 is None:
        raise ValueError(f"'{ref}' needs column letters (example: A2:A50)")
    r1 = r1 or 1
    r2 = min(r2 or df.shape[0], df.shape[0])
    c2 = min(c2, df.shape[1])
    if c1 > df.shape[1] or r1 > df.shape[0] or r2 < r1:
        raise ValueError(f"'{ref}' is outside the used area of the sheet")
    if c1 == c2:
        return df.iloc[r1 - 1:r2, c1 - 1].reset_index(drop=True)
    if r1 == r2:
        return df.iloc[r1 - 1, c1 - 1:c2].reset_index(drop=True)
    raise ValueError(f"'{ref}' must be a single column or a single row")


def _coerce_numeric(series):
    """Numeric conversion that also accepts text cells with decimal commas."""
    cleaned = series.map(lambda v: v.strip().replace(',', '.') if isinstance(v, str) else v)
    return pd.to_numeric(cleaned, errors='coerce')


def numeric_pairs(x_cells, y_cells):
    """
    Convert two equally long Series to float arrays.
    Returns: (x, y, n_text_cells) where n_text_cells counts non-empty cells that were not numbers.
    """
    if len(x_cells) != len(y_cells):
        raise ValueError(f"X has {len(x_cells)} cells but Y has {len(y_cells)} - the ranges must be the same length")
    xn, yn = _coerce_numeric(x_cells), _coerce_numeric(y_cells)
    n_text = int(((x_cells.notna() & xn.isna()) | (y_cells.notna() & yn.isna())).sum())
    return xn.to_numpy(dtype=float), yn.to_numpy(dtype=float), n_text


# ══════════════════════════════════════════════════════════════════════════════
# Excel reading (cached so the file is not re-parsed on every Streamlit rerun)
# ══════════════════════════════════════════════════════════════════════════════

def _engine(ext):
    return 'xlrd' if ext == 'xls' else 'openpyxl'


@st.cache_data(show_spinner=False)
def _sheet_names(file_bytes, ext):
    return pd.ExcelFile(io.BytesIO(file_bytes), engine=_engine(ext)).sheet_names


@st.cache_data(show_spinner=False)
def _read_sheet(file_bytes, ext, sheet):
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet, header=None, engine=_engine(ext))


def _upload_sheet():
    """File uploader + sheet picker. Returns the sheet as a header-less DataFrame, or None."""
    uploaded = st.file_uploader("Upload Excel file", type=["xlsx", "xlsm", "xls"])
    if uploaded is None:
        return None
    ext = uploaded.name.rsplit('.', 1)[-1].lower()
    data = uploaded.getvalue()
    try:
        names = _sheet_names(data, ext)
        sheet = names[0] if len(names) == 1 else st.selectbox("Sheet", names)
        df = _read_sheet(data, ext, sheet)
    except Exception as e:
        raise ValueError(f"Failed to read Excel file: {e}")
    if df.empty:
        raise ValueError("The selected sheet is empty.")
    return df


def _show_sheet_preview(df, n_rows=15):
    """Preview with Excel-style column letters and row numbers so ranges are easy to pick."""
    prev = df.head(n_rows).copy()
    prev = prev.astype(object).where(prev.notna(), "").astype(str)
    prev.columns = [get_column_letter(i + 1) for i in range(prev.shape[1])]
    prev.index = range(1, len(prev) + 1)
    with st.expander(f"Sheet preview (first {len(prev)} of {df.shape[0]} rows)", expanded=True):
        st.dataframe(prev)


# ══════════════════════════════════════════════════════════════════════════════
# Source-specific UI. Each returns a list of raw specs: (name, x, y, has_invalid)
# ══════════════════════════════════════════════════════════════════════════════

def _columns_ui(df):
    """One X column + one or more Y columns over a shared row range. One line per Y column."""
    n_rows, n_cols = df.shape
    letters = [get_column_letter(i + 1) for i in range(n_cols)]

    def label(i):
        col = df.iloc[:, i].dropna()
        return f"{letters[i]}  ({str(col.iloc[0])[:18] if len(col) else 'empty'})"

    x_idx = st.selectbox("X column", range(n_cols), index=0, format_func=label)
    y_idx = st.multiselect("Y column(s) - each one becomes a line", range(n_cols),
                           default=[1] if n_cols > 1 else [0], format_func=label)
    c1, c2 = st.columns(2)
    start = int(c1.number_input("First row", min_value=1, max_value=n_rows, value=1))
    end = int(c2.number_input("Last row", min_value=1, max_value=n_rows, value=n_rows))
    if end < start:
        raise ValueError("Last row must not be before the first row.")

    first = df.iloc[start - 1, [x_idx] + list(y_idx)]
    looks_like_header = bool((first.notna() & pd.to_numeric(first, errors='coerce').isna()).any())
    has_header = st.checkbox("First row of the range is a header (use it as the line name)", value=looks_like_header)
    if not y_idx:
        raise ValueError("Select at least one Y column.")

    data_start = start + 1 if has_header else start
    if data_start > end:
        raise ValueError("No data rows left after the header row.")

    specs = []
    for yi in y_idx:
        if yi == x_idx:
            st.warning(f"Column {letters[yi]} is selected as both X and Y - skipped.")
            continue
        name = str(df.iloc[start - 1, yi]).strip() if has_header and pd.notna(df.iloc[start - 1, yi]) else f"Column {letters[yi]}"
        x, y, n_text = numeric_pairs(df.iloc[data_start - 1:end, x_idx].reset_index(drop=True),
                                     df.iloc[data_start - 1:end, yi].reset_index(drop=True))
        if n_text:
            st.warning(f"'{name}': {n_text} non-numeric cell(s) ignored.")
        specs.append((name, x, y, n_text > 0))
    return specs


def _ranges_ui(df):
    """Free-form table: one row per line with its own X and Y range."""
    st.markdown("Enter one row per line. Ranges use Excel notation: a column (`A2:A40`) or a row (`A1:K1`). "
                "Add rows with the **+** at the bottom of the table.")
    first_is_text = isinstance(df.iloc[0, 0], str)
    first = 2 if first_is_text else 1
    default = pd.DataFrame({
        "Line name": ["Line 1"],
        "X range": [f"A{first}:A{df.shape[0]}"],
        "Y range": [f"B{first}:B{df.shape[0]}" if df.shape[1] > 1 else f"A{first}:A{df.shape[0]}"],
    })
    edited = st.data_editor(default, num_rows="dynamic", hide_index=True)

    specs = []
    for i, row in edited.iterrows():
        x_ref, y_ref = row.get("X range"), row.get("Y range")
        if pd.isna(x_ref) and pd.isna(y_ref):
            continue                       # blank row
        name = str(row.get("Line name")).strip() if pd.notna(row.get("Line name")) and str(row.get("Line name")).strip() else f"Line {len(specs) + 1}"
        try:
            x_cells, y_cells = parse_cell_range(df, x_ref), parse_cell_range(df, y_ref)
            x, y, n_text = numeric_pairs(x_cells, y_cells)
        except ValueError as e:
            st.warning(f"'{name}': {e}")
            continue
        if n_text:
            st.warning(f"'{name}': {n_text} non-numeric cell(s) ignored (is a header row inside the range?).")
        specs.append((name, x, y, n_text > 0))
    return specs


def _paste_ui():
    """Paste x and y values for one or more lines."""
    c1, c2 = st.columns([1, 2])
    n_lines = int(c1.number_input("Number of lines", min_value=1, max_value=20, value=1))
    layout = c2.radio("Paste layout", [LAYOUT_PAIRS, LAYOUT_LISTS])
    tag = "pairs" if layout == LAYOUT_PAIRS else "lists"
    st.caption("Separators can be tabs (copied from Excel), spaces, commas or semicolons; decimal commas (1,5) work too. "
               "A text header row is skipped automatically.")

    specs = []
    for i in range(n_lines):
        with st.expander(f"Line {i + 1}", expanded=(i == 0)):
            name = st.text_input("Line name", value=f"Line {i + 1}", key=f"paste_name_{i}").strip() or f"Line {i + 1}"
            if layout == LAYOUT_PAIRS:
                text = st.text_area("x and y values", height=180, key=f"paste_{tag}_{i}",
                                    placeholder="x    y\n0    1.2\n1    2.4\n2    3.9")
                if not text.strip():
                    continue
                x, y, problems = parse_xy_pairs(text)
            else:
                cx, cy = st.columns(2)
                tx = cx.text_area("x values", height=180, key=f"paste_x_{i}", placeholder="0, 1, 2, 3")
                ty = cy.text_area("y values", height=180, key=f"paste_y_{i}", placeholder="1.2, 2.4, 3.9, 5.1")
                if not tx.strip() and not ty.strip():
                    continue
                x, px = parse_number_list(tx)
                y, py = parse_number_list(ty)
                problems = [f"x: {p}" for p in px] + [f"y: {p}" for p in py]
                if len(x) != len(y):
                    st.error(f"'{name}': {len(x)} x values but {len(y)} y values - they must match.")
                    continue
            if problems:
                st.warning(f"'{name}': " + "; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""))
            specs.append((name, np.array(x, dtype=float), np.array(y, dtype=float), bool(problems)))
    return specs


# ══════════════════════════════════════════════════════════════════════════════
# Assembly
# ══════════════════════════════════════════════════════════════════════════════

def _unique_name(name, seen):
    seen[name] = seen.get(name, 0) + 1
    return name if seen[name] == 1 else f"{name} ({seen[name]})"


def _finalize(specs, average_duplicates):
    """Turn raw specs into (lines, lines_param, skipped_lines) via the shared build_line routine."""
    lines, lines_param, skipped = [], [], []
    seen = {}
    for name, x, y, invalid in specs:
        name = _unique_name(name, seen)       # other modules look lines up by name, so keep them unique
        line = build_line(name, x, y, 2, average_duplicates, True, invalid)
        line_param = build_line(name, x, y, 2, False, False, invalid)
        if line is None or line_param is None:
            st.warning(f"Line '{name}': fewer than 2 valid points - skipped.")
            continue
        if line[3] and not average_duplicates:
            skipped.append(name)
        lines.append(line)
        lines_param.append(line_param)
    return lines, lines_param, skipped


def _summary(lines):
    with st.expander("Parsed data summary"):
        st.dataframe(pd.DataFrame({
            "Line": [l[0] for l in lines],
            "Points": [len(l[1]) for l in lines],
            "x min": [float(np.min(l[1])) for l in lines],
            "x max": [float(np.max(l[1])) for l in lines],
            "y min": [float(np.min(l[2])) for l in lines],
            "y max": [float(np.max(l[2])) for l in lines],
        }))


def load_data_ui(average_duplicates=True):
    """
    Render the data source selector and return (lines, lines_param, skipped_lines),
    or None when no usable data has been provided yet.
    Line tuples: (line_name, x, y, has_duplicates, has_invalid_x)
    """
    source = st.radio("Data source", SOURCES)

    try:
        if source == SOURCE_PASTE:
            lines, lines_param, skipped = _finalize(_paste_ui(), average_duplicates)

        else:
            df = _upload_sheet()
            if df is None:
                return None

            if source == SOURCE_MULTI:
                warnings = []
                lines, skipped = parse_lines_from_dataframe(df, average_duplicates=average_duplicates, warnings=warnings)
                # Parametric modes: keep original order and every point
                lines_param, _ = parse_lines_from_dataframe(df, average_duplicates=False, sort_by_x=False)
                if warnings:
                    with st.expander(f"{len(warnings)} parsing warning(s)"):
                        for w in warnings[:50]:
                            st.write(w)
            else:
                _show_sheet_preview(df)
                specs = _columns_ui(df) if source == SOURCE_COLUMNS else _ranges_ui(df)
                lines, lines_param, skipped = _finalize(specs, average_duplicates)
    except ValueError as e:
        st.error(str(e))
        return None

    if not lines:
        if source != SOURCE_PASTE:
            st.error("No valid lines found.")
        return None
    _summary(lines)
    return lines, lines_param, skipped
