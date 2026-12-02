from pathlib import Path
import calendar
import re
import pandas as pd

ROOT_PATH = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_PATH / "datasets"

CATEGORY_ROWS = {
    "direct_daily": 11,
    "indirect_daily": 18,
    "non_exempt": 25,
    "exempt": 32,
    "management": 39,
    "leadership": 46,
}

COMPANY_ROWS = {
    "opening_headcount": 5,
    "hires": 6,
    "resigned": 8,
    "closing_headcount": 9,
    "turnover_rate": 10,
}

CATEGORY_OFFSETS = {
    "opening_headcount": 0,
    "hires": 1,
    "resigned": 2,
    "closing_headcount": 5,
    "turnover_rate": 6,
}


def normalize_label(value):
    if pd.isna(value):
        return ""
    return " ".join(str(value).split()).strip().lower()


def validate_layout(raw, filename):
    if raw.shape[0] < 52 or raw.shape[1] < 14:
        raise ValueError(f"{filename}'s layout is unexpected")

    expected_rows = {
        5: "opening hc",
        6: "total hiring",
        8: "total resigned",
        9: "closing hc",
        10: "(% t/o)",
    }

    for category, start_row in CATEGORY_ROWS.items():
        header = normalize_label(raw.iloc[start_row - 1, 1])
        if not header.startswith("***"):
            raise ValueError(f"The position of category {category} has changed in {filename}")

        for offset, label in {
            1: "total hiring",
            2: "total resigned",
            5: "closing hc",
            6: "(% t/o)",
        }.items():
            expected_rows[start_row + offset] = label

    for row, expected in expected_rows.items():
        actual = normalize_label(raw.iloc[row - 1, 1])
        if actual != expected:
            raise ValueError(f"Expected {expected} but got {actual} in {filename}")


def read_numeric(raw, row, column, filename):
    value = raw.iloc[row - 1, column]
    if pd.isna(value) or (isinstance(value, str) and not value.strip()):
        return float("nan")
    try:
        return float(pd.to_numeric(value, errors="raise"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"The value in row {row}, column {column} of {filename} is not numeric") from error


def load_raw_data(data_dir=None):
    directory = Path(data_dir) if data_dir else DATA_DIR
    records = []

    for year, path in discover_source_files(directory):
        filename = path.name
        engine = "xlrd" if path.suffix.lower() == ".xls" else "openpyxl"

        with pd.ExcelFile(path, engine=engine) as workbook:
            sheets = [name for name in workbook.sheet_names if name.strip().lower() == "all"]
            if len(sheets) != 1:
                raise ValueError(f"Expected sheet all in {filename}")

            sheet = sheets[0]
            raw = pd.read_excel(workbook, sheet_name=sheet, header=None)

        validate_layout(raw, filename)

        cutoff = re.search(r"as\s+of\s+([A-Za-z]+)", path.stem, flags=re.IGNORECASE)
        last_month = 12
        if cutoff:
            month_names = {name.lower(): index for index, name in enumerate(calendar.month_name) if name}
            month_names.update({name.lower(): index for index, name in enumerate(calendar.month_abbr) if name})
            label = cutoff.group(1).lower()
            if label not in month_names:
                raise ValueError(f"Unrecognized cutoff month in {filename}")
            last_month = month_names[label]

        for month in range(1, last_month + 1):
            column = month + 1

            opening = read_numeric(raw, COMPANY_ROWS["opening_headcount"], column, filename)
            closing = read_numeric(raw, COMPANY_ROWS["closing_headcount"], column, filename)

            if pd.isna(opening) and pd.isna(closing):
                continue

            if pd.isna(opening) or pd.isna(closing):
                raise ValueError(f"Data is incomplete in {filename}")

            record = {
                "month": pd.Timestamp(year=year, month=month, day=1),
                "source_file": filename,
                "source_sheet": sheet,
                "source_excel_column": column + 1,
            }

            for metric, row in COMPANY_ROWS.items():
                record[f"all_{metric}"] = read_numeric(raw, row, column, filename)

            for category, start_row in CATEGORY_ROWS.items():
                for metric, offset in CATEGORY_OFFSETS.items():
                    record[f"{category}_{metric}"] = read_numeric(raw, start_row + offset, column, filename)

            records.append(record)

    if not records:
        raise ValueError(f"No records under: {directory}")

    data = pd.DataFrame(records).sort_values("month")
    if data["month"].duplicated().any():
        raise ValueError("Duplicate months across source files")

    return data.reset_index(drop=True)


def load_history(data_dir=None):
    data = load_raw_data(data_dir=data_dir)
    latest_month = data["month"].max()
    earliest_month = latest_month - pd.DateOffset(months=59)

    return data.loc[data["month"].between(earliest_month, latest_month)].reset_index(drop=True)


def discover_source_files(directory):
    sources = []

    for path in Path(directory).iterdir():
        if not path.is_file() or path.name.startswith("~$"):
            continue
        if path.suffix.lower() not in [".xls", ".xlsx"]:
            continue
        normalized_name = re.sub(r"[\s_-]+", "", path.stem.lower())
        if "turnoverrate" not in normalized_name:
            continue

        years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", path.stem)
        if len(set(years)) != 1:
            raise ValueError(f"Cannot define year of file: {path.name}")

        sources.append((int(years[0]), path))

    if not sources:
        raise ValueError(f"No files under: {directory}")

    return sorted(sources)
