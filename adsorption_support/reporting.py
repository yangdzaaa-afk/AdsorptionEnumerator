"""Write portable adsorption manifests, rejection records, and an Excel view.

CSV and JSON need only the standard library. Excel export is optional and
uses xlsxwriter when installed; the scientific sampler never depends on it.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime
import csv
import getpass
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile


_STATUSES = (
    "duplicate",
    "similarity",
    "collision",
    "periodic_collision",
    "below_surface",
    "outside_cell",
    "invalid",
)
_STAT_KEYS = ("attempted", "accepted", *_STATUSES, "status")


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "as_dict"):
        return value.as_dict()
    raise TypeError(f"Cannot serialize {type(value).__name__} in adsorption metadata")


def _table_value(value):
    if hasattr(value, "tolist") and getattr(value, "ndim", 0) > 0:
        return json.dumps(value.tolist(), ensure_ascii=False, default=_json_default)
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=_json_default)
    if isinstance(value, (Path, date, datetime)):
        return _json_default(value)
    if hasattr(value, "item"):
        return value.item()
    return value


def _columns(rows, required):
    columns = list(required)
    for record in rows:
        for key in record:
            if key not in columns:
                columns.append(key)
    return columns


def _write_csv(path, records, headers):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(
            {key: _table_value(record.get(key)) for key in headers}
            for record in records
        )


def _load_xlsxwriter():
    import xlsxwriter

    return xlsxwriter


def _write_cell(worksheet, row, column, value, styles):
    value = _table_value(value)
    if value is None:
        worksheet.write_blank(row, column, None, styles["text"])
    elif isinstance(value, bool):
        worksheet.write_boolean(row, column, value, styles["text"])
    elif isinstance(value, Integral):
        worksheet.write_number(row, column, int(value), styles["integer"])
    elif isinstance(value, Real) and math.isfinite(value):
        worksheet.write_number(row, column, float(value), styles["number"])
    else:
        # Explicit string writing preserves SMILES, filenames, and literal
        # values beginning with '=' instead of converting them into formulas.
        worksheet.write_string(row, column, str(value), styles["text"])


def _write_sheet(workbook, name, records, headers, styles):
    sheet = workbook.add_worksheet(name)
    sheet.hide_gridlines(2)
    sheet.freeze_panes(1, 0)
    sheet.set_row(0, 34)
    sheet.write_row(0, 0, headers, styles["header"])
    widths = []
    for column, key in enumerate(headers):
        lengths = [len(str(key))]
        lengths.extend(
            len(str(_table_value(record.get(key)) or "")) for record in records
        )
        width = min(60, max(12, max(lengths) + 2))
        widths.append(width)
        sheet.set_column(column, column, width)
    for row_number, record in enumerate(records, start=1):
        height_lines = 1
        for column, key in enumerate(headers):
            value = record.get(key)
            _write_cell(sheet, row_number, column, value, styles)
            if isinstance(_table_value(value), str):
                lines = sum(
                    max(1, math.ceil(len(line) / max(1, widths[column] - 2)))
                    for line in str(_table_value(value)).splitlines()
                )
                height_lines = max(height_lines, min(4, lines))
        sheet.set_row(row_number, 16 * height_lines)
    sheet.autofilter(0, 0, max(len(records), 1), len(headers) - 1)
    sheet.set_landscape()
    sheet.fit_to_pages(1, 0)
    sheet.repeat_rows(0)
    return sheet


def _summary(metadata, metadata_path):
    records = [
        {"field": f"stats.{key}", "value": metadata["stats"].get(key)}
        for key in _STAT_KEYS
    ]
    records.append({"field": "metadata_json", "value": str(metadata_path)})

    def append_scalars(prefix, values):
        for key, value in values.items():
            field = f"{prefix}.{key}" if prefix else key
            if key in ("stats", "reports") and not prefix:
                continue
            if isinstance(value, dict):
                append_scalars(field, value)
            elif not isinstance(value, (list, tuple)):
                records.append({"field": field, "value": value})

    append_scalars("", metadata)
    return records


def _write_xlsx(xlsxwriter, path, rows, rejections, metadata, metadata_path):
    options = {
        "constant_memory": True,
        "strings_to_formulas": False,
        "strings_to_urls": False,
        "strings_to_numbers": False,
    }
    with xlsxwriter.Workbook(str(path), options) as workbook:
        workbook.set_properties(
            {
                "title": "Adsorption configurations",
                "author": getpass.getuser(),
                "subject": "Generated configurations and candidate rejection records",
                "comments": "",
            }
        )
        styles = {
            "header": workbook.add_format(
                {
                    "bold": True,
                    "font_color": "#FFFFFF",
                    "bg_color": "#23445B",
                    "valign": "vcenter",
                    "text_wrap": True,
                }
            ),
            "text": workbook.add_format({"valign": "top", "text_wrap": True}),
            "integer": workbook.add_format({"num_format": "0", "valign": "top"}),
            "number": workbook.add_format({"num_format": "0.000000", "valign": "top"}),
        }
        _write_sheet(
            workbook,
            "summary",
            _summary(metadata, metadata_path),
            ["field", "value"],
            styles,
        )
        _write_sheet(
            workbook,
            "configurations",
            rows,
            _columns(rows, ["file", "status"]),
            styles,
        )
        _write_sheet(
            workbook,
            "rejections",
            rejections,
            _columns(rejections, ["status", "reason"]),
            styles,
        )


def _column_types(records, headers):
    """Retain the CSV-to-XLSX cell types needed by a later export retry."""
    result = {}
    for key in headers:
        values = [record.get(key) for record in records if record.get(key) is not None]
        if not values:
            result[key] = "text"
        elif all(isinstance(value, bool) for value in values):
            result[key] = "boolean"
        elif all(isinstance(value, Integral) and not isinstance(value, bool) for value in values):
            result[key] = "integer"
        elif all(isinstance(value, Real) and not isinstance(value, bool) for value in values):
            result[key] = "number"
        elif all(isinstance(value, (dict, list, tuple)) or
                 (hasattr(value, "tolist") and getattr(value, "ndim", 0) > 0)
                 for value in values):
            result[key] = "json"
        else:
            result[key] = "text"
    return result


def _csv_records(path, schema):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    for record in records:
        for key, kind in schema.items():
            value = record.get(key)
            if value in (None, ""):
                if kind != "text":
                    record[key] = None
            elif kind == "boolean":
                record[key] = value.casefold() == "true"
            elif kind == "integer":
                record[key] = int(value)
            elif kind == "number":
                record[key] = float(value)
            elif kind == "json":
                record[key] = json.loads(value)
    return records


def _save_metadata(path, metadata):
    """Atomically replace core metadata so an XLSX fault cannot erase it."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2,
                      default=_json_default, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _try_xlsx(output, rows, rejections, metadata, metadata_path, xlsx_path):
    temporary = None
    try:
        xlsxwriter = _load_xlsxwriter()
        with tempfile.NamedTemporaryFile(prefix=".adsorption-report-", suffix=".xlsx",
                                         dir=output, delete=False) as handle:
            temporary = Path(handle.name)
        metadata["reports"]["xlsx"] = str(xlsx_path)
        metadata.pop("report_note", None)
        metadata.pop("report_error", None)
        _write_xlsx(xlsxwriter, temporary, rows, rejections, metadata, metadata_path)
        os.replace(temporary, xlsx_path)
    except Exception as error:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        metadata["reports"]["xlsx"] = None
        reason = "xlsxwriter is unavailable" if isinstance(error, ImportError) else "Excel export failed"
        metadata["report_note"] = (
            f"Excel report was not generated because {reason}; candidate CSV and metadata are saved. "
            "Retry with adsorption_support.reporting.retry_xlsx_export(output_dir)."
        )
        metadata["report_error"] = f"{type(error).__name__}: {error}"
    _save_metadata(metadata_path, metadata)
    return metadata["reports"]


def write_reports(
    output: Path, rows: list[dict], rejections: list[dict], metadata: dict
) -> dict:
    """Write one run's reports and return their absolute paths.

    The caller provides its unique run directory and actual counters in
    ``metadata['stats']``. Provided counters and execution status are retained;
    missing counters can be filled from the supplied manifest/rejection rows.
    ``metadata`` is updated with report paths and an explicit optional-export
    note so callers can display the same information saved in metadata.json.
    """
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    accepted = [dict(record) for record in rows]
    rejected = [dict(record) for record in rejections]
    for record in accepted:
        record.setdefault("status", "accepted")
    for record in rejected:
        record.setdefault("reason", record.get("rejection_reason", "Not provided"))
        record.setdefault(
            "status", record["reason"] if record["reason"] in _STATUSES else "rejected"
        )
    counts = Counter(str(record["status"]) for record in rejected)
    stats = metadata.setdefault("stats", {})
    stats.setdefault("attempted", len(accepted) + len(rejected))
    stats.setdefault("accepted", len(accepted))
    for status in _STATUSES:
        stats.setdefault(status, counts[status])
    stats.setdefault("status", metadata.get("status", "Not provided"))

    csv_path = output / "manifest.csv"
    rejections_path = output / "rejections.csv"
    metadata_path = output / "metadata.json"
    xlsx_path = output / "adsorption_report.xlsx"
    reports = {
        "csv": str(csv_path),
        "xlsx": None,
        "rejections_csv": str(rejections_path),
        "metadata": str(metadata_path),
    }
    _write_csv(csv_path, accepted, _columns(accepted, ["file", "status"]))
    _write_csv(rejections_path, rejected, _columns(rejected, ["status", "reason"]))
    metadata["xlsx_retry_schema"] = {
        "manifest": _column_types(accepted, _columns(accepted, ["file", "status"])),
        "rejections": _column_types(rejected, _columns(rejected, ["status", "reason"])),
    }
    metadata["reports"] = reports.copy()
    metadata["report_note"] = "Excel report export is pending; candidate CSV and metadata are saved."
    _save_metadata(metadata_path, metadata)
    return _try_xlsx(output, accepted, rejected, metadata, metadata_path, xlsx_path)


def retry_xlsx_export(output: Path) -> dict:
    """Retry optional Excel export from an already complete run directory.

    Candidate/rejection rows are read back from the durable CSV files and
    typed using the schema persisted in metadata.json. A failed retry leaves
    those core files unchanged and records the new error in metadata.json.
    """
    output = Path(output).expanduser().resolve()
    metadata_path = output / "metadata.json"
    csv_path = output / "manifest.csv"
    rejections_path = output / "rejections.csv"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schema = metadata.get("xlsx_retry_schema", {})
    rows = _csv_records(csv_path, schema.get("manifest", {}))
    rejections = _csv_records(rejections_path, schema.get("rejections", {}))
    reports = dict(metadata.get("reports", {}))
    reports.update(csv=str(csv_path), rejections_csv=str(rejections_path),
                   metadata=str(metadata_path))
    reports["xlsx"] = None
    metadata["reports"] = reports
    return _try_xlsx(output, rows, rejections, metadata, metadata_path,
                     output / "adsorption_report.xlsx")
