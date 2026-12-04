"""Standard-library tests can also run in the separate office environment."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from adsorption_support.reporting import retry_xlsx_export, write_reports


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="adsorption-report-tests-")
        self.output = Path(self.directory.name) / "one-run"

    def tearDown(self):
        self.directory.cleanup()

    def test_csv_json_fallback_keeps_all_columns_rows_and_rejection_reasons(self):
        rows = [{"file": "构型/site1/POSCAR", "height": 2.0, "anchor": 1, "zero": 0}]
        rejections = [
            {"candidate_id": 2, "status": "collision", "reason": "too close: 0.20 Å"},
            {"candidate_id": 3, "status": "periodic_collision", "reason": "periodic image"},
            {"candidate_id": 4, "reason": "duplicate"},
        ]
        metadata = {"input": "二氧化碳", "stats": {"status": "cancelled"}, "config": {"path": self.output}}
        with patch("adsorption_support.reporting._load_xlsxwriter", side_effect=ImportError("test missing module")):
            paths = write_reports(self.output, rows, rejections, metadata)
        assert paths["xlsx"] is None
        for key in ("csv", "rejections_csv", "metadata"):
            self.assertTrue(Path(paths[key]).is_absolute())
            self.assertTrue(Path(paths[key]).is_file())
        self.assertTrue(Path(paths["csv"]).read_bytes().startswith(b"\xef\xbb\xbf"))
        with Path(paths["csv"]).open(encoding="utf-8-sig", newline="") as handle:
            manifest = list(csv.DictReader(handle))
        self.assertEqual(manifest[0]["height"], "2.0")
        self.assertEqual(manifest[0]["zero"], "0")
        self.assertEqual(manifest[0]["status"], "accepted")
        with Path(paths["rejections_csv"]).open(encoding="utf-8-sig", newline="") as handle:
            rejected = list(csv.DictReader(handle))
        self.assertEqual(len(rejected), 3)
        self.assertEqual(rejected[0]["reason"], "too close: 0.20 Å")
        saved = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["stats"]["attempted"], 4)
        self.assertEqual(saved["stats"]["accepted"], 1)
        self.assertEqual(saved["stats"]["collision"], 1)
        self.assertEqual(saved["stats"]["periodic_collision"], 1)
        self.assertEqual(saved["stats"]["duplicate"], 1)
        self.assertEqual(saved["stats"]["status"], "cancelled")
        self.assertIn("xlsxwriter is unavailable", saved["report_note"])
        self.assertEqual(saved["config"]["path"], str(self.output))
        self.assertNotIn("status", rows[0])

    def test_supplied_stats_are_not_replaced_by_incomplete_manifest(self):
        metadata = {"stats": {"attempted": 120, "accepted": 50, "status": "cancelled"}}
        with patch("adsorption_support.reporting._load_xlsxwriter", side_effect=ImportError("missing")):
            paths = write_reports(self.output, [], [], metadata)
        saved = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["stats"]["attempted"], 120)
        self.assertEqual(saved["stats"]["accepted"], 50)
        self.assertEqual(saved["stats"]["status"], "cancelled")

    def test_empty_reports_have_machine_readable_headers(self):
        with patch("adsorption_support.reporting._load_xlsxwriter", side_effect=ImportError("missing")):
            paths = write_reports(self.output, [], [], {})
        self.assertEqual(Path(paths["csv"]).read_text(encoding="utf-8-sig").strip(), "file,status")
        self.assertEqual(Path(paths["rejections_csv"]).read_text(encoding="utf-8-sig").strip(), "status,reason")

    def test_excel_runtime_failure_preserves_core_before_export_and_can_retry(self):
        rows = [{"file": "000006.vasp", "height": 2.25, "index": 7,
                 "literal": "=CO2", "flag": True, "contacts": [{"image": [-1, 0, 0]}]}]
        rejections = [{"candidate_id": 2, "reason": "periodic_collision"}]
        self.output.mkdir()
        candidate = self.output / "000006.vasp"
        candidate.write_bytes(b"existing candidate coordinates")

        def failing_export(writer, path, accepted, rejected, metadata, metadata_path):
            # These checks run inside the Excel writer: the core evidence
            # must already be readable before optional work starts.
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["stats"]["status"], "completed")
            self.assertEqual(saved["stats"]["accepted"], 1)
            self.assertIsNone(saved["reports"]["xlsx"])
            self.assertTrue((self.output / "manifest.csv").is_file())
            self.assertTrue((self.output / "rejections.csv").is_file())
            path.write_bytes(b"incomplete workbook")
            raise OSError("simulated workbook close failure")

        with patch("adsorption_support.reporting._load_xlsxwriter", return_value=object()), \
             patch("adsorption_support.reporting._write_xlsx", side_effect=failing_export):
            paths = write_reports(self.output, rows, rejections, {"stats": {"status": "completed"}})
        self.assertIsNone(paths["xlsx"])
        saved = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        self.assertIn("OSError: simulated workbook close failure", saved["report_error"])
        self.assertIn("retry_xlsx_export", saved["report_note"])
        self.assertFalse((self.output / "adsorption_report.xlsx").exists())
        self.assertFalse(list(self.output.glob(".adsorption-report-*")))
        original_csv = {key: Path(paths[key]).read_bytes() for key in ("csv", "rejections_csv")}

        def successful_export(writer, path, accepted, rejected, metadata, metadata_path):
            self.assertEqual(accepted[0], {**rows[0], "status": "accepted"})
            self.assertIsInstance(accepted[0]["height"], float)
            self.assertIsInstance(accepted[0]["index"], int)
            self.assertIs(accepted[0]["flag"], True)
            self.assertEqual(rejected[0]["candidate_id"], 2)
            path.write_bytes(b"complete workbook")

        with patch("adsorption_support.reporting._load_xlsxwriter", return_value=object()), \
             patch("adsorption_support.reporting._write_xlsx", side_effect=successful_export):
            retried = retry_xlsx_export(self.output)
        self.assertEqual(Path(retried["xlsx"]).read_bytes(), b"complete workbook")
        self.assertEqual(candidate.read_bytes(), b"existing candidate coordinates")
        self.assertTrue(all(Path(paths[key]).read_bytes() == content for key, content in original_csv.items()))
        saved = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["reports"], retried)
        self.assertNotIn("report_error", saved)
        self.assertNotIn("report_note", saved)

    def test_retry_reads_current_directory_after_moving_results(self):
        with patch("adsorption_support.reporting._load_xlsxwriter", side_effect=ImportError("missing")):
            write_reports(self.output, [{"file": "one.vasp", "height": 2.0}], [], {})
        moved = self.output.with_name("移动后的结果")
        self.output.rename(moved)
        moved = moved.resolve()

        def export(writer, path, accepted, rejected, metadata, metadata_path):
            self.assertEqual(accepted[0]["file"], "one.vasp")
            self.assertEqual(metadata_path.parent, moved)
            path.write_bytes(b"moved workbook")

        with patch("adsorption_support.reporting._load_xlsxwriter", return_value=object()), \
             patch("adsorption_support.reporting._write_xlsx", side_effect=export):
            paths = retry_xlsx_export(moved)
        self.assertTrue(all(Path(value).parent == moved for value in paths.values()))
        self.assertFalse(self.output.exists())

    def test_failed_retry_does_not_replace_existing_complete_workbook(self):
        with patch("adsorption_support.reporting._load_xlsxwriter", side_effect=ImportError("missing")):
            write_reports(self.output, [], [], {})
        workbook = self.output / "adsorption_report.xlsx"
        workbook.write_bytes(b"previous complete workbook")

        def failing_export(writer, path, *args):
            path.write_bytes(b"partial replacement")
            raise RuntimeError("simulated serialization failure")

        with patch("adsorption_support.reporting._load_xlsxwriter", return_value=object()), \
             patch("adsorption_support.reporting._write_xlsx", side_effect=failing_export):
            paths = retry_xlsx_export(self.output)
        self.assertIsNone(paths["xlsx"])
        self.assertEqual(workbook.read_bytes(), b"previous complete workbook")
        saved = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        self.assertIn("RuntimeError: simulated serialization failure", saved["report_error"])
        self.assertFalse(list(self.output.glob(".adsorption-report-*")))

    @unittest.skipUnless(importlib.util.find_spec("xlsxwriter"), "xlsxwriter not in this environment")
    def test_excel_has_typed_values_all_sheets_filters_freezing_and_no_formulas(self):
        paths = write_reports(
            self.output,
            [{"file": "site1/POSCAR", "height": 2.25, "index": 7, "literal": "=CO2", "flag": True}],
            [{"candidate": 2, "status": "outside_cell", "reason": "atom leaves vacuum"}],
            {"stats": {"status": "completed"}, "config": {"height": 2.25}},
        )
        self.assertIsNotNone(paths["xlsx"])
        namespace = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        with ZipFile(paths["xlsx"]) as archive:
            self.assertIsNone(archive.testzip())
            workbook = ET.fromstring(archive.read("xl/workbook.xml"))
            self.assertEqual([s.attrib["name"] for s in workbook.find("m:sheets", namespace)], ["summary", "configurations", "rejections"])
            for index in range(1, 4):
                xml = ET.fromstring(archive.read(f"xl/worksheets/sheet{index}.xml"))
                self.assertIsNotNone(xml.find("m:autoFilter", namespace))
                self.assertIsNotNone(xml.find("m:sheetViews/m:sheetView/m:pane", namespace))
                self.assertEqual(xml.findall(".//m:f", namespace), [])
            sheet = ET.fromstring(archive.read("xl/worksheets/sheet2.xml"))
            cells = {c.attrib["r"]: c for c in sheet.findall(".//m:c", namespace)}
            self.assertEqual(cells["C2"].find("m:v", namespace).text, "2.25")
            self.assertNotIn("t", cells["C2"].attrib)
            self.assertEqual(cells["D2"].find("m:v", namespace).text, "7")
            self.assertEqual(cells["E2"].find("m:is/m:t", namespace).text, "=CO2")
            self.assertEqual(cells["F2"].attrib["t"], "b")
            for filename in archive.namelist():
                if filename.endswith((".xml", ".rels")):
                    ET.fromstring(archive.read(filename))
        saved = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["reports"], paths)

    @unittest.skipUnless(importlib.util.find_spec("xlsxwriter"), "xlsxwriter not in this environment")
    def test_real_excel_retry_recovers_typed_cells_after_export_failure(self):
        with patch("adsorption_support.reporting._write_xlsx", side_effect=OSError("retry this export")):
            failed = write_reports(
                self.output,
                [{"file": "one.vasp", "index": 3, "height": 2.5, "flag": True,
                  "literal": "=CO2", "contacts": [{"image": [-1, 0, 0]}]}],
                [], {"stats": {"status": "completed"}},
            )
        self.assertIsNone(failed["xlsx"])
        csv_snapshot = Path(failed["csv"]).read_bytes()
        paths = retry_xlsx_export(self.output)
        self.assertIsNotNone(paths["xlsx"])
        self.assertEqual(Path(paths["csv"]).read_bytes(), csv_snapshot)
        namespace = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        with ZipFile(paths["xlsx"]) as archive:
            self.assertIsNone(archive.testzip())
            sheet = ET.fromstring(archive.read("xl/worksheets/sheet2.xml"))
            cells = {cell.attrib["r"]: cell for cell in sheet.findall(".//m:c", namespace)}
            self.assertEqual(cells["C2"].find("m:v", namespace).text, "3")
            self.assertEqual(cells["D2"].find("m:v", namespace).text, "2.5")
            self.assertEqual(cells["E2"].attrib["t"], "b")
            self.assertEqual(cells["F2"].find("m:is/m:t", namespace).text, "=CO2")
            self.assertEqual(json.loads(cells["G2"].find("m:is/m:t", namespace).text),
                             [{"image": [-1, 0, 0]}])
        metadata = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        self.assertNotIn("report_error", metadata)
        self.assertEqual(metadata["stats"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
