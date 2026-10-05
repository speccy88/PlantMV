"""Tests sans données d'usine pour le transfert, l'intégrité et la comparaison."""

import hashlib
import json
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path

from reproduce import compare_csv, extract_archive, safe_relative, sha256


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def archive(self, entries):
        path = self.root / "test.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in entries:
                archive.writestr(name, data)
        return path

    def valid_entries(self):
        data = b"synthetic fixture, no plant observations\n"
        manifest = {
            "files": [
                {
                    "path": "model/test.txt",
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            ]
        }
        return [("model/test.txt", data), ("MANIFEST_PAQUET.json", json.dumps(manifest))]

    def test_reject_path_aliases_and_traversal(self):
        for path in (
            "../a",
            "/a",
            "C:/a",
            "a\\b",
            "//server/x",
            "a/./b",
            "a//b",
            "CON.txt",
            "a/b.",
            "a/b ",
            "a/../b",
            "a:x",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                safe_relative(path)
        self.assertEqual(safe_relative("model/test.csv"), Path("model/test.csv"))

    def test_valid_import_and_no_overwrite(self):
        archive = self.archive(self.valid_entries())
        dest = self.root / "bundle"
        self.assertEqual(extract_archive(archive, dest, sha256(archive)), 1)
        with self.assertRaises(FileExistsError):
            extract_archive(archive, dest, sha256(archive))

    def test_wrong_zip_digest_writes_nothing(self):
        archive = self.archive(self.valid_entries())
        dest = self.root / "bundle"
        with self.assertRaises(ValueError):
            extract_archive(archive, dest, "0" * 64)
        self.assertFalse(dest.exists())

    def test_traversal_and_duplicate_rejected_before_writes(self):
        for entries in ([("../escape", b"x")], [("A.txt", b"a"), ("a.txt", b"b")]):
            archive = self.archive(entries)
            dest = self.root / "bundle"
            with self.assertRaises(ValueError):
                extract_archive(archive, dest, sha256(archive))
            self.assertFalse(dest.exists())

    def test_symlink_rejected(self):
        info = zipfile.ZipInfo("link")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive = self.archive([(info, "../target")])
        with self.assertRaises(ValueError):
            extract_archive(archive, self.root / "bundle", sha256(archive))

    def test_manifest_rejects_tampered_or_unlisted_files(self):
        for entries in (
            [("model/test.txt", b"changed"), self.valid_entries()[1]],
            [*self.valid_entries(), ("extra.txt", b"unexpected")],
        ):
            archive = self.archive(entries)
            dest = self.root / f"bundle_{len(entries)}"
            with self.assertRaises(ValueError):
                extract_archive(archive, dest, sha256(archive))

    def test_numeric_tolerance_and_no_data_in_result(self):
        a, b = self.root / "a.csv", self.root / "b.csv"
        a.write_text("date,value\n2025-01-01,2.0\n", encoding="utf-8")
        b.write_text("date,value\n2025-01-01,2.00000000001\n", encoding="utf-8")
        result = compare_csv(a, b)
        self.assertEqual(result["status"], "PASS")
        self.assertNotIn("2025-01-01", json.dumps(result))
        b.write_text("date,value\n2025-01-01,3.0\n", encoding="utf-8")
        with self.assertRaises(AssertionError):
            compare_csv(a, b)

    def test_comparison_rejects_date_or_structure_change(self):
        a, b = self.root / "a.csv", self.root / "b.csv"
        a.write_text("date,value\n2025-01-01,2\n", encoding="utf-8")
        for text in ("date,value\n2025-01-02,2\n", "date,value\n", "value,date\n2,x\n"):
            b.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(AssertionError):
                compare_csv(a, b)


if __name__ == "__main__":
    unittest.main()
