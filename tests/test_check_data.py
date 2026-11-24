import csv
import tempfile
import unittest
from pathlib import Path

from tools.check_data import check_overlap, read_split


class CheckDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def make_split(self, name, rows, header=("id", "text", "label")):
        path = self.root / name
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def test_valid_utf8_multiline_text_preserves_ids(self):
        path = self.make_split("train.csv", [("001", "ένα, δύο\nthree", "0")])
        split = read_split(path)
        self.assertEqual(split.label_counts, {"0": 1})
        self.assertEqual(split.ids, {"001"})

    def test_missing_column(self):
        path = self.make_split("test.csv", [("1", "text")], ("id", "text"))
        with self.assertRaisesRegex(ValueError, "expected exactly"):
            read_split(path)

    def test_invalid_label_and_blank_text(self):
        for row, message in [(("1", "x", "2"), "label must"), (("1", " ", "0"), "empty")]:
            with self.subTest(row=row):
                path = self.make_split("test.csv", [row])
                with self.assertRaisesRegex(ValueError, message):
                    read_split(path)

    def test_duplicate_id_in_one_split(self):
        path = self.make_split("train.csv", [("001", "first", "0"), ("001", "second", "1")])
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            read_split(path)

    def test_split_overlap_by_id_and_by_text(self):
        train = read_split(self.make_split("train.csv", [("001", "same", "0")]))
        for row, message in [(("001", "other", "1"), "overlapping IDs"),
                             (("002", "same", "1"), "identical text")]:
            with self.subTest(row=row):
                test = read_split(self.make_split("test.csv", [row]))
                with self.assertRaisesRegex(ValueError, message):
                    check_overlap(train, test)


if __name__ == "__main__":
    unittest.main()
