import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from src.file_inventory import list_raw_files


class ListRawFilesTests(unittest.TestCase):
    def test_prints_file_name_type_and_size_in_kb(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = Path(temp_dir)
            (raw_dir / "report.pdf").write_bytes(b"x" * 1024)
            (raw_dir / "README").write_bytes(b"x")

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                list_raw_files(raw_dir)

        self.assertEqual(
            output.getvalue().splitlines(),
            [
                "Name\tType\tSize (KB)",
                "README\tUNKNOWN\t0.00",
                "report.pdf\tPDF\t1.00",
            ],
        )


if __name__ == "__main__":
    unittest.main()
