import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import GBC.utils.data_preparation.download_amass as download_amass


class DummySession:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class DownloadAmassTests(unittest.TestCase):
    def test_partial_extraction_with_archive_present_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            extracted_dir = output_dir / "BMLmovi"
            extracted_dir.mkdir()
            (extracted_dir / "partial.npz").write_bytes(b"partial")
            archive_path = output_dir / "BMLmovi.tar.bz2"
            archive_path.write_bytes(b"incomplete archive")

            self.assertFalse(
                download_amass.archive_looks_extracted(
                    output_dir,
                    "BMLmovi.tar.bz2",
                    archive_path,
                )
            )

    def test_completion_marker_is_authoritative_even_when_archive_exists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            archive_path = output_dir / "BMLmovi.tar.bz2"
            archive_path.write_bytes(b"archive")
            download_amass.mark_archive_complete(output_dir, archive_path.name)

            self.assertTrue(
                download_amass.archive_looks_extracted(output_dir, archive_path.name, archive_path)
            )

    def test_download_extract_one_retries_transient_download_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            attempts = []

            def fake_download_file(session, url, archives_dir, force, progress_position, leave_progress):
                attempts.append(url)
                if len(attempts) == 1:
                    return None
                archive_path = archives_dir / "Demo.tar.bz2"
                archive_path.write_bytes(b"archive")
                return archive_path

            with (
                mock.patch.object(download_amass, "build_session", return_value=DummySession()),
                mock.patch.object(download_amass, "login", return_value=True),
                mock.patch.object(download_amass, "download_file", side_effect=fake_download_file),
                mock.patch.object(download_amass, "extract_archive", return_value=True),
            ):
                filename, ok = download_amass.download_extract_one(
                    index=1,
                    total=1,
                    url="https://amass.is.tue.mpg.de/download.php?sfile=Demo.tar.bz2",
                    username="user@example.com",
                    password="secret",
                    output_dir=output_dir,
                    archives_dir=output_dir,
                    force=False,
                    cleanup=False,
                    no_proxy=False,
                    extract_lock=threading.Lock(),
                    download_retries=2,
                    retry_sleep=0,
                )

            self.assertEqual(filename, "Demo.tar.bz2")
            self.assertTrue(ok)
            self.assertEqual(len(attempts), 2)


if __name__ == "__main__":
    unittest.main()
