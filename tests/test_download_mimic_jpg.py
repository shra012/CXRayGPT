"""Offline tests for scripts/download_mimic_jpg.py (all HTTP is mocked)."""

import argparse
import csv
import hashlib
import importlib.util
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "download_mimic_jpg.py"
_spec = importlib.util.spec_from_file_location("download_mimic_jpg", SCRIPT)
dl = importlib.util.module_from_spec(_spec)
sys.modules["download_mimic_jpg"] = dl
_spec.loader.exec_module(dl)

BASE = f"{dl.PHYSIONET_FILES}/{dl.JPG_PROJECT}"
PATH_A = "files/p10/p10000032/s56699142/aaaa.jpg"
PATH_B = "files/p10/p10000032/s56699142/bbbb.jpg"
PATH_C = "files/p11/p11000011/s50000001/cccc.jpg"


def make_jpeg(width, height, mode="L", quality=90):
    image = Image.new(mode, (width, height))
    # Non-uniform content so the encode is realistic.
    pixels = image.load()
    for x in range(0, width, 7):
        for y in range(0, height, 7):
            pixels[x, y] = (x * 3 + y) % 256 if mode == "L" else ((x % 256), (y % 256), 128)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, status_code=200, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    def iter_content(self, chunk_size):
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start:start + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    """Maps URL -> list of responses (or exceptions) returned in order; last repeats."""

    def __init__(self, routes):
        self.routes = {url: list(items) for url, items in routes.items()}
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if url not in self.routes:
            return FakeResponse(404)
        items = self.routes[url]
        item = items.pop(0) if len(items) > 1 else items[0]
        if isinstance(item, Exception):
            raise item
        return item


def no_sleep(_seconds):
    return None


def image_args(root, paths_file, **overrides):
    values = dict(
        root=root,
        paths=paths_file,
        workers=2,
        max_side=1024,
        quality=95,
        limit=None,
        attempts=3,
        min_free_gb=0.0,
        progress_interval=3600.0,
        netrc=None,
        downloads_dir=Path(root) / "downloads",
        no_verify=True,
        refresh_checksums=False,
        verbose=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def read_ledger_rows(root):
    with open(Path(root) / dl.LEDGER_NAME, newline="") as handle:
        return list(csv.DictReader(handle))


class ResizeTests(unittest.TestCase):
    def test_landscape_long_side_becomes_max_side(self):
        self.assertEqual(dl.compute_resize(3000, 2500, 1024), (1024, 853))

    def test_portrait_long_side_becomes_max_side(self):
        self.assertEqual(dl.compute_resize(2544, 3056, 1024), (852, 1024))

    def test_never_upscale(self):
        self.assertEqual(dl.compute_resize(800, 600, 1024), (800, 600))
        self.assertEqual(dl.compute_resize(1024, 512, 1024), (1024, 512))

    def test_zero_max_side_keeps_size(self):
        self.assertEqual(dl.compute_resize(3000, 2500, 0), (3000, 2500))

    def test_process_resizes_and_keeps_grayscale(self):
        original = make_jpeg(2000, 1500)
        stored, w0, h0, w1, h1 = dl.process_image_bytes(original, 1024, 95)
        self.assertEqual((w0, h0, w1, h1), (2000, 1500, 1024, 768))
        with Image.open(io.BytesIO(stored)) as image:
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.size, (1024, 768))
            self.assertEqual(image.format, "JPEG")

    def test_small_grayscale_image_is_kept_byte_identical(self):
        original = make_jpeg(600, 500)
        stored, w0, h0, w1, h1 = dl.process_image_bytes(original, 1024, 95)
        self.assertEqual(stored, original)
        self.assertEqual((w1, h1), (600, 500))

    def test_rgb_input_is_converted_to_l(self):
        stored, *_ = dl.process_image_bytes(make_jpeg(400, 300, mode="RGB"), 1024, 95)
        with Image.open(io.BytesIO(stored)) as image:
            self.assertEqual(image.mode, "L")


class FetchTests(unittest.TestCase):
    def test_retries_429_and_5xx_then_succeeds(self):
        url = f"{BASE}/{PATH_A}"
        session = FakeSession({url: [
            FakeResponse(429, headers={"Retry-After": "1"}),
            FakeResponse(503),
            requests.Timeout("slow"),
            FakeResponse(200, b"payload"),
        ]})
        self.assertEqual(dl.fetch_bytes(session, url, attempts=5, sleep=no_sleep), b"payload")
        self.assertEqual(len(session.calls), 4)

    def test_401_raises_auth_error_without_retry(self):
        url = f"{BASE}/{PATH_A}"
        session = FakeSession({url: [FakeResponse(401)]})
        with self.assertRaises(dl.AuthError) as context:
            dl.fetch_bytes(session, url, attempts=5, sleep=no_sleep)
        self.assertEqual(len(session.calls), 1)
        self.assertIn("mimic-cxr-jpg/2.1.0", str(context.exception))
        self.assertIn("data use agreement", str(context.exception))

    def test_404_is_not_retried(self):
        session = FakeSession({})
        with self.assertRaises(dl.HttpError):
            dl.fetch_bytes(session, f"{BASE}/{PATH_A}", attempts=5, sleep=no_sleep)
        self.assertEqual(len(session.calls), 1)

    def test_resumable_file_download_uses_range(self):
        with tempfile.TemporaryDirectory() as temporary:
            dest = Path(temporary) / "big.zip"
            part = dest.with_name("big.zip.part")
            part.write_bytes(b"hello ")
            url = "https://physionet.org/files/mimic-cxr/2.1.0/big.zip"
            session = FakeSession({url: [FakeResponse(206, b"world")]})
            dl.download_to_file(session, url, dest, sleep=no_sleep)
            self.assertEqual(dest.read_bytes(), b"hello world")
            self.assertEqual(session.calls[0][1]["headers"], {"Range": "bytes=6-"})
            self.assertFalse(part.exists())


class NetrcTests(unittest.TestCase):
    def test_missing_netrc(self):
        with self.assertRaises(dl.CredentialError):
            dl.load_netrc_auth("/nonexistent/.netrc")

    def test_netrc_without_physionet(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "netrc"
            path.write_text("machine example.com login bob password hunter2\n")
            path.chmod(0o600)
            with self.assertRaises(dl.CredentialError) as context:
                dl.load_netrc_auth(path)
            self.assertNotIn("hunter2", str(context.exception))

    def test_netrc_with_physionet(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "netrc"
            path.write_text("machine physionet.org login alice password s3cret\n")
            path.chmod(0o600)
            self.assertEqual(dl.load_netrc_auth(path), ("alice", "s3cret"))


class ChecksumTests(unittest.TestCase):
    def test_parse_sha256sums(self):
        digest = "a" * 64
        text = f"{digest}  files/p10/x.jpg\n{'b' * 64} *./mimic-cxr-reports.zip\nnot a line\n"
        self.assertEqual(
            dl.parse_sha256sums(text),
            {"files/p10/x.jpg": digest, "mimic-cxr-reports.zip": "b" * 64},
        )

    def test_original_and_stored_hashes(self):
        original = make_jpeg(2048, 1600)
        session = FakeSession({f"{BASE}/{PATH_A}": [FakeResponse(200, original)]})
        with tempfile.TemporaryDirectory() as temporary:
            expected = {PATH_A: hashlib.sha256(original).hexdigest()}
            row = dl.download_one(session, PATH_A, temporary, BASE, expected, 1024, 95, 3, no_sleep)
            stored_path = Path(temporary) / PATH_A
            self.assertEqual(row["status"], dl.STATUS_OK)
            self.assertEqual(row["checksum_verified"], dl.CHECKSUM_TRUE)
            self.assertEqual(row["sha256_original"], hashlib.sha256(original).hexdigest())
            self.assertEqual(row["bytes_original"], len(original))
            self.assertEqual(row["sha256_stored"], dl.sha256_file(stored_path))
            self.assertNotEqual(row["sha256_original"], row["sha256_stored"])
            self.assertEqual((row["width_original"], row["height_original"]), (2048, 1600))
            self.assertEqual((row["width_stored"], row["height_stored"]), (1024, 800))
            self.assertEqual(list(stored_path.parent.glob("*.tmp")), [])

    def test_checksum_mismatch_is_not_stored(self):
        original = make_jpeg(300, 300)
        session = FakeSession({f"{BASE}/{PATH_A}": [FakeResponse(200, original)]})
        with tempfile.TemporaryDirectory() as temporary:
            row = dl.download_one(session, PATH_A, temporary, BASE, {PATH_A: "0" * 64}, 1024, 95, 3, no_sleep)
            self.assertEqual(row["status"], dl.STATUS_CHECKSUM_MISMATCH)
            self.assertEqual(row["checksum_verified"], dl.CHECKSUM_FALSE)
            self.assertFalse((Path(temporary) / PATH_A).exists())
            self.assertEqual(len(session.calls), 2)  # one re-download on mismatch

    def test_decode_error(self):
        session = FakeSession({f"{BASE}/{PATH_A}": [FakeResponse(200, b"not a jpeg")]})
        with tempfile.TemporaryDirectory() as temporary:
            row = dl.download_one(session, PATH_A, temporary, BASE, None, 1024, 95, 3, no_sleep)
            self.assertEqual(row["status"], dl.STATUS_DECODE_ERROR)
            self.assertEqual(row["checksum_verified"], dl.CHECKSUM_UNAVAILABLE)


class LedgerResumeTests(unittest.TestCase):
    def test_completed_paths_requires_ok_and_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / PATH_A).parent.mkdir(parents=True)
            (root / PATH_A).write_bytes(b"x")
            writer = dl.LedgerWriter(root / dl.LEDGER_NAME)
            for path, status in [(PATH_A, "ok"), (PATH_B, "ok"), (PATH_C, "http_error")]:
                row = {column: "" for column in dl.LEDGER_COLUMNS}
                row.update(relative_image_path=path, status=status)
                writer.append(row)
            writer.close()
            done = dl.completed_paths(dl.read_ledger(root / dl.LEDGER_NAME), root)
            self.assertEqual(done, {PATH_A})  # B's file is missing, C failed

    def test_torn_last_line_is_ignored_and_isolated(self):
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / dl.LEDGER_NAME
            ledger.write_text(",".join(dl.LEDGER_COLUMNS) + "\n" + PATH_A + ",abc,12")
            self.assertEqual(dl.read_ledger(ledger), {})
            writer = dl.LedgerWriter(ledger)
            row = {column: "" for column in dl.LEDGER_COLUMNS}
            row.update(relative_image_path=PATH_B, status="ok")
            writer.append(row)
            writer.close()
            self.assertEqual(list(dl.read_ledger(ledger)), [PATH_B])

    def test_run_images_resumes_and_retries_failures(self):
        big = make_jpeg(1800, 1400)
        small = make_jpeg(500, 400)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "jpg"
            paths_file = Path(temporary) / "paths.txt"
            paths_file.write_text(f"{PATH_A}\n{PATH_B}\n{PATH_C}\n{PATH_A}\n")
            session = FakeSession({
                f"{BASE}/{PATH_A}": [FakeResponse(200, big)],
                f"{BASE}/{PATH_B}": [FakeResponse(200, small)],
                f"{BASE}/{PATH_C}": [FakeResponse(500)],
            })
            code = dl.run_images(image_args(root, paths_file), session=session, sleep=no_sleep)
            self.assertEqual(code, dl.EXIT_FAILURES)
            rows = {row["relative_image_path"]: row for row in read_ledger_rows(root)}
            self.assertEqual(list(rows[PATH_A].keys()), dl.LEDGER_COLUMNS)
            self.assertEqual(rows[PATH_A]["status"], "ok")
            self.assertEqual(rows[PATH_B]["status"], "ok")
            self.assertEqual(rows[PATH_C]["status"], "http_error")
            self.assertTrue((root / dl.PROGRESS_NAME).exists())
            self.assertTrue((root / dl.LOG_NAME).exists())

            # Second run: only the failed path is requested again.
            second = FakeSession({f"{BASE}/{PATH_C}": [FakeResponse(200, small)]})
            code = dl.run_images(image_args(root, paths_file), session=second, sleep=no_sleep)
            self.assertEqual(code, dl.EXIT_OK)
            self.assertEqual([url for url, _ in second.calls], [f"{BASE}/{PATH_C}"])

            # Third run: nothing left to do, no HTTP at all.
            third = FakeSession({})
            self.assertEqual(dl.run_images(image_args(root, paths_file), session=third), dl.EXIT_OK)
            self.assertEqual(third.calls, [])
            summary = dl.summarize(root, paths_file)
            self.assertEqual(summary["ok_with_file_present"], 3)
            self.assertEqual(summary["remaining"], 0)

    def test_limit_and_disk_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "jpg"
            paths_file = Path(temporary) / "paths.txt"
            paths_file.write_text(f"{PATH_A}\n{PATH_B}\n")
            session = FakeSession({f"{BASE}/{PATH_A}": [FakeResponse(200, make_jpeg(100, 100))]})
            code = dl.run_images(image_args(root, paths_file, limit=1), session=session, sleep=no_sleep)
            self.assertEqual(code, dl.EXIT_OK)
            self.assertEqual(len(session.calls), 1)
            guarded = FakeSession({})
            code = dl.run_images(image_args(root, paths_file, min_free_gb=1e12), session=guarded)
            self.assertEqual(code, dl.EXIT_DISK)
            self.assertEqual(guarded.calls, [])

    def test_auth_error_stops_run_without_ledger_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "jpg"
            paths_file = Path(temporary) / "paths.txt"
            paths_file.write_text(f"{PATH_A}\n{PATH_B}\n")
            session = FakeSession({
                f"{BASE}/{PATH_A}": [FakeResponse(403)],
                f"{BASE}/{PATH_B}": [FakeResponse(403)],
            })
            code = dl.run_images(image_args(root, paths_file, workers=1), session=session)
            self.assertEqual(code, dl.EXIT_AUTH)
            self.assertEqual(read_ledger_rows(root), [])

    def test_unsafe_path_in_list_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths_file = Path(temporary) / "paths.txt"
            paths_file.write_text("files/../../etc/passwd\n")
            with self.assertRaises(dl.DownloaderError):
                dl.read_paths_file(paths_file)


class ZipExtractionTests(unittest.TestCase):
    def build_zip(self, path, members):
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)

    def test_layout_is_normalized(self):
        with tempfile.TemporaryDirectory() as temporary:
            zip_path = Path(temporary) / "reports.zip"
            self.build_zip(zip_path, {
                "mimic-cxr-reports/files/p10/p10000032/s50414267.txt": "FINDINGS: none.",
                "mimic-cxr-reports/files/p10/p10000032/": "",
                "__MACOSX/._junk": "x",
            })
            dest = Path(temporary) / "out"
            self.assertEqual(dl.safe_extract_zip(zip_path, dest), 1)
            report = dest / "files" / "p10" / "p10000032" / "s50414267.txt"
            self.assertEqual(report.read_text(), "FINDINGS: none.")

    def test_already_flat_layout(self):
        self.assertEqual(
            dl.normalize_report_member("files/p10/p10000032/s50414267.txt"),
            "files/p10/p10000032/s50414267.txt",
        )

    def test_traversal_and_absolute_paths_rejected(self):
        for bad in ["../evil.txt", "files/../../evil.txt", "/etc/passwd", "C:/evil.txt", "a\\..\\..\\evil"]:
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as temporary:
                zip_path = Path(temporary) / "bad.zip"
                self.build_zip(zip_path, {"files/p10/ok.txt": "ok", bad: "evil"})
                dest = Path(temporary) / "out"
                with self.assertRaises(ValueError):
                    dl.safe_extract_zip(zip_path, dest)
                self.assertFalse((dest / "files" / "p10" / "ok.txt").exists())
                self.assertFalse((Path(temporary) / "evil.txt").exists())


if __name__ == "__main__":
    unittest.main()


def test_s3_source_parses_access_point_and_maps_errors():
    from botocore.exceptions import ClientError

    class FakeBody:
        def read(self):
            return b"jpeg-bytes"

    class FakeClient:
        def __init__(self):
            self.calls = []

        def get_object(self, Bucket, Key):
            self.calls.append((Bucket, Key))
            if Key.endswith("denied.jpg"):
                raise ClientError({"Error": {"Code": "ExpiredToken"}}, "GetObject")
            if Key.endswith("missing.jpg"):
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": FakeBody()}

    client = FakeClient()
    source = dl.S3Source(
        "s3://arn:aws:s3:us-east-1:123456789012:accesspoint/mimic-ap/mimic-cxr-jpg/2.1.0/",
        client=client,
    )
    assert source.bucket == "arn:aws:s3:us-east-1:123456789012:accesspoint/mimic-ap"
    assert source.region == "us-east-1"
    assert dl.fetch_bytes(source, "files/p10/x.jpg") == b"jpeg-bytes"
    assert client.calls[-1] == (source.bucket, "mimic-cxr-jpg/2.1.0/files/p10/x.jpg")
    with unittest.TestCase().assertRaises(dl.AuthError):
        source.get_bytes("files/denied.jpg")
    with unittest.TestCase().assertRaises(dl.HttpError):
        source.get_bytes("files/missing.jpg")

    plain = dl.S3Source("s3://some-bucket/prefix", client=client)
    assert (plain.bucket, plain.prefix) == ("some-bucket", "prefix/")
