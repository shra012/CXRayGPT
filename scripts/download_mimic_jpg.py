#!/usr/bin/env python3
"""Resumable PhysioNet downloader for MIMIC-CXR reports and MIMIC-CXR-JPG images.

Subcommands
-----------
reports
    Download mimic-cxr-reports.zip (MIMIC-CXR 2.1.0), verify it against the
    project's SHA256SUMS.txt when available, extract it safely so reports live
    at data/mimic-cxr-reports/files/p10/p10000032/s50414267.txt, and write a
    JSON receipt.

images
    Download a list of MIMIC-CXR-JPG relative paths, hash the original bytes,
    optionally verify them against the project's SHA256SUMS.txt, resize so the
    long side is at most --max-side, store atomically under --root, and append
    one row per image to <root>/download_ledger.csv. Re-running resumes.

status
    Summarise <root>/download_ledger.csv and <root>/download_progress.json.

Authentication
--------------
Credentials are read from ~/.netrc (or --netrc):

    machine physionet.org login <user> password <password>

and sent as HTTP Basic auth. The password is never printed or logged.

Monitoring a long run
---------------------
    cat data/mimic-cxr-jpg/2.1.0/download_progress.json
    tail -f data/mimic-cxr-jpg/2.1.0/download.log
    python3 scripts/download_mimic_jpg.py status --root data/mimic-cxr-jpg/2.1.0
"""

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import logging
import netrc
import os
import posixpath
import random
import shutil
import signal
import sys
import threading
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import requests
from PIL import Image
from requests.adapters import HTTPAdapter

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PHYSIONET_HOST = "physionet.org"
PHYSIONET_FILES = "https://physionet.org/files"
REPORTS_PROJECT = "mimic-cxr/2.1.0"
JPG_PROJECT = "mimic-cxr-jpg/2.1.0"
REPORTS_ZIP_NAME = "mimic-cxr-reports.zip"

DEFAULT_DOWNLOADS = PROJECT_ROOT / "data" / "downloads"
DEFAULT_REPORTS_DEST = PROJECT_ROOT / "data" / "mimic-cxr-reports"
DEFAULT_JPG_ROOT = PROJECT_ROOT / "data" / "mimic-cxr-jpg" / "2.1.0"

LEDGER_NAME = "download_ledger.csv"
PROGRESS_NAME = "download_progress.json"
LOG_NAME = "download.log"

LEDGER_COLUMNS = [
    "relative_image_path",
    "sha256_original",
    "bytes_original",
    "width_original",
    "height_original",
    "width_stored",
    "height_stored",
    "sha256_stored",
    "checksum_verified",
    "status",
    "error",
    "timestamp",
]

STATUS_OK = "ok"
STATUS_HTTP_ERROR = "http_error"
STATUS_DECODE_ERROR = "decode_error"
STATUS_CHECKSUM_MISMATCH = "checksum_mismatch"

# checksum_verified column values.
CHECKSUM_TRUE = "true"  # matched SHA256SUMS.txt
CHECKSUM_FALSE = "false"  # did not match SHA256SUMS.txt
CHECKSUM_UNAVAILABLE = "unavailable"  # no reference checksum for this file

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
DEFAULT_TIMEOUT = (20, 120)  # (connect, read) seconds
CHUNK_SIZE = 1 << 20

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_AUTH = 2
EXIT_DISK = 3
EXIT_INTERRUPTED = 4

log = logging.getLogger("download_mimic_jpg")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DownloaderError(Exception):
    """Base error with a user-facing message."""


class CredentialError(DownloaderError):
    """~/.netrc missing or has no physionet.org entry."""


class AuthError(DownloaderError):
    """PhysioNet answered 401/403: credentials or project access are missing."""


class HttpError(DownloaderError):
    """Non-auth HTTP failure that survived all retries (or is not retryable)."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def auth_error_message(url, status_code):
    return (
        f"PhysioNet returned HTTP {status_code} for {url}. Check that the login "
        f"in ~/.netrc is correct, that your PhysioNet account is credentialed, "
        f"and that you have signed the data use agreement for this specific "
        f"project ({project_from_url(url)}) on its PhysioNet page."
    )


def project_from_url(url):
    prefix = PHYSIONET_FILES + "/"
    if url.startswith(prefix):
        parts = url[len(prefix):].split("/")
        if len(parts) >= 2:
            return "/".join(parts[:2])
    return url


# ---------------------------------------------------------------------------
# Authentication and HTTP
# ---------------------------------------------------------------------------


def load_netrc_auth(netrc_path=None, host=PHYSIONET_HOST):
    """Return (login, password) for host from a netrc file.

    Error messages never include the password.
    """
    path = Path(netrc_path) if netrc_path else Path.home() / ".netrc"
    if not path.exists():
        raise CredentialError(
            f"{path} not found. Create it with a single line:\n"
            f"  machine {host} login <physionet-username> password <password>\n"
            f"then run: chmod 600 {path}"
        )
    try:
        parsed = netrc.netrc(str(path))
    except netrc.NetrcParseError as error:
        # NetrcParseError carries only file name and line number.
        raise CredentialError(
            f"Could not parse {path} (line {error.lineno}). Expected: "
            f"machine {host} login <user> password <password>"
        ) from None
    entry = parsed.authenticators(host)
    if entry is None or not entry[0] or not entry[2]:
        raise CredentialError(
            f"{path} has no complete entry for '{host}'. Add:\n"
            f"  machine {host} login <physionet-username> password <password>"
        )
    login, _account, password = entry
    return login, password


def make_session(auth, pool_size=8):
    """requests.Session with HTTP Basic auth and a connection pool of pool_size."""
    session = requests.Session()
    session.auth = requests.auth.HTTPBasicAuth(*auth)
    # With session.auth set, requests does not consult ~/.netrc itself, while
    # trust_env stays on so HTTPS_PROXY etc. still work.
    # PhysioNet answers 403 to credentialed /files/ requests from any
    # User-Agent other than wget (verified 2026-10-15), so identify as wget.
    session.headers["User-Agent"] = "Wget/1.21.4"
    adapter = HTTPAdapter(pool_connections=4, pool_maxsize=max(pool_size, 4))
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def backoff_delay(attempt, base=2.0, cap=120.0, retry_after=None):
    """Exponential backoff with jitter; honours a numeric Retry-After header."""
    if retry_after:
        try:
            return min(cap, max(0.0, float(retry_after)))
        except ValueError:
            pass
    return min(cap, base * (2 ** (attempt - 1))) * (0.5 + random.random() / 2)


class S3Source:
    """Read objects from PhysioNet's AWS copy (bucket or access-point ARN URI).

    Credentials come from the standard AWS chain (aws configure). botocore
    retries throttling/5xx itself; auth failures map to AuthError so the run
    stops cleanly and can resume with fresh credentials.
    """

    AUTH_CODES = {
        "AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch",
        "ExpiredToken", "ExpiredTokenException", "InvalidToken", "UnrecognizedClientException",
    }

    def __init__(self, uri, pool_size=8, client=None):
        if not uri.startswith("s3://"):
            raise DownloaderError(f"--s3-uri must start with s3://, got {uri}")
        rest = uri[len("s3://"):].rstrip("/")
        if rest.startswith("arn:"):
            # s3://arn:aws:s3:<region>:<account>:accesspoint/<name>/<prefix...>
            head, _, tail = rest.partition(":accesspoint/")
            name, _, prefix = tail.partition("/")
            self.bucket = f"{head}:accesspoint/{name}"
            self.region = head.split(":")[3] or None
        else:
            self.bucket, _, prefix = rest.partition("/")
            self.region = None
        self.prefix = f"{prefix}/" if prefix else ""
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "s3",
                region_name=self.region,
                config=Config(
                    max_pool_connections=max(pool_size, 10),
                    retries={"max_attempts": 8, "mode": "adaptive"},
                ),
            )
        self.client = client

    def get_bytes(self, key):
        from botocore.exceptions import BotoCoreError, ClientError

        full_key = f"{self.prefix}{key}"
        try:
            return self.client.get_object(Bucket=self.bucket, Key=full_key)["Body"].read()
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code", "")
            if code in self.AUTH_CODES:
                raise AuthError(
                    f"AWS returned {code} for {full_key}. Check `aws sts get-caller-identity`, that this "
                    "AWS account is linked on your PhysioNet profile, and that its credentials have not expired."
                ) from error
            raise HttpError(f"S3 {code or 'error'} for {full_key}") from error
        except BotoCoreError as error:
            raise HttpError(f"S3 {type(error).__name__} for {full_key}: {error}") from error


def fetch_bytes(session, url, attempts=5, timeout=DEFAULT_TIMEOUT, sleep=time.sleep):
    """GET url into memory, retrying on 429/5xx/timeouts/connection errors.

    Raises AuthError on 401/403 (never retried) and HttpError otherwise.
    With an S3Source session, url is the relative object key.
    """
    if isinstance(session, S3Source):
        return session.get_bytes(url)
    last_error = "no attempt made"
    for attempt in range(1, attempts + 1):
        retry_after = None
        try:
            response = session.get(url, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as error:
            last_error = f"{type(error).__name__}: {error}"
        else:
            status = response.status_code
            if status == 200:
                return response.content
            if status in (401, 403):
                raise AuthError(auth_error_message(url, status))
            last_error = f"HTTP {status}"
            if status not in RETRYABLE_STATUS:
                raise HttpError(f"{last_error} for {url}", status)
            retry_after = response.headers.get("Retry-After")
        if attempt < attempts:
            delay = backoff_delay(attempt, retry_after=retry_after)
            log.debug("retry %d/%d for %s after %s (%.1fs)", attempt, attempts, url, last_error, delay)
            sleep(delay)
    raise HttpError(f"{last_error} for {url} after {attempts} attempts")


def download_to_file(session, url, dest, attempts=5, timeout=DEFAULT_TIMEOUT, sleep=time.sleep):
    """Resumable streaming download of url to dest via dest + '.part'.

    Uses HTTP Range to continue a partial file. Returns dest.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error = "no attempt made"
    for attempt in range(1, attempts + 1):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        retry_after = None
        try:
            with session.get(url, headers=headers, stream=True, timeout=timeout) as response:
                status = response.status_code
                if status in (401, 403):
                    raise AuthError(auth_error_message(url, status))
                if status == 416 and offset:
                    # Range not satisfiable: the .part file is already complete.
                    part.replace(dest)
                    return dest
                if status in (200, 206):
                    mode = "ab" if status == 206 else "wb"  # 200 = server ignored Range
                    total = response.headers.get("Content-Length")
                    log.info(
                        "downloading %s (%s, resume offset %d)",
                        url,
                        f"{int(total) + (offset if status == 206 else 0)} bytes" if total else "size unknown",
                        offset if status == 206 else 0,
                    )
                    with open(part, mode) as handle:
                        for chunk in response.iter_content(CHUNK_SIZE):
                            if chunk:
                                handle.write(chunk)
                    part.replace(dest)
                    return dest
                last_error = f"HTTP {status}"
                if status not in RETRYABLE_STATUS:
                    raise HttpError(f"{last_error} for {url}", status)
                retry_after = response.headers.get("Retry-After")
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as error:
            last_error = f"{type(error).__name__}: {error}"
        if attempt < attempts:
            delay = backoff_delay(attempt, retry_after=retry_after)
            log.warning("retry %d/%d for %s after %s (%.1fs)", attempt, attempts, url, last_error, delay)
            sleep(delay)
    raise HttpError(f"{last_error} for {url} after {attempts} attempts")


# ---------------------------------------------------------------------------
# Hashing and checksum lists
# ---------------------------------------------------------------------------


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sha256sums(text):
    """Parse `sha256sum` output ("<hex>  <path>") into {relative_path: hex}."""
    sums = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        digest, path = parts
        path = path.strip().lstrip("*")
        if path.startswith("./"):
            path = path[2:]
        sums[path] = digest.lower()
    return sums


def load_checksums(session, project, downloads_dir, refresh=False):
    """Download (once) and parse <project>/SHA256SUMS.txt; None if unobtainable.

    The cached copy lives at downloads_dir/<project-with-dashes>-SHA256SUMS.txt.
    AuthError propagates because it means the whole project is inaccessible.
    """
    url = f"{PHYSIONET_FILES}/{project}/SHA256SUMS.txt"
    cache = Path(downloads_dir) / f"{project.replace('/', '-')}-SHA256SUMS.txt"
    if refresh and cache.exists():
        cache.unlink()
    if not cache.exists():
        try:
            download_to_file(session, url, cache)
        except HttpError as error:
            log.warning("could not obtain %s (%s); continuing without checksum verification", url, error)
            return None
    sums = parse_sha256sums(cache.read_text(encoding="utf-8", errors="replace"))
    if not sums:
        log.warning("%s contained no checksum lines; continuing without verification", cache)
        return None
    log.info("loaded %d reference checksums from %s", len(sums), cache)
    return sums


# ---------------------------------------------------------------------------
# Reports: safe zip extraction
# ---------------------------------------------------------------------------


def normalize_report_member(name):
    """Map a zip member name to a safe relative path, or None to skip it.

    Rejects absolute paths, drive letters and '..' components by raising
    ValueError. Any leading wrapper directories before the first 'files'
    component are dropped, so 'mimic-cxr-reports/files/p10/...' becomes
    'files/p10/...'. Directory entries and macOS metadata are skipped.
    """
    raw = name.replace("\\", "/")
    if raw.startswith("/") or (len(raw) > 1 and raw[1] == ":"):
        raise ValueError(f"absolute path in zip member: {name!r}")
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path traversal in zip member: {name!r}")
    if not parts or raw.endswith("/"):
        return None
    if parts[0] == "__MACOSX" or parts[-1].startswith("._") or parts[-1] == ".DS_Store":
        return None
    if "files" in parts:
        parts = parts[parts.index("files"):]
    return posixpath.join(*parts)


def safe_extract_zip(zip_path, dest_dir):
    """Extract zip_path under dest_dir after validating every member first.

    Returns the number of regular files written. Nothing is written if any
    member is unsafe.
    """
    dest_dir = Path(dest_dir).resolve()
    with zipfile.ZipFile(zip_path) as archive:
        plan = []
        seen = set()
        for info in archive.infolist():
            relative = normalize_report_member(info.filename)
            if relative is None or info.is_dir():
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"symlink in zip member: {info.filename!r}")
            target = (dest_dir / relative).resolve()
            if dest_dir != target and dest_dir not in target.parents:
                raise ValueError(f"zip member escapes destination: {info.filename!r}")
            if relative in seen:
                raise ValueError(f"duplicate zip member after normalisation: {relative!r}")
            seen.add(relative)
            plan.append((info, target))
        for info, target in plan:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            with archive.open(info) as source, open(tmp, "wb") as sink:
                shutil.copyfileobj(source, sink)
            tmp.replace(target)
    return len(plan)


def run_reports(args):
    """Download, verify and extract mimic-cxr-reports.zip."""
    downloads = Path(args.downloads_dir)
    dest = Path(args.dest)
    downloads.mkdir(parents=True, exist_ok=True)
    configure_logging(downloads / "reports_download.log", args.verbose)

    session = make_session(load_netrc_auth(args.netrc), pool_size=2)
    url = f"{PHYSIONET_FILES}/{REPORTS_PROJECT}/{REPORTS_ZIP_NAME}"
    zip_path = downloads / REPORTS_ZIP_NAME

    expected = None
    if not args.no_verify:
        sums = load_checksums(session, REPORTS_PROJECT, downloads, refresh=args.refresh_checksums)
        if sums is not None:
            expected = sums.get(REPORTS_ZIP_NAME)
            if expected is None:
                log.warning("%s not listed in SHA256SUMS.txt; cannot verify", REPORTS_ZIP_NAME)

    if zip_path.exists() and expected and sha256_file(zip_path) != expected:
        log.warning("existing %s does not match SHA256SUMS; re-downloading", zip_path)
        zip_path.unlink()
    if not zip_path.exists():
        download_to_file(session, url, zip_path)

    actual = sha256_file(zip_path)
    if expected and actual != expected:
        bad = zip_path.with_name(zip_path.name + ".bad")
        zip_path.replace(bad)
        raise DownloaderError(
            f"SHA256 mismatch for {REPORTS_ZIP_NAME}: expected {expected}, got {actual}. "
            f"Moved to {bad}; re-run to download again."
        )
    log.info("sha256 %s (%s)", actual, "verified" if expected else "not verified")

    n_files = safe_extract_zip(zip_path, dest)
    log.info("extracted %d files into %s", n_files, dest)
    receipt = {
        "url": url,
        "zip_path": str(zip_path),
        "sha256": actual,
        "bytes": zip_path.stat().st_size,
        "checksum_verified": bool(expected),
        "n_files": n_files,
        "dest": str(dest),
        "timestamp": utc_now(),
    }
    write_json_atomic(dest / "download_receipt.json", receipt)
    return receipt


# ---------------------------------------------------------------------------
# Images: resize, ledger and progress
# ---------------------------------------------------------------------------


def compute_resize(width, height, max_side):
    """Target (width, height) so the long side equals max_side; never upscale."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    long_side = max(width, height)
    if not max_side or long_side <= max_side:
        return width, height
    scale = max_side / long_side
    if width >= height:
        return max_side, max(1, round(height * scale))
    return max(1, round(width * scale)), max_side


def process_image_bytes(data, max_side, quality):
    """Decode original JPEG bytes and return (stored_bytes, w0, h0, w1, h1).

    The image is converted to 8-bit grayscale 'L' if needed and resized with
    LANCZOS. If no resize or mode change is needed the original bytes are kept
    unchanged to avoid a second lossy JPEG encode.
    """
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        width, height = image.size
        new_size = compute_resize(width, height, max_side)
        if new_size == (width, height) and image.mode == "L" and image.format == "JPEG":
            return data, width, height, width, height
        gray = image if image.mode == "L" else image.convert("L")
        if new_size != (width, height):
            gray = gray.resize(new_size, Image.LANCZOS)
        buffer = io.BytesIO()
        gray.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue(), width, height, new_size[0], new_size[1]


def write_bytes_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_json_atomic(path, payload):
    write_bytes_atomic(path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def utc_now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def read_ledger(ledger_path):
    """Return {relative_image_path: last ledger row}. Tolerates a torn last line."""
    rows = {}
    path = Path(ledger_path)
    if not path.exists():
        return rows
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if None in row or any(row.get(column) is None for column in LEDGER_COLUMNS):
                continue  # incomplete row from an interrupted write
            if row["status"] not in (STATUS_OK, STATUS_HTTP_ERROR, STATUS_DECODE_ERROR, STATUS_CHECKSUM_MISMATCH):
                continue
            rows[row["relative_image_path"]] = row
    return rows


def completed_paths(ledger_rows, root):
    """Paths whose last ledger status is ok and whose stored file exists."""
    root = Path(root)
    return {
        path
        for path, row in ledger_rows.items()
        if row["status"] == STATUS_OK and (root / path).is_file()
    }


class LedgerWriter:
    """Thread-safe append-only CSV ledger, flushed after every row."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        if not needs_header:
            with open(self.path, "rb") as handle:
                handle.seek(-1, os.SEEK_END)
                torn = handle.read(1) != b"\n"
        self.handle = open(self.path, "a", newline="", encoding="utf-8")
        if not needs_header and torn:
            self.handle.write("\n")  # isolate a torn row left by kill -9
        self.writer = csv.DictWriter(self.handle, fieldnames=LEDGER_COLUMNS, extrasaction="ignore")
        if needs_header:
            self.writer.writeheader()
        self.handle.flush()

    def append(self, row):
        with self.lock:
            self.writer.writerow(row)
            self.handle.flush()

    def close(self):
        with self.lock:
            self.handle.flush()
            os.fsync(self.handle.fileno())
            self.handle.close()


class Progress:
    """Counters shared between workers, the progress thread and the main loop."""

    def __init__(self, total, already_done):
        self.lock = threading.Lock()
        self.started = time.time()
        self.total = total
        self.already_done = already_done
        self.ok = 0
        self.failed = 0
        self.by_status = {}
        self.bytes_original = 0
        self.bytes_stored = 0
        self.state = "running"
        self.stop_reason = ""

    def record(self, row):
        with self.lock:
            status = row["status"]
            self.by_status[status] = self.by_status.get(status, 0) + 1
            if status == STATUS_OK:
                self.ok += 1
                self.bytes_original += int(row["bytes_original"] or 0)
                self.bytes_stored += int(row["bytes_stored_int"] or 0)
            else:
                self.failed += 1

    def snapshot(self, disk_free_gb=None):
        with self.lock:
            elapsed = max(time.time() - self.started, 1e-6)
            processed = self.ok + self.failed
            done = self.already_done + self.ok
            remaining = max(self.total - done - self.failed, 0)
            rate = processed / elapsed
            eta = remaining / rate if rate > 0 else None
            return {
                "state": self.state,
                "stop_reason": self.stop_reason,
                "updated_at": utc_now(),
                "started_at": dt.datetime.fromtimestamp(self.started, dt.timezone.utc).replace(microsecond=0).isoformat(),
                "elapsed_s": round(elapsed, 1),
                "total": self.total,
                "done": done,
                "already_done_at_start": self.already_done,
                "ok_this_run": self.ok,
                "failed": self.failed,
                "remaining": remaining,
                "status_counts_this_run": dict(self.by_status),
                "bytes_original": self.bytes_original,
                "bytes_stored": self.bytes_stored,
                "rate_imgs_per_s": round(rate, 3),
                "eta_s": round(eta) if eta is not None else None,
                "eta": str(dt.timedelta(seconds=round(eta))) if eta is not None else None,
                "disk_free_gb": disk_free_gb,
            }


def free_gb(path):
    return round(shutil.disk_usage(path).free / 1e9, 2)


def read_paths_file(paths_file):
    """Read relative image paths from a .txt (one per line) or a CSV with relative_image_path."""
    path = Path(paths_file)
    text = path.read_text(encoding="utf-8")
    first = text.splitlines()[0] if text else ""
    if "relative_image_path" in first.split(","):
        with open(path, newline="", encoding="utf-8") as handle:
            items = [row["relative_image_path"] for row in csv.DictReader(handle)]
    else:
        items = text.splitlines()
    ordered = []
    seen = set()
    for item in items:
        item = item.strip()
        if not item or item.startswith("#"):
            continue
        if item.startswith(f"{PHYSIONET_FILES}/{JPG_PROJECT}/"):
            item = item[len(f"{PHYSIONET_FILES}/{JPG_PROJECT}/"):]
        validate_relative_path(item)
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def validate_relative_path(item):
    parts = item.split("/")
    if item.startswith("/") or ".." in parts or not item.startswith("files/"):
        raise DownloaderError(f"refusing unsafe or unexpected image path: {item!r}")


def download_one(session, relative_path, root, base_url, checksums, max_side, quality, attempts, sleep=time.sleep):
    """Download, verify, resize and store one image. Returns a ledger row dict.

    AuthError is re-raised so the caller can stop the whole run.
    """
    row = {column: "" for column in LEDGER_COLUMNS}
    row["relative_image_path"] = relative_path
    row["bytes_stored_int"] = 0
    url = f"{base_url}/{relative_path}" if base_url else relative_path
    expected = checksums.get(relative_path) if checksums else None

    data = None
    for mismatch_try in range(2):  # one extra download if the checksum mismatches
        try:
            data = fetch_bytes(session, url, attempts=attempts, sleep=sleep)
        except HttpError as error:
            row.update(status=STATUS_HTTP_ERROR, error=str(error), timestamp=utc_now())
            return row
        actual = sha256_bytes(data)
        if expected is None or actual == expected:
            break
    row["sha256_original"] = actual
    row["bytes_original"] = len(data)
    if expected is None:
        row["checksum_verified"] = CHECKSUM_UNAVAILABLE
    elif actual == expected:
        row["checksum_verified"] = CHECKSUM_TRUE
    else:
        row["checksum_verified"] = CHECKSUM_FALSE
        row.update(
            status=STATUS_CHECKSUM_MISMATCH,
            error=f"expected sha256 {expected}",
            timestamp=utc_now(),
        )
        return row

    try:
        stored, w0, h0, w1, h1 = process_image_bytes(data, max_side, quality)
    except Exception as error:  # PIL raises several exception types
        row.update(status=STATUS_DECODE_ERROR, error=f"{type(error).__name__}: {error}", timestamp=utc_now())
        return row

    write_bytes_atomic(Path(root) / relative_path, stored)
    row.update(
        width_original=w0,
        height_original=h0,
        width_stored=w1,
        height_stored=h1,
        sha256_stored=sha256_bytes(stored),
        status=STATUS_OK,
        timestamp=utc_now(),
    )
    row["bytes_stored_int"] = len(stored)
    return row


def configure_logging(log_path, verbose=False):
    log.handlers.clear()
    log.setLevel(logging.DEBUG if verbose else logging.INFO)
    log.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    log.addHandler(file_handler)
    log.addHandler(stream_handler)


def run_images(args, session=None, sleep=time.sleep):
    """Download every path in --paths that is not already complete. Returns exit code."""
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    configure_logging(root / LOG_NAME, getattr(args, "verbose", False))

    paths = read_paths_file(args.paths)
    if args.limit:
        paths = paths[: args.limit]
    ledger_path = root / LEDGER_NAME
    done = completed_paths(read_ledger(ledger_path), root)
    pending = [path for path in paths if path not in done]
    progress = Progress(total=len(paths), already_done=len(paths) - len(pending))
    log.info(
        "images: %d requested, %d already ok, %d pending; root=%s workers=%d max_side=%s quality=%d",
        len(paths), progress.already_done, len(pending), root, args.workers, args.max_side, args.quality,
    )

    progress_path = root / PROGRESS_NAME
    if not pending:
        progress.state = "finished"
        write_json_atomic(progress_path, progress.snapshot(free_gb(root)))
        log.info("nothing to do")
        return EXIT_OK

    min_free = args.min_free_gb
    if free_gb(root) < min_free:
        log.error("free disk %.1f GB below --min-free-gb %.1f; not starting", free_gb(root), min_free)
        progress.state, progress.stop_reason = "stopped", "low_disk"
        write_json_atomic(progress_path, progress.snapshot(free_gb(root)))
        return EXIT_DISK

    s3_uri = getattr(args, "s3_uri", None)
    if session is None:
        if s3_uri:
            session = S3Source(s3_uri, pool_size=args.workers)
        else:
            session = make_session(load_netrc_auth(args.netrc), pool_size=args.workers)
    checksums = None
    if not args.no_verify:
        if isinstance(session, S3Source):
            cache = Path(args.downloads_dir) / f"{JPG_PROJECT.replace('/', '-')}-SHA256SUMS.txt"
            if args.refresh_checksums or not cache.exists():
                write_bytes_atomic(cache, session.get_bytes("SHA256SUMS.txt"))
        checksums = load_checksums(session, JPG_PROJECT, args.downloads_dir, refresh=False)

    base_url = None if isinstance(session, S3Source) else f"{PHYSIONET_FILES}/{JPG_PROJECT}"
    log.info("source: %s", s3_uri or base_url)
    ledger = LedgerWriter(ledger_path)
    stop = threading.Event()
    exit_code = EXIT_OK

    def request_stop(reason, code):
        nonlocal exit_code
        if not stop.is_set():
            progress.stop_reason = reason
            exit_code = code
            stop.set()

    def progress_loop():
        while not stop.wait(args.progress_interval):
            snapshot = progress.snapshot(free_gb(root))
            write_json_atomic(progress_path, snapshot)
            log.info(
                "progress done=%d/%d failed=%d rate=%.2f img/s eta=%s free=%.1fGB",
                snapshot["done"], snapshot["total"], snapshot["failed"],
                snapshot["rate_imgs_per_s"], snapshot["eta"], snapshot["disk_free_gb"],
            )

    previous_handlers = {}

    def on_signal(signum, _frame):
        log.warning("received signal %d; finishing in-flight downloads then stopping", signum)
        request_stop("interrupted", EXIT_INTERRUPTED)

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, on_signal)

    reporter = threading.Thread(target=progress_loop, name="progress", daemon=True)
    reporter.start()
    write_json_atomic(progress_path, progress.snapshot(free_gb(root)))

    def handle_result(future):
        try:
            row = future.result()
        except AuthError as error:
            if progress.stop_reason != "auth_error":
                log.error("%s", error)
            request_stop("auth_error", EXIT_AUTH)
            return
        except Exception as error:  # unexpected (e.g. disk write failure): log and stop
            log.exception("unexpected error: %s", error)
            request_stop(f"unexpected_error: {type(error).__name__}", EXIT_FAILURES)
            return
        ledger.append(row)
        progress.record(row)
        if row["status"] != STATUS_OK:
            log.warning("%s %s: %s", row["status"], row["relative_image_path"], row["error"])

    max_in_flight = max(1, args.workers * 4)
    last_disk_check = 0.0
    in_flight = set()
    try:
        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="dl") as pool:
            for relative_path in pending:
                if stop.is_set():
                    break
                if time.time() - last_disk_check > 5:
                    last_disk_check = time.time()
                    free = free_gb(root)
                    if free < min_free:
                        log.error("free disk %.1f GB below --min-free-gb %.1f; stopping", free, min_free)
                        request_stop("low_disk", EXIT_DISK)
                        break
                while len(in_flight) >= max_in_flight:
                    finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for future in finished:
                        handle_result(future)
                if stop.is_set():
                    break
                in_flight.add(
                    pool.submit(
                        download_one, session, relative_path, root, base_url, checksums,
                        args.max_side, args.quality, args.attempts, sleep,
                    )
                )
            finished, _ = wait(in_flight)
            for future in finished:
                handle_result(future)
    finally:
        ledger.close()
        if progress.stop_reason:
            progress.state = "stopped"
        else:
            progress.state = "finished"
        stop.set()
        reporter.join(timeout=5)
        snapshot = progress.snapshot(free_gb(root))
        write_json_atomic(progress_path, snapshot)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        log.info(
            "%s: done=%d/%d failed_this_run=%d bytes_original=%d bytes_stored=%d%s",
            snapshot["state"], snapshot["done"], snapshot["total"], snapshot["failed"],
            snapshot["bytes_original"], snapshot["bytes_stored"],
            f" reason={progress.stop_reason}" if progress.stop_reason else "",
        )
    if exit_code == EXIT_OK and progress.failed:
        exit_code = EXIT_FAILURES
    return exit_code


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


def summarize(root, paths_file=None):
    root = Path(root)
    rows = read_ledger(root / LEDGER_NAME)
    counts = {}
    bytes_original = 0
    for row in rows.values():
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        if row["status"] == STATUS_OK:
            bytes_original += int(row["bytes_original"] or 0)
    complete = completed_paths(rows, root)
    summary = {
        "root": str(root),
        "ledger_unique_paths": len(rows),
        "latest_status_counts": counts,
        "ok_with_file_present": len(complete),
        "ok_but_file_missing": counts.get(STATUS_OK, 0) - len(complete),
        "bytes_original_ok": bytes_original,
        "checksum_verified_counts": {},
    }
    for row in rows.values():
        key = row["checksum_verified"] or "blank"
        summary["checksum_verified_counts"][key] = summary["checksum_verified_counts"].get(key, 0) + 1
    if paths_file:
        wanted = read_paths_file(paths_file)
        summary["requested"] = len(wanted)
        summary["remaining"] = sum(1 for path in wanted if path not in complete)
    progress_path = root / PROGRESS_NAME
    if progress_path.exists():
        try:
            summary["last_progress"] = json.loads(progress_path.read_text())
        except json.JSONDecodeError:
            summary["last_progress"] = "unreadable"
    if root.exists():
        summary["disk_free_gb"] = free_gb(root)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub):
        sub.add_argument("--netrc", type=Path, help="netrc file (default ~/.netrc)")
        sub.add_argument("--downloads-dir", type=Path, default=DEFAULT_DOWNLOADS,
                         help="cache for zips and SHA256SUMS.txt (default data/downloads)")
        sub.add_argument("--no-verify", action="store_true", help="skip SHA256SUMS.txt verification")
        sub.add_argument("--refresh-checksums", action="store_true",
                         help="re-download the cached SHA256SUMS.txt")
        sub.add_argument("--verbose", action="store_true")

    reports = subparsers.add_parser("reports", help="Download and extract mimic-cxr-reports.zip")
    add_common(reports)
    reports.add_argument("--dest", type=Path, default=DEFAULT_REPORTS_DEST,
                         help="extraction root (default data/mimic-cxr-reports)")

    images = subparsers.add_parser("images", help="Download, verify and resize MIMIC-CXR-JPG images")
    add_common(images)
    images.add_argument("--paths", required=True, type=Path,
                        help="text file of relative paths (files/p10/...jpg) or CSV with relative_image_path")
    images.add_argument("--root", type=Path, default=DEFAULT_JPG_ROOT,
                        help="storage root (default data/mimic-cxr-jpg/2.1.0)")
    images.add_argument("--workers", type=int, default=8)
    images.add_argument("--s3-uri",
                        help="read from PhysioNet's AWS copy instead of physionet.org, e.g. "
                             "s3://arn:aws:s3:us-east-1:<acct>:accesspoint/<name>/mimic-cxr-jpg/2.1.0")
    images.add_argument("--max-side", type=int, default=1024, help="long side in pixels; 0 keeps original size")
    images.add_argument("--quality", type=int, default=95)
    images.add_argument("--limit", type=int, help="only consider the first N paths (smoke tests)")
    images.add_argument("--attempts", type=int, default=5, help="HTTP attempts per image")
    images.add_argument("--min-free-gb", type=float, default=30.0, help="stop when free disk drops below this")
    images.add_argument("--progress-interval", type=float, default=30.0, help="seconds between progress writes")

    status = subparsers.add_parser("status", help="Summarise a download root")
    status.add_argument("--root", type=Path, default=DEFAULT_JPG_ROOT)
    status.add_argument("--paths", type=Path, help="optional path list to count remaining images")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "reports":
            print(json.dumps(run_reports(args), indent=2))
            return EXIT_OK
        if args.command == "images":
            if not 1 <= args.quality <= 100:
                raise DownloaderError("--quality must be between 1 and 100")
            if args.workers < 1:
                raise DownloaderError("--workers must be at least 1")
            return run_images(args)
        print(json.dumps(summarize(args.root, args.paths), indent=2))
        return EXIT_OK
    except (CredentialError, AuthError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_AUTH
    except DownloaderError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILURES


if __name__ == "__main__":
    sys.exit(main())
