
"""Download, verify and convert the PhysioNet EEG dataset."""

from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError, URLError
from http.client import IncompleteRead
from time import sleep, time_ns
import hashlib
import shutil

import pandas as pd


# ==================================================
# 1. Settings
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
PARQUET_DIR = ROOT / "data" / "parquet"

BASE_URL = (
    "https://physionet.org/files/auditory-eeg/1.0.0/"
)


# ==================================================
# 2. Calculate SHA-256 checksum
# ==================================================

def sha256(path):
    """Calculate the SHA-256 hash of a file."""

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


# ==================================================
# 3. Verify file integrity
# ==================================================

def verify_checksum(path, expected_hash):
    """Check whether a file matches its expected hash."""

    path = Path(path)

    if not path.is_file():
        return False

    return sha256(path) == expected_hash.lower()


# ==================================================
# 4. Download a file
# ==================================================

def _download_to(url, temporary):
    """Retry transient connection and transfer failures with bounded backoff."""

    retryable = {429, 500, 502, 503, 504}

    for attempt in range(3):
        request_url = url

        if attempt:
            separator = "&" if "?" in url else "?"
            request_url = (
                f"{url}{separator}retry={time_ns()}"
            )

        try:
            with urlopen(request_url, timeout=60) as response:
                expected = getattr(response, "length", None)
                with temporary.open("wb") as file:
                    shutil.copyfileobj(response, file)
                    if isinstance(expected, int) and file.tell() < expected:
                        raise ConnectionError("Truncated response")
            return

        except (URLError, ConnectionError, TimeoutError, IncompleteRead) as error:
            if attempt == 2:
                raise
            if isinstance(error, HTTPError):
                if error.code not in retryable:
                    raise
                error.close()
            elif isinstance(error, URLError) and not isinstance(
                error.reason, (ConnectionError, TimeoutError, IncompleteRead)
            ):
                raise

            delay = 2 ** (attempt + 1)
            print(f"{error}: retrying in {delay}s ({attempt + 2}/3)")
            sleep(delay)


def download_file(relative_path, destination,
                  expected_hash=None):
    """Download a file from PhysioNet."""

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    url = BASE_URL + relative_path

    temporary = destination.with_name(
        destination.name + ".part"
    )

    print(f"Downloading: {relative_path}")

    try:

        _download_to(url, temporary)

        if expected_hash is not None:

            if not verify_checksum(
                temporary, expected_hash
            ):
                raise ValueError(
                    f"Checksum mismatch: {relative_path}"
                )

        temporary.replace(destination)

    finally:

        temporary.unlink(missing_ok=True)


# ==================================================
# 5. Read the official checksum manifest
# ==================================================

def read_checksums(manifest_path):
    """Read the filenames and expected SHA-256 hashes."""

    checksums = {}

    with open(manifest_path, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            expected_hash, relative_path = (
                line.strip().split(maxsplit=1)
            )

            relative_path = relative_path.lstrip("*")

            checksums[relative_path] = expected_hash

    return checksums


# ==================================================
# 6. Convert CSV to Parquet
# ==================================================

def convert_to_parquet(csv_path, parquet_path):
    """Convert CSV to Parquet without changing the signal."""

    csv_path = Path(csv_path)
    parquet_path = Path(parquet_path)

    parquet_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # df = pd.read_csv(
    #     csv_path,
    #     float_precision="round_trip"
    # )

    df = pd.read_csv(csv_path)

    temporary = parquet_path.with_name(
        parquet_path.name + ".part"
    )

    try:

        df.to_parquet(
            temporary,
            engine="pyarrow",
            compression="snappy",
            index=False
        )

        temporary.replace(parquet_path)

    finally:

        temporary.unlink(missing_ok=True)


# ==================================================
# 7. Prepare the complete dataset
# ==================================================

def download_dataset(raw_dir=RAW_DIR,
                     parquet_dir=PARQUET_DIR):
    """Download, verify and convert the required dataset."""

    raw_dir = Path(raw_dir)
    parquet_dir = Path(parquet_dir)

    raw_dir.mkdir(parents=True, exist_ok=True)

    # Download the official checksum manifest.
    manifest_path = raw_dir / "SHA256SUMS.txt"

    download_file(
        "SHA256SUMS.txt",
        manifest_path
    )

    checksums = read_checksums(manifest_path)

    # Select only the required segmented recordings.
    eeg_files = sorted([
        path
        for path in checksums
        if path.startswith("Segmented_Data/")
        and path.endswith(".csv")
    ])

    if len(eeg_files) != 240:
        raise ValueError(
            f"Expected 240 recordings, found "
            f"{len(eeg_files)} in the manifest."
        )

    if "Subjects.csv" not in checksums:
        raise ValueError(
            "Subjects.csv is missing from the manifest."
        )

    required_files = eeg_files + ["Subjects.csv"]

    downloaded = 0
    reused = 0
    verified = 0
    converted = 0

    print("\n[1/2] Downloading and verifying files...\n")

    for relative_path in required_files:

        local_path = raw_dir / relative_path

        expected_hash = checksums[relative_path]

        if verify_checksum(local_path, expected_hash):

            reused += 1

        else:

            download_file(
                relative_path,
                local_path,
                expected_hash
            )

            downloaded += 1

        if not verify_checksum(
            local_path, expected_hash
        ):
            raise ValueError(
                f"Verification failed: {relative_path}"
            )

        verified += 1

        print(
            f"[{verified}/{len(required_files)}] "
            f"Verified: {relative_path}"
        )

    print("\n[2/2] Converting EEG recordings to Parquet...\n")

    for relative_path in eeg_files:

        csv_path = raw_dir / relative_path

        parquet_path = (
            parquet_dir / relative_path
        ).with_suffix(".parquet")

        convert_to_parquet(
            csv_path,
            parquet_path
        )

        converted += 1

        print(
            f"[{converted}/{len(eeg_files)}] "
            f"Converted: {parquet_path.name}"
        )

    print("\n" + "=" * 50)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 50)

    print("EEG recordings:", len(eeg_files))
    print("New downloads:", downloaded)
    print("Existing files reused:", reused)
    print("Verified original CSV files:", verified)
    print("Converted EEG recordings:", converted)

    print("Original data:", raw_dir)
    print("Parquet data:", parquet_dir)


# ==================================================
# 8. Script entry point
# ==================================================

if __name__ == "__main__":
    download_dataset()
