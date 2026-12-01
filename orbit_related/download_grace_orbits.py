"""
Download daily GRACE / GRACE-FO Level-1B archives from PO.DAAC, extract the
GNV1B orbit positions of both satellites, and store monthly Parquet files with
geodetic coordinates and the intersatellite range.

Supported missions
------------------
grace    GRACE_L1B_GRAV_JPL_RL02          binary  GNV1B_YYYY-MM-DD_{A,B}_02.dat
gracefo  GRACEFO_L1B_ASCII_GRAV_JPL_RL04  ASCII   GNV1B_YYYY-MM-DD_{C,D}_04.txt

Examples
--------
    python download_grace_orbits.py --mission gracefo --start 2018-05-23 --end 2026-08-31
    python download_grace_orbits.py --mission grace   --start 2002-04-04 --end 2017-10-27
    python download_grace_orbits.py --mission grace   --start 2007-07-07 --end 2007-07-07 \
        --local-dir ./archives          # use already-downloaded archives

Authentication
--------------
The PO.DAAC archive is protected. Put your NASA Earthdata credentials in
~/.netrc (Windows: %USERPROFILE%\\_netrc):

    machine urs.earthdata.nasa.gov login <user> password <password>

Output
------
<output-dir>/orbit_YYYY_MM.parquet with columns

    gps_time                      GPS seconds since 2000-01-01 12:00:00
    latitude_<ID>, longitude_<ID>, altitude_<ID>   (WGS84, deg/deg/m), per satellite
    range_m                       intersatellite range from Cartesian positions (m)

Each day is trimmed to [00:00, 24:00) GPS time, because the daily archives
overlap their neighbours by about one minute.
"""

from __future__ import annotations

import argparse
import enum
import logging
import os
import re
import tarfile
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer


# ============================================================
# Configuration
# ============================================================

PODAAC_ROOT = (
    "https://archive.podaac.earthdata.nasa.gov/"
    "podaac-ops-cumulus-protected/"
)

DEFAULT_OUTPUT_ROOT = Path("orbit_data")
DEFAULT_TEMP_DIR = Path("orbit_downloads")

# GRACE and GRACE-FO time tags: GPS seconds since 2000-01-01 12:00:00.
GPS_EPOCH_DATE = date(2000, 1, 1)
GPS_EPOCH_OFFSET_S = 12 * 3600
SECONDS_PER_DAY = 86_400

# E = Earth-Centered, Earth-Fixed;  I = Earth-Centered Inertial
COORD_FRAMES = ("E", "I")

POSITION_COLUMNS = ["gps_time", "xpos", "ypos", "zpos"]

# ECEF (X, Y, Z) -> WGS84 geodetic (longitude, latitude, ellipsoidal height)
ECEF_TO_GEODETIC = Transformer.from_crs(
    "EPSG:4978",
    "EPSG:4979",
    always_xy=True,
)

log = logging.getLogger("grace_orbits")


# ============================================================
# Time helpers
# ============================================================

def daterange(start_date: date, end_date: date) -> Iterator[date]:
    """Yield dates inclusively."""
    current = start_date
    while current <= end_date:
        yield current
        current += timedelta(days=1)


def gps_seconds_at_midnight(day: date) -> int:
    """GPS seconds (since 2000-01-01 12:00:00) at 00:00:00 of `day`."""
    return (day - GPS_EPOCH_DATE).days * SECONDS_PER_DAY - GPS_EPOCH_OFFSET_S


def trim_to_day(df: pd.DataFrame, day: date) -> pd.DataFrame:
    """Keep epochs in [day 00:00, next day 00:00) GPS time."""
    t0 = gps_seconds_at_midnight(day)
    mask = (df["gps_time"] >= t0) & (df["gps_time"] < t0 + SECONDS_PER_DAY)
    return df.loc[mask].reset_index(drop=True)


# ============================================================
# GNV1B readers (one per file format)
# ============================================================

def select_positions(
    df: pd.DataFrame,
    satellite_id: str,
    coord_frame: str,
    source_name: str,
) -> pd.DataFrame:
    """
    Common post-processing for both formats: validate satellite ID and
    coordinate frame, keep time + Cartesian position, drop duplicates.
    """
    df = df[
        (df["sat_id"] == satellite_id)
        & (df["coord_ref"] == coord_frame)
    ]
    df = df.dropna(subset=POSITION_COLUMNS)

    if df.empty:
        raise ValueError(
            f"No valid data for satellite {satellite_id}, "
            f"coordinate frame {coord_frame}, in {source_name}"
        )

    return (
        df[POSITION_COLUMNS]
        .drop_duplicates(subset="gps_time", keep="last")
        .sort_values("gps_time")
        .reset_index(drop=True)
    )


def read_gnv_ascii(
    raw: bytes,
    source_name: str,
    satellite_id: str,
    coord_frame: str,
) -> pd.DataFrame:
    """
    GRACE-FO ASCII GNV1B: YAML header terminated by '# End of YAML header',
    followed by whitespace-separated records. Only the first six columns
    (time, ID, frame, x, y, z) are used.
    """
    content = raw.decode("utf-8-sig")
    marker = "# End of YAML header"

    position = content.find(marker)
    if position < 0:
        raise ValueError(f"Could not find '{marker}' in {source_name}")

    data_start = content.find("\n", position)
    data_text = content[data_start + 1:] if data_start >= 0 else ""

    df = pd.read_csv(
        StringIO(data_text),
        sep=r"\s+",
        comment="#",
        header=None,
        usecols=[0, 1, 2, 3, 4, 5],
        names=["gps_time", "sat_id", "coord_ref", "xpos", "ypos", "zpos"],
        dtype={
            "gps_time": "float64",
            "sat_id": "string",
            "coord_ref": "string",
            "xpos": "float64",
            "ypos": "float64",
            "zpos": "float64",
        },
    )

    if df.empty:
        raise ValueError(f"No position data found in {source_name}")

    return select_positions(df, satellite_id, coord_frame, source_name)


# GRACE RL02 binary GNV1B record (big-endian, 103 bytes), GRACE Level-1B
# Product User Handbook: gps_time, GRACE_id, coord_ref, position (3),
# position error (3), velocity (3), velocity error (3), qualflg.
GNV1B_BINARY_DTYPE = np.dtype([
    ("gps_time", ">i4"),
    ("sat_id", "S1"),
    ("coord_ref", "S1"),
    ("pos", ">f8", (3,)),
    ("pos_err", ">f8", (3,)),
    ("vel", ">f8", (3,)),
    ("vel_err", ">f8", (3,)),
    ("qualflg", "u1"),
])

BINARY_HEADER_END = b"END OF HEADER"


def parse_binary_header(header: bytes) -> dict[str, str]:
    """Parse 'KEY : VALUE' lines of a GRACE Level-1 binary file header."""
    fields: dict[str, str] = {}
    for line in header.decode("latin-1").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            # Repeated keys (e.g. INPUT FILE NAME) keep the first value.
            fields.setdefault(key.strip(), value.strip())
    return fields


def read_gnv_binary(
    raw: bytes,
    source_name: str,
    satellite_id: str,
    coord_frame: str,
) -> pd.DataFrame:
    """
    GRACE RL02 binary GNV1B: text header terminated by an 'END OF HEADER'
    line, followed by fixed-size big-endian records.
    """
    marker = raw.find(BINARY_HEADER_END)
    if marker < 0:
        raise ValueError(f"Could not find 'END OF HEADER' in {source_name}")

    newline = raw.find(b"\n", marker)
    if newline < 0:
        raise ValueError(f"Truncated header in {source_name}")
    data_offset = newline + 1

    header = parse_binary_header(raw[:marker])

    file_format = header.get("FILE FORMAT 0=BINARY 1=ASCII")
    if file_format is not None and file_format != "0":
        raise ValueError(
            f"{source_name} is not binary (FILE FORMAT = {file_format})"
        )

    n_bytes = len(raw) - data_offset
    record_size = GNV1B_BINARY_DTYPE.itemsize

    if n_bytes % record_size != 0:
        raise ValueError(
            f"{source_name}: {n_bytes} data bytes is not a multiple of "
            f"the {record_size}-byte GNV1B record size"
        )

    n_records = n_bytes // record_size
    expected = header.get("NUMBER OF DATA RECORDS")
    if expected is not None and int(expected) != n_records:
        raise ValueError(
            f"{source_name}: header announces {expected} records, "
            f"file contains {n_records}"
        )

    if n_records == 0:
        raise ValueError(f"No position data found in {source_name}")

    records = np.frombuffer(raw, dtype=GNV1B_BINARY_DTYPE, offset=data_offset)

    df = pd.DataFrame({
        "gps_time": records["gps_time"].astype("float64"),
        "sat_id": np.char.decode(records["sat_id"], "ascii"),
        "coord_ref": np.char.decode(records["coord_ref"], "ascii"),
        "xpos": records["pos"][:, 0].astype("float64"),
        "ypos": records["pos"][:, 1].astype("float64"),
        "zpos": records["pos"][:, 2].astype("float64"),
    })

    return select_positions(df, satellite_id, coord_frame, source_name)


GnvReader = Callable[[bytes, str, str, str], pd.DataFrame]


# ============================================================
# Mission definitions
# ============================================================

@dataclass(frozen=True)
class Mission:
    key: str
    label: str
    collection: str
    release: str                  # release tag in member names, e.g. "02"
    default_ids: tuple[str, str]
    archive_template: str         # strftime-style, formatted with `day`
    year_subdirectory: bool       # archive stored under <collection>/<YYYY>/
    member_extension: str         # ".txt" or ".dat"
    reader: GnvReader

    def archive_name(self, day: date) -> str:
        return self.archive_template.format(day=day)

    def archive_url(self, day: date) -> str:
        url = f"{PODAAC_ROOT}{self.collection}/"
        if self.year_subdirectory:
            url += f"{day:%Y}/"
        return url + self.archive_name(day)

    def member_pattern(self, day: date, satellite_id: str) -> re.Pattern:
        return re.compile(
            rf"^GNV1B_{day:%Y-%m-%d}.*_{re.escape(satellite_id)}"
            rf"_{re.escape(self.release)}{re.escape(self.member_extension)}$"
        )


MISSIONS: dict[str, Mission] = {
    "grace": Mission(
        key="grace",
        label="GRACE",
        collection="GRACE_L1B_GRAV_JPL_RL02",
        release="02",
        default_ids=("A", "B"),
        archive_template="grace_1B_{day:%Y-%m-%d}_02.tar.gz",
        year_subdirectory=True,
        member_extension=".dat",
        reader=read_gnv_binary,
    ),
    "gracefo": Mission(
        key="gracefo",
        label="GRACE-FO",
        collection="GRACEFO_L1B_ASCII_GRAV_JPL_RL04",
        release="04",
        default_ids=("C", "D"),
        archive_template="gracefo_1B_{day:%Y-%m-%d}_RL04.ascii.noLRI.tgz",
        year_subdirectory=False,
        member_extension=".txt",
        reader=read_gnv_ascii,
    ),
}


# ============================================================
# Download and archive handling
# ============================================================

class ArchiveNotFound(Exception):
    """The daily archive does not exist (data gap), as opposed to an error."""


def download_archive(
    session: requests.Session,
    url: str,
    destination: Path,
) -> None:
    """Download one archive to disk using streaming HTTP."""
    with session.get(url, stream=True, timeout=(30, 180)) as response:
        if response.status_code == 404:
            raise ArchiveNotFound(url)
        response.raise_for_status()

        # A failed Earthdata login ends on an HTML page with status 200.
        content_type = response.headers.get("Content-Type", "")
        if "text/html" in content_type:
            raise PermissionError(
                f"Received an HTML page instead of an archive for {url}. "
                "Check your Earthdata credentials in ~/.netrc."
            )

        with destination.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    if destination.stat().st_size == 0:
        raise IOError(f"Downloaded archive is empty: {url}")


def find_member(
    archive: tarfile.TarFile,
    pattern: re.Pattern,
    description: str,
) -> tarfile.TarInfo:
    """
    Find the unique archive member whose basename matches `pattern`.
    Matching on the basename makes nested directories irrelevant.
    """
    files = [m for m in archive.getmembers() if m.isfile()]
    matches = [m for m in files if pattern.fullmatch(Path(m.name).name)]

    if len(matches) != 1:
        candidates = sorted(
            Path(m.name).name for m in files
            if Path(m.name).name.startswith("GNV1B_")
        )
        raise FileNotFoundError(
            f"Expected exactly one {description}; found {len(matches)}. "
            f"GNV1B files in archive: {candidates}"
        )

    return matches[0]


def read_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    """Read a member into memory (nothing is extracted to disk)."""
    extracted = archive.extractfile(member)
    if extracted is None:
        raise IOError(f"Could not read archive member: {member.name}")
    with extracted:
        return extracted.read()


# ============================================================
# Pair satellite positions and calculate the range
# ============================================================

def combine_satellites(
    satellite_1: pd.DataFrame,
    satellite_2: pd.DataFrame,
    satellite_ids: tuple[str, str],
) -> pd.DataFrame:
    """Combine ECEF positions and output geodetic coordinates and range."""
    id1, id2 = satellite_ids

    def suffixed(df: pd.DataFrame, sat_id: str) -> pd.DataFrame:
        return df.rename(columns={
            "xpos": f"x_{sat_id}",
            "ypos": f"y_{sat_id}",
            "zpos": f"z_{sat_id}",
        })

    combined = pd.merge(
        suffixed(satellite_1, id1),
        suffixed(satellite_2, id2),
        on="gps_time",
        how="inner",
        validate="one_to_one",
    )

    if combined.empty:
        raise ValueError("No matching GPS epochs between satellites.")

    # Intersatellite range from Cartesian positions (metres).
    dx = combined[f"x_{id1}"] - combined[f"x_{id2}"]
    dy = combined[f"y_{id1}"] - combined[f"y_{id2}"]
    dz = combined[f"z_{id1}"] - combined[f"z_{id2}"]
    combined["range_m"] = np.sqrt(dx**2 + dy**2 + dz**2)

    for sat_id in (id1, id2):
        lon, lat, alt = ECEF_TO_GEODETIC.transform(
            combined[f"x_{sat_id}"].to_numpy(),
            combined[f"y_{sat_id}"].to_numpy(),
            combined[f"z_{sat_id}"].to_numpy(),
        )
        combined[f"latitude_{sat_id}"] = lat
        combined[f"longitude_{sat_id}"] = lon
        combined[f"altitude_{sat_id}"] = alt

    columns = ["gps_time"]
    for sat_id in (id1, id2):
        columns += [
            f"latitude_{sat_id}",
            f"longitude_{sat_id}",
            f"altitude_{sat_id}",
        ]
    columns.append("range_m")

    return (
        combined[columns]
        .sort_values("gps_time")
        .reset_index(drop=True)
    )


# ============================================================
# Extract one day from an archive on disk
# ============================================================

def extract_daily_orbit(
    archive_path: Path,
    day: date,
    mission: Mission,
    satellite_ids: tuple[str, str],
    coord_frame: str,
) -> pd.DataFrame:
    """Read both GNV1B files from a daily archive and pair them."""
    with tarfile.open(archive_path, mode="r:gz") as archive:
        satellite_dfs = []

        for satellite_id in satellite_ids:
            member = find_member(
                archive,
                mission.member_pattern(day, satellite_id),
                f"GNV1B file for satellite {satellite_id} on {day}",
            )
            name = Path(member.name).name
            log.debug("Reading %s from %s", name, archive_path.name)

            satellite_dfs.append(
                mission.reader(
                    read_member(archive, member),
                    name,
                    satellite_id,
                    coord_frame,
                )
            )

    daily = combine_satellites(*satellite_dfs, satellite_ids=satellite_ids)
    daily = trim_to_day(daily, day)

    if daily.empty:
        raise ValueError(f"No paired epochs within {day} after trimming.")

    return daily


# ============================================================
# Monthly Parquet output
# ============================================================

def monthly_output_path(output_dir: Path, year: int, month: int) -> Path:
    return output_dir / f"orbit_{year:04d}_{month:02d}.parquet"


def write_monthly_parquet(new_data: pd.DataFrame, output_path: Path) -> None:
    """
    Merge new records into a monthly Parquet file.

    Parquet does not support in-place appends, so existing records are read,
    merged, de-duplicated on gps_time (new records win, which makes reruns
    safe), and the file is atomically replaced via a temporary file in the
    same directory.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        existing = pd.read_parquet(output_path)
        if list(existing.columns) != list(new_data.columns):
            raise ValueError(
                f"Column mismatch with existing {output_path}: "
                f"{list(existing.columns)} vs {list(new_data.columns)}. "
                "Different satellite IDs or mission? Use another --output-dir."
            )
        combined = pd.concat([existing, new_data], ignore_index=True)
    else:
        combined = new_data

    combined = (
        combined
        .drop_duplicates(subset="gps_time", keep="last")
        .sort_values("gps_time")
        .reset_index(drop=True)
    )

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}_",
        suffix=".parquet.tmp",
        dir=output_path.parent,
    )
    os.close(fd)
    temp_path = Path(temp_name)

    try:
        combined.to_parquet(
            temp_path,
            index=False,
            engine="pyarrow",
            compression="zstd",
        )
        os.replace(temp_path, output_path)
    finally:
        temp_path.unlink(missing_ok=True)


class MonthlyParquetWriter:
    """
    Buffer daily results in memory and write each month once, when the
    month changes or the writer is closed, instead of rewriting the monthly
    file after every day. Buffered days are also flushed on errors and
    Ctrl+C (context manager).
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self._month: tuple[int, int] | None = None
        self._frames: list[pd.DataFrame] = []

    def add(self, day: date, daily: pd.DataFrame) -> None:
        month = (day.year, day.month)
        if self._month is not None and month != self._month:
            self.flush()
        self._month = month
        self._frames.append(daily)

    def flush(self) -> None:
        if self._month is None or not self._frames:
            return
        path = monthly_output_path(self.output_dir, *self._month)
        data = pd.concat(self._frames, ignore_index=True)
        write_monthly_parquet(data, path)
        log.info(
            "Wrote %s (%d days, %d epochs added)",
            path, len(self._frames), len(data),
        )
        self._frames = []

    def __enter__(self) -> "MonthlyParquetWriter":
        return self

    def __exit__(self, *exc_info) -> None:
        self.flush()


# ============================================================
# Process one day / an interval
# ============================================================

class DayStatus(enum.Enum):
    OK = "ok"
    MISSING = "missing"     # no archive for this day (data gap)
    FAILED = "failed"


def process_day(
    session: requests.Session | None,
    day: date,
    mission: Mission,
    satellite_ids: tuple[str, str],
    coord_frame: str,
    writer: MonthlyParquetWriter,
    temp_dir: Path,
    local_dir: Path | None = None,
) -> DayStatus:
    """
    Obtain, process and (if downloaded) delete one daily archive.
    With `local_dir`, archives are read from there and never deleted.
    """
    if local_dir is not None:
        archive_path = local_dir / mission.archive_name(day)
        downloaded = False
    else:
        archive_path = temp_dir / mission.archive_name(day)
        downloaded = True

    try:
        if downloaded:
            url = mission.archive_url(day)
            log.info("Downloading %s", url)
            download_archive(session, url, archive_path)
        elif not archive_path.exists():
            raise ArchiveNotFound(str(archive_path))

        daily = extract_daily_orbit(
            archive_path, day, mission, satellite_ids, coord_frame
        )
        writer.add(day, daily)

        log.info("Processed %s: %d epochs", day, len(daily))
        return DayStatus.OK

    except ArchiveNotFound as missing:
        log.warning("No archive for %s (%s)", day, missing)
        return DayStatus.MISSING

    except Exception:
        log.exception("Failed to process %s", day)
        return DayStatus.FAILED

    finally:
        # Delete downloaded archives straight away, also after failures.
        if downloaded and archive_path.exists():
            archive_path.unlink()
            log.debug("Deleted archive %s", archive_path)


def process_interval(
    mission: Mission,
    start_date: date,
    end_date: date,
    satellite_ids: tuple[str, str],
    coord_frame: str,
    output_dir: Path,
    temp_dir: Path = DEFAULT_TEMP_DIR,
    local_dir: Path | None = None,
) -> dict[DayStatus, list[date]]:
    if end_date < start_date:
        raise ValueError("End date must be on or after start date.")
    if len(satellite_ids) != 2 or satellite_ids[0] == satellite_ids[1]:
        raise ValueError("Provide exactly two distinct satellite IDs.")
    if coord_frame not in COORD_FRAMES:
        raise ValueError(f"coord_frame must be one of {COORD_FRAMES}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if local_dir is None:
        temp_dir.mkdir(parents=True, exist_ok=True)

    results: dict[DayStatus, list[date]] = {s: [] for s in DayStatus}

    # requests picks up Earthdata credentials from ~/.netrc.
    with requests.Session() as session, MonthlyParquetWriter(output_dir) as writer:
        session.headers.update({"User-Agent": "grace-orbit-processor/2.0"})

        for day in daterange(start_date, end_date):
            status = process_day(
                session if local_dir is None else None,
                day,
                mission,
                satellite_ids,
                coord_frame,
                writer,
                temp_dir,
                local_dir,
            )
            results[status].append(day)

    log.info(
        "%s: %d processed, %d missing, %d failed",
        mission.label,
        len(results[DayStatus.OK]),
        len(results[DayStatus.MISSING]),
        len(results[DayStatus.FAILED]),
    )
    if results[DayStatus.MISSING]:
        log.info("Missing days: %s", [str(d) for d in results[DayStatus.MISSING]])
    if results[DayStatus.FAILED]:
        log.warning("Failed days: %s", [str(d) for d in results[DayStatus.FAILED]])

    return results


# ============================================================
# Command line
# ============================================================

def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"Invalid date '{value}'") from err


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download daily GRACE / GRACE-FO GNV1B orbits and create "
            "monthly position/range Parquet files."
        )
    )
    parser.add_argument(
        "--mission", required=True, choices=sorted(MISSIONS),
        help="grace (RL02, binary) or gracefo (RL04, ASCII).",
    )
    parser.add_argument(
        "--start", required=True, type=parse_date,
        help="Start date, YYYY-MM-DD (inclusive).",
    )
    parser.add_argument(
        "--end", required=True, type=parse_date,
        help="End date, YYYY-MM-DD (inclusive).",
    )
    parser.add_argument(
        "--ids", nargs=2, metavar=("ID1", "ID2"),
        help="Satellite IDs (default: A B for grace, C D for gracefo).",
    )
    parser.add_argument(
        "--frame", choices=COORD_FRAMES, default="E",
        help="Coordinate frame: E (Earth-fixed, default) or I (inertial).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help=f"Output directory (default: {DEFAULT_OUTPUT_ROOT}/<mission>).",
    )
    parser.add_argument(
        "--temp-dir", type=Path, default=DEFAULT_TEMP_DIR,
        help=f"Download directory for archives (default: {DEFAULT_TEMP_DIR}).",
    )
    parser.add_argument(
        "--local-dir", type=Path,
        help="Read archives from this directory instead of downloading.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Debug logging.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    mission = MISSIONS[args.mission]
    satellite_ids = tuple(args.ids) if args.ids else mission.default_ids
    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / mission.key

    results = process_interval(
        mission,
        args.start,
        args.end,
        satellite_ids=satellite_ids,
        coord_frame=args.frame,
        output_dir=output_dir,
        temp_dir=args.temp_dir,
        local_dir=args.local_dir,
    )

    failed = results[DayStatus.FAILED]
    if failed:
        raise SystemExit(
            f"{len(failed)} day(s) failed. See the log above; "
            "rerun those dates to retry."
        )


if __name__ == "__main__":
    main()
