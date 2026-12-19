"""Read only pinned game logs, an authorized local CSV, or a synthetic fixture."""

from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random
from ssl import create_default_context
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import certifi
import pandas as pd

COLUMNS = [
    "player_id", "game_id", "game_date", "season", "player_name", "team", "minutes", "pts"
]
BASE = "https://huggingface.co/datasets/cbratkovics/nba-game-logs"
REVISION = "903ea37d263855a76cc4ceec93f4439aab79b114"
FIT_SEASONS = ("2021-22", "2022-23")
ORIGINAL = "2023-24"
REPLICATION = "2025-26"
SEASON_TO_DATE = "2026-27"
HOLDOUTS = (ORIGINAL, REPLICATION, SEASON_TO_DATE)
SNAPSHOT_REVISION = "81a904679f97e29089ccba82cb2b2e933438a10f"
DIGESTS = {
    "2021-22": "febba85ec9ad206f9e425e549535bdd657a66f6a72cbdfb1c4f596e851740ce0",
    "2022-23": "f398a553e4c92216fc2dfc4d25622470c8a62bd8254811fccb3496d4cafc553f",
    "2023-24": "5fff5e5a57dd73ea36b6610c61fb1cb182156ace89e5c8e1c7024427bb9eefc4",
    "2025-26": "2119a573915ebcd548a290e9d2d9c509921adb85b7e01e570908f423d60cb3a3",
    "2026-27": "72308d35c8d6db003496725b89a487b50b28bc7d49f6716adf883a9726eb40d7",
}


def _season_file(cache: Path, season: str) -> tuple[pd.DataFrame, dict]:
    """Check bytes before interpreting them, including on offline cache hits."""
    path = cache / f"game_logs_{season}.parquet"
    revision = SNAPSHOT_REVISION if season == SEASON_TO_DATE else REVISION
    url = f"{BASE}/resolve/{revision}/game_logs/{path.name}"
    cached = path.exists()
    if cached:
        payload = path.read_bytes()
    else:
        # Some Python builds on macOS lack a configured root certificate bundle.
        context = create_default_context()
        context.load_verify_locations(cafile=certifi.where())
        try:
            with urlopen(url, timeout=30, context=context) as response:
                payload = response.read()
        except OSError as exc:
            raise ValueError(
                f"Cannot download {path.name} from {url}. Check connectivity or use "
                f"the offline demo. Reason: {exc}"
            ) from exc
    digest = sha256(payload).hexdigest()
    if digest != DIGESTS[season]:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}. Check the source or move the stale "
            "cache file aside before retrying."
        )
    if not cached:
        # Never leave an incomplete download at the cache path.
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp.write(payload)
        Path(temp.name).replace(path)

    frame = pd.read_parquet(BytesIO(payload), columns=COLUMNS)
    if frame.empty or not frame["season"].eq(season).all() or frame["season"].isna().any():
        raise ValueError(f"Unexpected season labels or empty data in {path.name}.")
    return frame, {
        "name": path.name,
        "url": url,
        "revision": revision,
        "sha256": digest,
        "retrieved_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "rows": len(frame),
    }


def _demo() -> pd.DataFrame:
    """Create invented scores and IDs, independent of all downloaded records."""
    rng = Random(42)
    players = [
        "Avery Finch", "Blair West", "Casey Page", "Devin Moss",
        "Emery Shaw", "Frankie Reed", "Gale Lin", "Hollis Lake",
    ]
    rows = []
    for season in (*FIT_SEASONS, ORIGINAL):
        first_day = date(int(season[:4]), 10, 21)
        for game in range(36):
            day = first_day + timedelta(days=game * 4)
            for i, player in enumerate(players):
                minutes = max(1, min(48, round(rng.gauss(14 + 3 * i, 5))))
                points = max(0, round(minutes * (0.4 + 0.05 * i) + rng.gauss(0, 5)))
                rows.append((
                    f"demo-{i:02}", f"demo-{season}-{game:02}", day.isoformat(), season,
                    player, "SUN" if i < 4 else "ICE", minutes, points,
                ))
    return pd.DataFrame(rows, columns=COLUMNS)


def load_source(mode: str, cache: Path, csv_path: Path | None = None, *,
                test_season: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Return raw games and the provenance that will travel with the run report."""
    if test_season is not None and (mode != "nba" or test_season not in HOLDOUTS):
        raise ValueError(f"Only NBA mode supports a test season. Choose from {', '.join(HOLDOUTS)}.")
    if mode == "demo":
        return _demo(), {
            "mode": mode,
            "label": "Synthetic demo",
            "source": "Generated locally with seed 42",
            "revision": "demo-v1",
            "permissions": "Entirely invented player names, IDs and scores.",
            "known_gaps": "Synthetic data exercises the pipeline and cannot establish NBA accuracy.",
            "files": [],
        }
    if mode == "csv":
        if csv_path is None or not csv_path.is_file():
            raise ValueError("Provide a readable local CSV file for CSV mode.")
        payload = csv_path.read_bytes()
        try:
            # Converting IDs back to strings after numeric inference loses leading zeros.
            raw = pd.read_csv(BytesIO(payload), dtype="string", keep_default_na=False)
        except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValueError(f"Check the UTF-8 CSV header, delimiters and row lengths. {exc}") from exc
        if not isinstance(raw.index, pd.RangeIndex):
            # pandas can silently infer an index when the rows are wider than the header.
            raise ValueError("A CSV row has more fields than the header. Check delimiters and quoting.")
        return raw, {
            "mode": mode,
            "label": "Local CSV",
            "source": "User-supplied CSV",
            "revision": "local",
            "permissions": "Use only files you are authorized to analyze. No redistribution.",
            "known_gaps": "Coverage and season definitions depend on the supplied file.",
            "files": [{
                "name": csv_path.name,
                "sha256": sha256(payload).hexdigest(),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "rows": len(raw),
            }],
        }
    if mode != "nba":
        raise ValueError("Choose a data source from nba, csv or demo.")

    # The digest inventory is not a split. Choose exactly one holdout.
    selected = (*FIT_SEASONS, test_season or ORIGINAL)
    seasons = [_season_file(cache, season) for season in selected]
    partial = test_season == SEASON_TO_DATE
    card_revision = SNAPSHOT_REVISION if partial else REVISION
    return pd.concat([frame for frame, _ in seasons], ignore_index=True), {
        "mode": mode,
        "label": "NBA regular season",
        "source": f"{BASE}/blob/{card_revision}/README.md",
        "upstream": "https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores",
        "revision": "per-file" if partial else REVISION,
        "season_to_date": partial,
        "permissions": (
            "Personal, non-commercial portfolio use. CC0 applies to packaging. "
            "Underlying NBA terms still apply. Keep source records local."
        ),
        "known_gaps": (
            "Regular season only. The provider omits DNPs. Seven documented missing "
            "games in 2024-25 fall outside this run. Other omissions remain possible."
        ),
        "files": [info for _, info in seasons],
    }
