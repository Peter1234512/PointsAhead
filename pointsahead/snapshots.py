"""Select a configured saved run or read the packaged synthetic demo."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .artifacts import REPORT, code_id, load_run

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = PROJECT_ROOT / "runs" / "nba"
DEMO_BUNDLE = Path(__file__).with_name("demo_snapshot.zip")
TABLES = ("history.parquet", "predictions.parquet")


def selected_run() -> Path | None:
    configured = os.environ.get("POINTSAHEAD_RUN")
    if configured:
        return Path(configured).expanduser()
    if DEFAULT_RUN.exists():
        return DEFAULT_RUN
    return None


def load_bundled_demo(path: Path = DEMO_BUNDLE) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    try:
        with ZipFile(path) as bundle:
            report = json.loads(bundle.read(REPORT))
            if report["mode"] != "demo" or report["provenance"]["mode"] != "demo":
                raise ValueError("The bundled run must be synthetic.")
            if report["code_id"] != code_id():
                raise ValueError("Rebuild the bundled demo for the current pipeline.")
            tables = []
            for name in TABLES:
                content = bundle.read(name)
                if sha256(content).hexdigest() != report["digests"][name]:
                    raise ValueError(f"The bundled demo's {name} does not match its report.")
                tables.append(pd.read_parquet(BytesIO(content)))
    except (KeyError, TypeError) as exc:
        raise ValueError("The bundled demo snapshot is incomplete.") from exc
    return report, tables[0], tables[1]


def build_bundled_demo() -> None:
    from .pipeline import build

    with TemporaryDirectory(prefix=".pointsahead-demo-", dir=DEMO_BUNDLE.parent) as directory:
        root = Path(directory)
        build("demo", root)
        staged = root / DEMO_BUNDLE.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as bundle:
            for name in (REPORT, *TABLES):
                bundle.write(root / name, arcname=name)
        load_bundled_demo(staged)
        staged.replace(DEMO_BUNDLE)


if __name__ == "__main__":
    build_bundled_demo()
