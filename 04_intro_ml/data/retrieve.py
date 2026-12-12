"""Re-download the two original UCI files; run from any directory."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SOURCES = {
    "https://archive.ics.uci.edu/static/public/9/auto+mpg.zip": ["auto-mpg.data", "auto-mpg.names"],
    "https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip": ["yacht_hydrodynamics.data"],
}

if __name__ == "__main__":
    for url, names in SOURCES.items():
        with urlopen(url, timeout=60) as response:
            archive = ZipFile(BytesIO(response.read()))
        for name in names:
            (Path(__file__).parent / name).write_bytes(archive.read(name))
