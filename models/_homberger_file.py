"""VRPTW instances of Gehring and Homberger from SINTEF.

They are not part of this repository, because SINTEF does not state their terms. The archive (0.8 MB) that the notebook
uses is downloaded on first use, checked against a hash and kept in data/cache.
"""

import hashlib
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
SOURCE = "https://www.sintef.no/globalassets/project/top/vrptw/homberger/1000"
FILES = {
    "homberger_1000_customer_instances.zip": "2e96845ee870ef21f833a216a79866e812232d3d922db3e14c30790f06780a81",
}


def fetch(name: str) -> Path:
    url, target = f"{SOURCE}/{name}", CACHE / Path(name).name
    if not target.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "cuopt-examples-gamspy"})
        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != FILES[name]:
            raise RuntimeError(f"{url} has changed since the reference values were recorded")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
            file.write(content)
        os.replace(file.name, target)  # atomic, because several tests may download at the same time
    return target


def customers(instance: str, number: int) -> list[list[float]]:
    """Number, x, y, demand, ready time, due date and service time of the depot and the first customers."""
    with zipfile.ZipFile(fetch("homberger_1000_customer_instances.zip")) as archive:
        lines = archive.read(f"{instance}.TXT").decode().splitlines()
    rows = [[float(v) for v in line.split()] for line in lines if len(line.split()) == 7 and line.split()[0].isdigit()]
    return rows[: number + 1]
