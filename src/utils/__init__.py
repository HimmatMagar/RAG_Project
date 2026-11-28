import json
from pathlib import Path


def load_data(data: Path):
    with open(data) as f:
        return json.load(f)