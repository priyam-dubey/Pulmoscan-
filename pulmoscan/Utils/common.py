import os
import base64
import json
from pathlib import Path
from typing import Any

import yaml
import joblib
import numpy as np
from box import ConfigBox
from ensure import ensure_annotations
from pulmoscan.Logger import logger


@ensure_annotations
def load_yaml(path: Path) -> ConfigBox:
    """Load a YAML file and return as ConfigBox for dot-access."""
    with open(path) as f:
        content = yaml.safe_load(f)
    logger.info(f"Loaded YAML: {path}")
    return ConfigBox(content)


@ensure_annotations
def create_directories(paths: list, verbose: bool = True):
    """Create a list of directories, skipping if they already exist."""
    for path in paths:
        os.makedirs(path, exist_ok=True)
        if verbose:
            logger.info(f"Directory ready: {path}")


@ensure_annotations
def write_json(path: Path, data: dict):
    """Serialize a dict to JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Wrote JSON: {path}")


@ensure_annotations
def read_json(path: Path) -> ConfigBox:
    """Read a JSON file and return as ConfigBox."""
    with open(path) as f:
        content = json.load(f)
    logger.info(f"Read JSON: {path}")
    return ConfigBox(content)


@ensure_annotations
def save_binary(data: Any, path: Path):
    """Persist arbitrary Python object using joblib."""
    joblib.dump(value=data, filename=path)
    logger.info(f"Saved binary: {path}")


@ensure_annotations
def load_binary(path: Path) -> Any:
    """Load a joblib-persisted Python object."""
    data = joblib.load(path)
    logger.info(f"Loaded binary: {path}")
    return data


def get_file_size_kb(path: Path) -> str:
    size = round(os.path.getsize(path) / 1024)
    return f"{size} KB"


# ── Image helpers ──────────────────────────────────────────────────────────────

def decode_base64_image(img_string: str, filename: str):
    """Decode a base64-encoded image and save it to disk."""
    img_data = base64.b64decode(img_string)
    with open(filename, "wb") as f:
        f.write(img_data)


def encode_image_to_base64(image_path: str) -> str:
    """Read an image file and return its base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
