from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    base = path.parent
    for key in ("data_root", "split_file", "output_dir"):
        value = Path(cfg[key])
        cfg[key] = str(value if value.is_absolute() else (base / value).resolve())
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_from_arg(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)

