import csv
import logging
import sys
from pathlib import Path
from typing import Dict, Optional


def get_logger(name: str = "amkies", log_file: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


class CSVLogger:
    """Append-only CSV logger whose columns grow as new keys appear."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = []
        self.fieldnames = []
        if self.path.exists():  # resumed run: keep the rows that are already there
            with open(self.path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.fieldnames = list(reader.fieldnames or [])
                self.rows = [dict(r) for r in reader]

    def log(self, row: Dict) -> None:
        self.rows.append(dict(row))
        for k in row:
            if k not in self.fieldnames:
                self.fieldnames.append(k)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames)
            w.writeheader()
            for r in self.rows:
                w.writerow({k: r.get(k, "") for k in self.fieldnames})
