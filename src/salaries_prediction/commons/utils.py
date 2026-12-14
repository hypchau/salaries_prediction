"""Journalisation et petits utilitaires."""

import hashlib
import logging
import subprocess
from pathlib import Path

from salaries_prediction.commons.constants import PROJECT_ROOT


def get_logger(name: str = "salaries_prediction") -> logging.Logger:
    """Retourne un logger configuré une seule fois."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def get_git_commit(repo_dir: Path = PROJECT_ROOT) -> str:
    """Hash du commit Git courant, ou 'unknown' si Git n'est pas disponible."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def file_md5(path: str | Path) -> str:
    """Empreinte MD5 d'un fichier (sert de version du fichier brut)."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
