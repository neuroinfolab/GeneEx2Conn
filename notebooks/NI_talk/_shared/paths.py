"""Repo, data and NI_talk paths. Everything is derived from this file's location (repo convention)."""
import os
import sys
from pathlib import Path

NI_TALK = Path(__file__).resolve().parents[1]
REPO_ROOT = NI_TALK.parents[1]
DATA_ROOT = Path('/scratch/asr655/neuroinformatics/GeneEx2Conn_data')


def chapter_dir(n):
    """NI_talk/NN_<chapter>/ for chapter number n (e.g. chapter_dir(1) -> 01_distance_trends/)."""
    matches = sorted(NI_TALK.glob(f'{n:02d}_*'))
    if len(matches) != 1:
        raise FileNotFoundError(f'expected one folder matching {n:02d}_* in {NI_TALK}, found {matches}')
    return matches[0]


def enter_repo():
    """chdir to the repo root and put it on sys.path; the repo loaders read './data/...' relative paths."""
    os.chdir(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
