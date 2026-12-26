"""Remove FabStack together with the files it keeps outside the app.

Everything is moved to the Bin, never erased, and only files that FabStack
itself creates are touched. Saved processes (.fab) are the user's own files.
"""

import os
import sys

from PyQt5.QtCore import QFile, QSettings

from fabstack.assistant.prompts import MODEL_FILENAME
from fabstack.resources import (
    MATERIALS_LIBRARY_FILENAME,
    METHOD_DEFAULTS_FILENAME,
    METHOD_RECIPES_FILENAME,
    PARAM_DEFAULTS_FILENAME,
    user_data_dir,
)

SETTINGS_FILENAMES = tuple(
    name + ending
    for name in (
        MATERIALS_LIBRARY_FILENAME,
        METHOD_DEFAULTS_FILENAME,
        METHOD_RECIPES_FILENAME,
        PARAM_DEFAULTS_FILENAME,
    )
    for ending in ("", ".bak", ".tmp")
)


def _existing(filenames):
    folder = user_data_dir()
    paths = [os.path.join(folder, name) for name in filenames]
    return [path for path in paths if os.path.isfile(path)]


def model_files():
    return _existing([MODEL_FILENAME])


def settings_files():
    return _existing(SETTINGS_FILENAMES)


def readable_size(paths) -> str:
    size = float(sum(os.path.getsize(path) for path in paths))
    for unit in ("bytes", "KB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


def installed_app() -> str:
    """The installed Mac app, or "" when there is none that can be moved."""
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        return ""
    path = os.path.realpath(sys.executable)
    while path != os.path.dirname(path):
        if path.endswith(".app"):
            break
        path = os.path.dirname(path)
    # An app opened from the installer disk is not installed.
    temporary = path.startswith("/Volumes/") or "/AppTranslocation/" in path
    return path if path.endswith(".app") and not temporary else ""


def move_to_bin(paths):
    """Move files to the Bin. Returns the ones that could not be moved."""
    failed = []
    for path in paths:
        moved = QFile.moveToTrash(path)
        if not (moved[0] if isinstance(moved, tuple) else moved):
            failed.append(path)
    return failed


def remove(*, model: bool, settings: bool, app: str = ""):
    """Move the chosen parts to the Bin, the app last."""
    failed = move_to_bin(
        (model_files() if model else []) + (settings_files() if settings else [])
    )
    if settings:
        preferences = QSettings("FabStack", "FabStack")
        preferences.clear()
        preferences.sync()
    try:
        # Only an empty folder goes; anything else in it is not FabStack's.
        leftovers = set(os.listdir(user_data_dir())) - {".DS_Store"}
        if not leftovers:
            failed += move_to_bin([user_data_dir()])
    except OSError:
        pass
    if app and not failed:
        failed += move_to_bin([app])
    return failed


__all__ = ["installed_app", "model_files", "readable_size", "remove", "settings_files"]
