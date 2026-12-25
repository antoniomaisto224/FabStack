"""Side-effect-free lookup for bundled and source resources."""

import os
import sys


def resource_path(relative_path: str) -> str:
    """Resolve a resource without creating or modifying user data."""
    bundle_root = getattr(sys, "_MEIPASS", "")
    if bundle_root:
        return os.path.join(bundle_root, relative_path)

    package_asset = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "assets",
        relative_path,
    )
    if os.path.exists(package_asset):
        return package_asset

    # Large optional resources such as the GGUF model remain release-managed
    # beside the source package rather than being installed as package data.
    source_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(source_root, relative_path)


def model_file_path(filename: str, data_dir: str) -> str:
    """Find the optional AI model beside the program or in the data folder.

    A packaged app can't be changed after installation, so people put the
    model in FabStack's data folder.
    """
    beside_program = resource_path(filename)
    in_data_folder = os.path.join(data_dir, filename)
    if not os.path.exists(beside_program) and os.path.exists(in_data_folder):
        return in_data_folder
    return beside_program


__all__ = ["model_file_path", "resource_path"]
