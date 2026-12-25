"""Entry point for the FabStack application.

This module intentionally stays small. UI composition lives in the
``fabstack.presentation`` package and geometry lives in ``fabstack.domain``.
"""

import sys
import os

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QIcon
from PyQt5.QtCore import Qt

from fabstack.presentation.main_window import MainWindow
from fabstack.resources import APP_ICON_PATH
from fabstack.version import __author__, __version__


# ----------------- APPLICATION METADATA -----------------
__app_name__ = "FabStack"
__app_version__ = __version__
__app_author__ = __author__
__app_description__ = "Fabrication process cross-section visualiser"


def self_test(window) -> int:
    """Check a finished app: draw a process, and use the AI model if present.

    Used by the release builds: ``FabStack --self-test report.txt``.
    """
    import importlib.util

    steps = [
        {"operation": "Deposit", "material": "Gold", "thickness_um": 0.1},
        {"operation": "Etch", "material": "Gold", "depth_um": 0.05, "etch_mode": "anisotropic"},
    ]
    results = {
        "version": __app_version__,
        "steps": all(window._execute_assistant_command({"action": "operation", **step})[0] for step in steps),
        "images": os.path.exists(APP_ICON_PATH),
        "ai runtime": importlib.util.find_spec("llama_cpp") is not None,
    }
    planner = window._assistant_planner()
    results["ai model"] = planner.model_exists()
    plan = planner.generate_command_plan(
        "Deposit 50 nm gold, then etch 20 nm of the gold", window._build_assistant_context()
    )
    operations = [command.get("operation") for command in plan["commands"] if command["action"] == "operation"]
    results["plan"] = operations == ["Deposit", "Etch"]
    planner.shutdown()
    with open(sys.argv[sys.argv.index("--self-test") + 1], "w", encoding="utf-8") as report:
        report.writelines(f"{name}: {value}\n" for name, value in results.items())
    return 0 if results["steps"] and results["images"] and results["plan"] else 1


def main():
    """Create the Qt application, set the app icon, and show the main window."""
    QApplication.setAttribute(Qt.AA_DontUseNativeDialogs, True)
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationDisplayName(__app_name__)
    app.setApplicationVersion(__app_version__)

    # Global app icon (taskbar, title bar, etc.) – always from iconlogo.png
    if os.path.exists(APP_ICON_PATH):
        try:
            app.setWindowIcon(QIcon(APP_ICON_PATH))
        except Exception:
            # Icon is not critical; if something goes wrong, just continue
            pass

    window = MainWindow()
    if "--self-test" in sys.argv:
        sys.exit(self_test(window))
    window.showMaximized()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
