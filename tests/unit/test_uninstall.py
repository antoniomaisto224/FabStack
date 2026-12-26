"""Uninstalling moves only FabStack's own files, and only the chosen ones."""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fabstack import uninstall  # noqa: E402
from fabstack.assistant.prompts import MODEL_FILENAME  # noqa: E402


class UninstallTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.data = os.path.join(root.name, "FabStack")
        self.bin = os.path.join(root.name, "Bin")
        os.makedirs(self.data)
        os.makedirs(self.bin)
        self.app = os.path.join(root.name, "FabStack.app")
        os.makedirs(self.app)
        for name in (MODEL_FILENAME, "materials_library.json", "materials_library.json.bak",
                     "method_defaults.json", "parameter_defaults.json"):
            with open(os.path.join(self.data, name), "w", encoding="utf-8") as file:
                file.write("x")

        def to_bin(path):
            shutil.move(path, self.bin)
            return True, path

        for replacement in (
            patch.dict(os.environ, {"FABSTACK_DATA_DIR": self.data}),
            patch.object(uninstall.QFile, "moveToTrash", side_effect=to_bin),
            patch.object(uninstall, "QSettings"),
        ):
            replacement.start()
            self.addCleanup(replacement.stop)

    def test_everything_goes_including_the_folder_and_app(self):
        self.assertEqual(uninstall.remove(model=True, settings=True, app=self.app), [])
        self.assertFalse(os.path.exists(self.data))
        self.assertFalse(os.path.exists(self.app))

    def test_unticked_parts_stay(self):
        uninstall.remove(model=True, settings=False)
        self.assertEqual(uninstall.model_files(), [])
        self.assertEqual(len(uninstall.settings_files()), 4)
        self.assertTrue(os.path.exists(self.app))
        uninstall.QSettings.assert_not_called()

    def test_other_files_in_the_folder_stay(self):
        own = os.path.join(self.data, "my process.fab")
        with open(own, "w", encoding="utf-8") as file:
            file.write("mine")
        uninstall.remove(model=True, settings=True)
        self.assertEqual(os.listdir(self.data), ["my process.fab"])

    def test_app_stays_when_its_files_could_not_be_moved(self):
        uninstall.QFile.moveToTrash.side_effect = lambda path: (False, "")
        self.assertTrue(uninstall.remove(model=True, settings=True, app=self.app))
        self.assertTrue(os.path.exists(self.app))

    def test_only_an_installed_mac_app_is_offered(self):
        self.assertEqual(uninstall.installed_app(), "")
        inside = "FabStack.app/Contents/MacOS/FabStack"
        with patch.object(uninstall.sys, "platform", "darwin"), patch.object(
            uninstall.sys, "frozen", True, create=True
        ), patch.object(uninstall.os.path, "realpath", side_effect=lambda path: path):
            for folder, expected in (
                ("/Applications", "/Applications/FabStack.app"),
                ("/Volumes/FabStack", ""),
                ("/private/var/folders/x/AppTranslocation/y/d", ""),
            ):
                with patch.object(uninstall.sys, "executable", f"{folder}/{inside}"):
                    self.assertEqual(uninstall.installed_app(), expected)

    def test_sizes_are_readable(self):
        self.assertEqual(uninstall.readable_size(uninstall.model_files()), "1 bytes")


if __name__ == "__main__":
    unittest.main()
