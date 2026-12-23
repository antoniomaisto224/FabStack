"""The Time parameter's unit in the step settings, titles and recipes."""

import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

from fabstack.presentation.main_window import MainWindow  # noqa: E402


class TimeUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.data_dir = tempfile.TemporaryDirectory()
        cls.environment = patch.dict(os.environ, {"FABSTACK_DATA_DIR": cls.data_dir.name})
        cls.environment.start()

    @classmethod
    def tearDownClass(cls):
        cls.environment.stop()
        cls.data_dir.cleanup()

    def setUp(self):
        self.window = MainWindow()
        self.addCleanup(self.window.deleteLater)
        self.window.parameter_classes = [
            {"name": "Temperature", "unit": "°C"}, {"name": "Time", "unit": "s"},
        ]
        self.window.is_expert_user = True
        self.window.open_operation_parameters_dialog()

    def _add(self, name, unit):
        self.window.param_class_name_edit.setText(name)
        self.window.param_class_unit_edit.setText(unit)
        with patch.object(QMessageBox, "warning") as warning:
            self.window.add_parameter_class()
        return warning.called

    def _remove(self, name):
        names = [entry["name"] for entry in self.window.parameter_classes]
        self.window.param_classes_list.setCurrentRow(names.index(name))
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            self.window.remove_selected_parameter_class()

    def _shown(self):
        return self.window.exposure_spin.text(), self.window.time_label.text()

    def test_remove_then_add_in_minutes_shows_minutes(self):
        self.window.exposure_spin.setValue(120)
        self._remove("Time")
        self.assertEqual(self.window.format_exposure(), "")
        self.assertFalse(self._add("Time", "min"))
        self.assertEqual(self._shown(), ("2.000 min", "Time (min):"))
        self.assertEqual(self.window.format_exposure(), "2 min")
        self.assertFalse(self._add("time", "seconds"))
        self.assertEqual(self._shown(), ("120.0 s", "Time (s):"))

    def test_adding_time_again_changes_the_unit_without_a_duplicate(self):
        self._add("Time", "hours")
        names = [entry["name"] for entry in self.window.parameter_classes]
        self.assertEqual(names, ["Temperature", "Time"])
        self.assertEqual(self._shown()[1], "Time (h):")

    def test_unknown_units_are_refused(self):
        self.assertTrue(self._add("Time", "lightyears"))
        self.assertTrue(self._add("Temperature", "K"))
        self.assertEqual(self._shown()[1], "Time (s):")

    def test_recipes_and_assistant_keep_the_same_time(self):
        self.window.exposure_spin.setValue(90)
        recipe = self.window._capture_current_method_state()
        self.assertEqual(recipe["time"], 90)
        self._add("Time", "min")
        self.window.exposure_spin.setValue(0)
        self.window._apply_method_state_to_widgets(recipe)
        self.assertAlmostEqual(self.window.exposure_spin.value(), 1.5)
        self.assertAlmostEqual(self.window._capture_current_method_state()["time"], 90)

        for command in (
            {"action": "operation", "operation": "Deposit", "material": "Gold", "thickness_um": 0.1},
            {"action": "operation", "operation": "Bake/Annealing", "material": "Gold",
             "temperature_c": 300, "time_s": 90},
        ):
            self.assertTrue(self.window._execute_assistant_command(command)[0])
        self.assertIn("Time 1.5 min", self.window.history[-1]["title"])


class CanvasTests(unittest.TestCase):
    def test_canvas_shows_no_dimensions_message(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        self.addCleanup(window.deleteLater)
        window.update_plot("")
        app.processEvents()
        texts = [text.get_text() for axis in window.canvas.fig.axes for text in axis.texts]
        self.assertFalse([text for text in texts if "dimension" in text.lower() or "Display detail" in text])


if __name__ == "__main__":
    unittest.main()
