"""The undercut of an isotropic etch: rounded, symmetric and exact in depth."""

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fabstack.domain.cross_section import CrossSection
from fabstack.rendering.undercut import (
    curved_wall_spans,
    draw_curved_walls,
    level_open_undersides,
    without_curved_walls,
)


def wafer(*windows, film=None):
    """A 20 µm wafer under a mask (material 3), and the mask openings."""
    xsec = CrossSection(
        width_px=300, height_px=100, substrate_index=1,
        substrate_thickness_px=20, substrate_thickness_um=20.0,
    )
    if film:
        xsec.deposit_physical(2, film)
    xsec.deposit_physical(3, 1.0)
    mask = np.zeros(300, dtype=bool)
    for start, end in windows:
        mask[start:end] = True
    xsec.etch_physical(3, 1.0, mask=mask)
    return xsec, mask


def heights(xsec, material):
    return np.asarray(xsec.row_heights_um) @ (xsec.grid == material)


class IsotropicEtchTests(unittest.TestCase):
    def test_undercut_is_symmetric_and_depth_exact(self):
        for depth in (0.2, 1.0, 3.0, 10.0):
            xsec, mask = wafer((120, 180))
            xsec.etch_physical(1, depth, mask=mask, mode="isotropic", undercut_columns=40)
            left = heights(xsec, 1)
            self.assertTrue(np.allclose(left[mask], 20.0 - depth))
            self.assertTrue(np.allclose(left, left[::-1]))
            self.assertEqual(int(np.sum(left[:120] < 20.0 - 1e-9)), 40)
            self.assertTrue(np.all(np.diff(left[:121]) <= 1e-9))
            self.assertTrue(np.allclose(heights(xsec, 3)[~mask], 1.0))

    def test_close_windows_overlap_and_stay_symmetric(self):
        def etched(*steps):
            xsec, _mask = wafer(*(window for window, _depth in steps))
            for (start, end), depth in steps:
                mask = np.zeros(300, dtype=bool)
                mask[start:end] = True
                xsec.etch_physical(1, depth, mask=mask, mode="isotropic", undercut_columns=40)
            return heights(xsec, 1)

        shallow, deep = ((100, 130), 1.0), ((150, 180), 5.0)
        first, second = etched(shallow), etched(deep)
        self.assertTrue(np.allclose(first[60:100], first[130:170][::-1]))
        self.assertTrue(np.allclose(second[110:150], second[180:220][::-1]))
        # In either order the result is both pockets together, nothing between.
        for steps in ((shallow, deep), (deep, shallow)):
            self.assertTrue(np.allclose(etched(*steps), np.minimum(first, second)))

    def test_two_etches_match_one_of_the_same_total_depth(self):
        once, mask = wafer((120, 180))
        once.etch_physical(1, 4.0, mask=mask, mode="isotropic", undercut_columns=40)
        twice, mask = wafer((120, 180))
        width = 40 / 2 ** 0.2
        for _ in range(2):
            twice.etch_physical(1, 2.0, mask=mask, mode="isotropic", undercut_columns=width)
        self.assertTrue(np.allclose(heights(once, 1), heights(twice, 1)))

    def test_film_etch_stops_at_the_layer_below(self):
        xsec, mask = wafer((120, 180), film=0.5)
        xsec.etch_physical(2, 0.8, mask=mask, mode="isotropic", undercut_columns=30)
        self.assertTrue(np.allclose(heights(xsec, 1), 20.0))
        self.assertTrue(np.allclose(heights(xsec, 2)[mask], 0.0))
        self.assertTrue(np.allclose(heights(xsec, 2)[:90], 0.5))

    def test_curved_walls_are_found_and_drawn_smoothly(self):
        flat, _mask = wafer((120, 180))
        self.assertEqual(curved_wall_spans(flat.grid), [])
        xsec, mask = wafer((120, 180))
        xsec.etch_physical(1, 3.0, mask=mask, mode="isotropic", undercut_columns=40)
        spans = curved_wall_spans(xsec.grid)
        self.assertEqual(len(spans), 2)
        self.assertEqual(curved_wall_spans(without_curved_walls(xsec.grid, spans)), [])

        kept = heights(xsec, 1)
        columns = []
        for x in range(300):
            open_column = bool(mask[x])
            columns.append([
                {"material": 0 if open_column else 3, "height_um": 1.0, "target_rows": 30},
                {"material": 0, "height_um": 20.0 - kept[x], "target_rows": 60 if kept[x] < 20 else 0},
                {"material": 1, "height_um": kept[x], "is_substrate_core": True,
                 "target_rows": 100 if kept[x] > 20 - 1e-9 else 40},
            ])
        draw_curved_walls(columns, spans, 0)
        rows = [column[2]["target_rows"] for column in columns]
        self.assertTrue(all(sum(s["target_rows"] for s in column) == 130 for column in columns))
        self.assertEqual(rows, rows[::-1])
        for i in range(1, 41):
            round_depth = 60 * (1 - ((i - 0.5) / 40) ** 2) ** 0.5
            self.assertAlmostEqual(100 - rows[120 - i], round_depth, delta=2)

    def test_a_narrow_window_is_not_part_of_the_curve(self):
        xsec, mask = wafer((150, 153))
        xsec.etch_physical(1, 3.0, mask=mask, mode="isotropic", undercut_columns=40)
        spans = curved_wall_spans(xsec.grid)
        self.assertEqual([last for _first, last in spans][0], 149)
        self.assertEqual([first for first, _last in spans][1], 153)

    def test_flipped_trench_does_not_lower_the_top_surface(self):
        columns = [
            [{"material": 1, "height_um": 20.0, "target_rows": 104},
             {"material": 2, "height_um": 1.0, "target_rows": 32}],
            [{"material": 1, "height_um": 15.0, "target_rows": 56},
             {"material": 0, "height_um": 6.0, "target_rows": 43}],
        ]
        level_open_undersides(columns, 0)
        self.assertEqual([s["target_rows"] for s in columns[0]], [104, 32])
        self.assertEqual([s["target_rows"] for s in columns[1]], [56, 80])


class NeighbouringEtchWindowTests(unittest.TestCase):
    def test_two_depths_side_by_side_accept_later_steps(self):
        silicon, resist = "Silicon (Si)", "Photoresist"

        def step(operation, material, **values):
            return {"action": "operation", "operation": operation, "material": material, **values}

        with tempfile.TemporaryDirectory() as data, patch.dict(
            os.environ, {"FABSTACK_DATA_DIR": data, "QT_QPA_PLATFORM": "offscreen"}
        ):
            from PyQt5.QtWidgets import QApplication
            from fabstack.presentation.main_window import MainWindow

            app = QApplication.instance() or QApplication([])
            window = MainWindow()
            commands = [{"action": "set_substrate", "material": silicon, "thickness_um": 20.0}]
            for opening, depth in (([0.3, 0.4], 1.0), ([0.5, 0.6], 5.0)):
                commands += [
                    step("Spincoating", resist, thickness_um=2.0),
                    step("Lithography", resist, windows=[opening]),
                    step("Etch", silicon, depth_um=depth, etch_mode="isotropic"),
                    step("Strip material", resist),
                ]
            commands += [
                step("Spincoating", resist, thickness_um=2.0),
                step("Strip material", resist),
                step("Bond", silicon, thickness_um=50.0),
            ]
            for command in commands:
                self.assertTrue(window._execute_assistant_command(command)[0], command)
            wafer_um = np.asarray(window.history[8]["row_heights_um"]) @ (window.history[8]["grid"] == 1)
            self.assertAlmostEqual(wafer_um[105], 19.0)
            self.assertAlmostEqual(wafer_um[165], 15.0)
            window.deleteLater()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
