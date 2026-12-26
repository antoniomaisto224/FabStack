"""Follow-up messages and resist handling in the AI section."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from fabstack.materials.colors import MATERIAL_COLORS  # noqa: E402
from fabstack.presentation.main_window import MainWindow  # noqa: E402


def _operation(operation, material, **values):
    return {"action": "operation", "operation": operation, "material": material, **values}


def _lithography(material="Photoresist"):
    return _operation(
        "Lithography", material, windows=[(0.35, 0.65)], invert_lithography=False
    )


class AssistantConversationTests(unittest.TestCase):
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
        self.window._build_process_assistant_dialog()
        self.window._assistant_planner().use_builtin_planner = False
        self.addCleanup(self.window.deleteLater)

    def _send(self, text):
        self.window.assistant_prompt_edit.setPlainText(text)
        with patch.object(self.window, "_start_assistant_generation") as start:
            self.window._send_assistant_prompt()
        return start.call_args.args[0]

    def _finish(self, sent, **plan):
        self.window._assistant_sent_request = sent
        self.window._assistant_generation_finished(plan, "", "")

    def _columns_with(self, material):
        index = self.window.material_names.index(material)
        return int((self.window.xsec.grid == index).any(axis=0).sum())

    def test_short_message_does_not_repeat_an_earlier_request(self):
        self._send("Spincoat 1 µm photoresist, then deposit 100 nm gold")
        self.assertEqual(self._send("lift off"), "lift off the photoresist")

    def test_answer_is_joined_only_to_the_question_it_answers(self):
        self._send("Spincoat 1 µm photoresist, then deposit 100 nm gold")
        self._finish("Deposit titanium", status="needs_clarification",
                     missing=["What thickness?"], commands=[])
        sent = self._send("50 nm")
        self.assertTrue(sent.startswith("Deposit titanium"))
        self.assertTrue(sent.endswith("50 nm"))
        self.assertNotIn("gold", sent)
        self.assertEqual(self._send("lift off"), "lift off the photoresist")

    def test_complete_new_request_is_not_treated_as_an_answer(self):
        self._finish("Deposit titanium", status="needs_clarification",
                     missing=["What thickness?"], commands=[])
        request = "Deposit 20 nm gold"
        self.assertEqual(self._send(request), request)

    def test_after_a_failed_step_only_unapplied_steps_are_sent(self):
        self.window._run_assistant_command_sequence([
            _operation("Deposit", "Gold", thickness_um=0.1),
            _operation("Lift-off", "Photoresist"),
            _operation("Deposit", "Titanium", thickness_um=0.05),
        ])
        sent = self._send("skip the lift-off")
        self.assertNotIn("Gold", sent)
        self.assertIn("Lift-off", sent)
        self.assertIn("Titanium", sent)

    def _reply(self, text):
        """Send a message that must be handled without asking the model."""
        self.window.assistant_prompt_edit.setPlainText(text)
        with patch.object(self.window, "_start_assistant_generation") as start:
            self.window._send_assistant_prompt()
        start.assert_not_called()
        plan = self.window._assistant_pending_plan
        return [command["operation"] for command in plan["commands"]] if plan else None

    def _covered_by(self, *layers):
        return [
            _operation("Spincoating", "Photoresist", thickness_um=1.0),
            _lithography(),
            *layers,
            _operation("Strip material", "Photoresist"),
        ]

    def test_strip_under_any_layer_asks_about_lift_off(self):
        layers = {
            "metal": _operation("Deposit", "Gold", thickness_um=0.1),
            "oxide": _operation("Deposit", "Silicon Dioxide (SiO2)", thickness_um=0.1),
            "nitride": _operation("Deposit", "Silicon Nitride (Si3N4)", thickness_um=0.1),
            "resist": _operation("Spincoating", "PR_SU-8 Photoresist", thickness_um=0.5),
        }
        for name, layer in layers.items():
            for answer, expected in (
                ("lift-off", "Lift-off"), ("yes", "Lift-off"), ("strip", "Strip material"),
            ):
                with self.subTest(layer=name, answer=answer):
                    self._finish("request", status="ready", missing=[],
                                 commands=self._covered_by(layer))
                    self.assertIsNone(self.window._assistant_pending_plan)
                    self.assertIn("Did you mean lift-off?", self.window._last_assistant_response())
                    self.assertIn(layer["material"], self.window._last_assistant_response())
                    self.assertEqual(self._reply(answer)[-1], expected)

    def test_strip_of_exposed_resist_does_not_ask(self):
        plans = {
            "nothing on top": self._covered_by(),
            "etched through the resist": self._covered_by(
                _operation("Etch", "Silicon (Si)", depth_um=1.0, etch_mode="anisotropic")),
            "top layer etched away": self._covered_by(
                _operation("Deposit", "Gold", thickness_um=0.1),
                _operation("Etch", "Gold", depth_um=0.1, etch_mode="anisotropic")),
            "layer below the resist": [
                _operation("Deposit", "Gold", thickness_um=0.1), *self._covered_by()],
        }
        for name, commands in plans.items():
            with self.subTest(name):
                self._finish("request", status="ready", missing=[], commands=commands)
                self.assertIsNotNone(self.window._assistant_pending_plan)

    def test_etch_under_a_closed_layer_is_questioned(self):
        oxide = _operation("Deposit", "Silicon Dioxide (SiO2)", thickness_um=0.5)
        resist = _operation("Spincoating", "Photoresist", thickness_um=1.0)
        etch_oxide = _operation("Etch", "Silicon Dioxide (SiO2)", depth_um=0.5, etch_mode="anisotropic")
        etch_silicon = _operation("Etch", "Silicon (Si)", depth_um=2.0, etch_mode="anisotropic")
        check = self.window._assistant_unreachable_etches
        questions = check([oxide, resist, _lithography(), etch_silicon])
        self.assertEqual(len(questions), 1)
        self.assertIn("Silicon Dioxide (SiO2) still covers the Silicon (Si)", questions[0])
        good = [oxide, resist, _lithography(), etch_oxide, etch_silicon]
        self.assertEqual(check(good), [])
        for step in good:
            self.assertTrue(self.window._execute_assistant_command(step)[0])
        self.assertEqual(check([etch_silicon]), [])

    def test_lift_off_messages_correct_a_planned_strip(self):
        for text in ("make a lift off then", "no lift off operation", "I meant lift-off, not strip",
                     "no, liftoff", "lift off the gold instead of stripping"):
            with self.subTest(text):
                self._finish("strip it", status="ready", missing=[], commands=self._covered_by())
                self.assertEqual(self._reply(text)[-1], "Lift-off")
                self.assertEqual(self._reply(text)[-1], "Lift-off", "repeated message")

    def _plan(self, request, *commands):
        planner = self.window._assistant_planner()
        raw = json.dumps({"steps": [], "commands": [
            {"action": "operation", **command} if "action" not in command else command for command in commands
        ]})
        with patch.object(planner, "_generate_command_json_with_model", return_value=raw):
            return planner.generate_command_plan(request, self.window._build_assistant_context())

    def test_etch_uses_the_named_layer_that_is_on_the_wafer(self):
        glass = {"action": "set_substrate", "material": "Glass", "thickness": "525 µm"}
        etch = {"operation": "Etch", "material": "Fused Silica", "depth": "300 nm", "etch_mode": "anisotropic"}
        plan = self._plan("on a glass wafer of 525 µm etch the glass for 300 nm", glass, etch)
        self.assertEqual(plan["status"], "ready")
        self.assertEqual(plan["commands"][-1]["material"], "Glass")
        self.assertNotIn("Fused Silica", [command["material"] for command in plan["commands"]])
        self.assertIn("I used Glass, as you wrote", plan["notes"][0])

    def test_etch_of_an_absent_material_asks_instead_of_guessing(self):
        gold = {"operation": "Deposit", "material": "Gold", "thickness": "100 nm"}
        etch = {"operation": "Etch", "material": "Chromium", "depth": "20 nm", "etch_mode": "anisotropic"}
        plan = self._plan("deposit 100 nm gold, then etch 20 nm of chrome", gold, etch)
        self.assertEqual(plan["status"], "needs_clarification")
        self.assertIn("Chromium isn’t on the wafer", plan["missing"][0])

    def test_answer_about_an_absent_material_is_used(self):
        etch = {"operation": "Etch", "material": "Chromium", "depth": "20 nm", "etch_mode": "anisotropic"}
        for answer in ("I mean the silicon", "yes", "silicon"):
            with self.subTest(answer):
                plan = self._plan("etch the chrome by 20 nm", etch)
                self.assertTrue(plan["missing"][0].endswith("Do you mean Silicon (Si)?"))
                self._finish("etch the chrome by 20 nm", **plan)
                self.assertIsNone(self.window._assistant_pending_plan)
                self.assertEqual(self._reply(answer), ["Etch"])
                command = self.window._assistant_pending_plan["commands"][0]
                self.assertEqual((command["material"], command["depth_um"]), ("Silicon (Si)", 0.02))

    def test_two_absent_layers_are_asked_one_after_the_other(self):
        etch = {"operation": "Etch", "depth": "20 nm", "etch_mode": "anisotropic"}
        plan = self._plan("etch 20 nm of chrome and 20 nm of titanium",
                          {**etch, "material": "Chromium"}, {**etch, "material": "Titanium"})
        self._finish("etch 20 nm of chrome and 20 nm of titanium", **plan)
        self.assertIsNone(self._reply("silicon"))
        self.assertIn("Titanium", self.window._last_assistant_response())
        self.assertEqual(self._reply("yes"), ["Etch", "Etch"])

    def test_material_name_is_not_kept_as_a_method(self):
        spin = {"operation": "Spincoating", "material": "Photoresist", "thickness": "2 µm",
                "method": "PR_SU-8 Photoresist"}
        self.assertNotIn("method", self._plan("spin 2 µm photoresist", spin)["commands"][-1])

    def test_fill_uses_what_is_left_of_the_etch(self):
        etch = {"operation": "Etch", "material": "Silicon (Si)", "depth": "2 µm", "etch_mode": "anisotropic"}
        film = {"operation": "Deposit", "material": "Titanium", "thickness": "50 nm"}
        fill = {"operation": "Deposit", "material": "Gold", "thickness": "fill"}
        plan = self._plan("etch 2 µm of silicon, deposit 50 nm titanium, fill with gold", etch, film, fill)
        self.assertAlmostEqual(plan["commands"][-1]["thickness_um"], 1.95)
        self.assertEqual(len(plan["notes"]), 1)
        self.assertEqual(self._plan("fill with gold", fill)["status"], "needs_clarification")
        # The etch may already be on the wafer from an earlier message.
        for command in (
            _operation("Etch", "Silicon (Si)", depth_um=2.0, etch_mode="anisotropic"),
            _operation("Deposit", "Titanium", thickness_um=0.5),
        ):
            self.assertTrue(self.window._execute_assistant_command(command)[0])
        self.assertAlmostEqual(self._plan("fill with gold", fill)["commands"][-1]["thickness_um"], 1.5)

    def test_thin_down_by_and_to(self):
        planner = self.window._assistant_planner()
        for text, depth in (("thin the gold down by 50 nm", 0.05), ("thin the gold down to 50 nm", 0.2)):
            with self.subTest(text):
                raw = json.dumps({"steps": ["deposit 0.25 µm gold", text], "commands": [
                    {"action": "operation", "operation": "Deposit", "material": "Gold", "thickness": "0.25 µm"},
                    {"action": "operation", "operation": "Etch", "material": "Gold",
                     "depth": "calc: 0.25 µm - 50 nm", "etch_mode": "anisotropic"},
                ]})
                with patch.object(planner, "_generate_command_json_with_model", return_value=raw):
                    plan = planner.generate_command_plan(
                        f"deposit 0.25 µm gold, then {text}", self.window._build_assistant_context())
                self.assertAlmostEqual(plan["commands"][-1]["depth_um"], depth)
                self.assertEqual(plan["doubts"], [])

    def test_written_windows_are_used_as_written(self):
        for window, mode, expected in (
            ("0.3 to 0.4", "manual", [(0.3, 0.4)]),
            ("central window from 0.3 to 0.4", "auto", [(0.3, 0.4)]),
            ("0.1 to 0.2 and 0.6 to 0.8", "manual", [(0.1, 0.2), (0.6, 0.8)]),
            ("central window of 0.2 and one from 0.7 to 0.8", "auto", [(0.7, 0.8), (0.4, 0.6)]),
            ("central window of 0.4", "auto", [(0.3, 0.7)]),
        ):
            with self.subTest(window=window):
                spin = {"operation": "Spincoating", "material": "Photoresist", "thickness": "2 µm", "method": "manual"}
                litho = {"operation": "Lithography", "material": "Photoresist",
                         "window": window, "windowing_mode": mode}
                plan = self._plan(f"spin 2 µm photoresist and open {window}", spin, litho)
                self.assertNotIn("method", plan["commands"][-2])
                self.assertNotEqual(plan["commands"][-1].get("windowing_mode"), "manual")
                found = plan["commands"][-1]["windows"]
                self.assertTrue(np.allclose(sorted(found), sorted(expected)), found)
        litho = {"operation": "Lithography", "material": "Photoresist", "window": "", "windowing_mode": "manual"}
        plan = self._plan("define the windows manually", litho)
        self.assertEqual(plan["commands"][-1]["windowing_mode"], "manual")

    def test_second_window_etches_the_mask_before_the_silicon(self):
        nitride, silicon, resist = "Silicon Nitride (Si3N4)", "Silicon (Si)", "Photoresist"
        for command in (
            _operation("Deposit", nitride, thickness_um=1.0),
            _operation("Spincoating", resist, thickness_um=2.0),
            _operation("Lithography", resist, windows=[[0.3, 0.4]]),
            _operation("Etch", nitride, depth_um=1.0, etch_mode="anisotropic"),
            _operation("Etch", silicon, depth_um=1.0, etch_mode="isotropic"),
            _operation("Strip material", resist),
            _operation("Spincoating", resist, thickness_um=2.0),
        ):
            self.assertTrue(self.window._execute_assistant_command(command)[0], command)
        plan = self._plan(
            "open 0.5 to 0.6, etch all the silicon nitride, then 5 µm silicon",
            {"operation": "Lithography", "material": resist, "window": "0.5 to 0.6"},
            {"operation": "Etch", "material": nitride, "depth": "all", "etch_mode": "anisotropic"},
            {"operation": "Etch", "material": silicon, "depth": "5 µm", "etch_mode": "isotropic"},
        )
        etches = [(c["material"], c["depth_um"]) for c in plan["commands"] if c.get("operation") == "Etch"]
        self.assertEqual(etches, [(nitride, 1.0), (silicon, 5.0)])

    def test_clean_without_a_material_uses_the_layer_on_top(self):
        clean = {"operation": "Clean / Surface prep"}
        oxide = {"operation": "Deposit", "material": "Silicon Dioxide (SiO2)", "thickness": "500 nm"}
        etch = {"operation": "Etch", "material": "Silicon Dioxide (SiO2)", "depth": "100 nm"}
        plan = self._plan("clean the surface, deposit 500 nm silicon dioxide", clean, oxide)
        self.assertEqual(plan["status"], "ready")
        cleaned = [c["material"] for c in plan["commands"] if c.get("operation") == clean["operation"]]
        self.assertEqual(cleaned, ["Silicon (Si)"])
        plan = self._plan("deposit 500 nm silicon dioxide and clean", oxide, clean)
        self.assertEqual(plan["commands"][-1]["material"], "Silicon Dioxide (SiO2)")
        plan = self._plan("etch 100 nm of silicon dioxide and clean", oxide, etch, clean)
        self.assertEqual(plan["status"], "needs_clarification")

    def test_a_wafer_is_drawn_thicker_than_thinner_layers(self):
        silicon, oxide = "Silicon (Si)", "Silicon Dioxide (SiO2)"

        def drawn(*commands):
            for command in commands:
                self.assertTrue(self.window._execute_assistant_command(command)[0], command)
            xsec = self.window.xsec
            self.window._display_grid_auto(xsec.grid, row_heights_um=xsec.copy_row_heights())
            column = self.window._last_display_remap_info["column_segments"][0]
            return [segment["display_end"] - segment["display_start"] for segment in column]

        for wafer in (20.0, 100.0, 200.0, 525.0):
            self.window.reset_wafer()
            layer, body = drawn(
                {"action": "set_substrate", "material": silicon, "thickness_um": wafer},
                _operation("Deposit", oxide, thickness_um=5.0))
            self.assertGreater(body, layer, wafer)
        self.window.reset_wafer()
        thinned, buried, handle = drawn(
            {"action": "set_substrate", "material": silicon, "thickness_um": 20.0},
            _operation("Deposit", oxide, thickness_um=1.0),
            _operation("Bond", silicon, thickness_um=10.0),
            _operation("Etch", silicon, depth_um=7.0, etch_mode="anisotropic"))
        self.assertGreater(thinned, buried)
        self.assertGreater(handle, thinned)

    def test_low_detail_shrinks_layers_but_keeps_their_order(self):
        for command in (
            {"action": "set_substrate", "material": "Silicon (Si)", "thickness_um": 200.0},
            _operation("Deposit", "Titanium", thickness_um=0.005),
            _operation("Deposit", "Gold", thickness_um=0.05),
            _operation("Spincoating", "Photoresist", thickness_um=5.0),
        ):
            self.assertTrue(self.window._execute_assistant_command(command)[0], command)
        xsec = self.window.xsec
        heights = {}
        for detail in (0.05, 0.10, 0.25, 0.50):
            self.window.feature_scale_factor = detail
            self.window._display_grid_auto(xsec.grid, row_heights_um=xsec.copy_row_heights())
            heights[detail] = [
                segment["display_end"] - segment["display_start"]
                for segment in self.window._last_display_remap_info["column_segments"][0]
            ]
            resist, gold, titanium, wafer = heights[detail]
            self.assertTrue(wafer > resist > gold > titanium > 0, heights[detail])
        self.assertEqual(heights[0.05], heights[0.10])
        self.assertLess(heights[0.10][0], heights[0.25][0] / 2)
        self.assertEqual(len({rows[-1] for rows in heights.values()}), 1)

    def test_uninstall_help_only_shows_the_folder(self):
        folder = os.environ["FABSTACK_DATA_DIR"]
        before = sorted(os.listdir(folder))
        for show in (False, True):
            def click(message):
                self.assertIn(folder, message.informativeText())
                buttons = {button.text().replace("&", ""): button for button in message.buttons()}
                buttons["Show folder" if show else "OK"].click()

            with patch("fabstack.presentation.main_window.QMessageBox.exec_", click), patch(
                "fabstack.presentation.main_window.QProcess.startDetached"
            ) as start, patch("fabstack.presentation.main_window.QDesktopServices.openUrl") as url:
                self.window.show_uninstall_help()
            self.assertEqual(start.call_count + url.call_count, int(show))
        self.assertEqual(sorted(os.listdir(folder)), before)

    def test_materials_have_their_usual_colours(self):
        for material, colour in (("Titanium", "#74798a"), ("Gold", "#d4af37"), ("Copper", "#c8703a")):
            self.window._assistant_ensure_material(material)
            index = self.window.material_names.index(material)
            self.assertEqual(self.window.material_colors[index], colour)
        self.assertEqual(len(set(MATERIAL_COLORS.values())), len(MATERIAL_COLORS))

    def test_steps_show_only_values_that_were_set(self):
        window, resist, oxide = self.window, "Photoresist", "Silicon Dioxide (SiO2)"
        window.parameter_classes = [
            {"name": "Temperature", "unit": "°C"}, {"name": "Time", "unit": "s"},
        ]
        for material in (resist, oxide):
            window._assistant_ensure_material(material)

        def apply(operation, material):
            window.op_combo.setCurrentIndex(window.op_combo.findText(operation))
            window.material_combo.setCurrentIndex(window._material_combo_index_by_full_name(material))
            window.thick_spin.setValue(1.0)
            window.depth_spin.setValue(0.5)
            window.apply_operation()
            return window.history[-1]["title"]

        self.assertEqual(apply("Deposit", oxide).count("°C"), 0)
        self.assertEqual(apply("Spincoating", resist), "Spin coat Photoresist (1 µm)")
        window.temp_spin.setValue(3000)
        self.assertIn("3000 rpm", apply("Spincoating", resist))
        self.assertEqual(apply("Strip material", resist), "Strip Photoresist")
        self.assertEqual(
            apply("Etch", oxide), "Etch Silicon Dioxide (SiO2) (0.5 µm) anisotropic")
        window._set_etchant_combo_value("HF")
        window.temp_spin.setValue(25.0)
        window.depth_spin.setValue(0.1)
        window.apply_operation()
        self.assertIn("HF — 25.0 °C", window.history[-1]["title"])
        self.assertEqual(apply("Spincoating", resist), "Spin coat Photoresist (1 µm)")
        self.assertEqual(apply("Strip material", resist), "Strip Photoresist")

    def test_plan_shows_the_bake_settings(self):
        label = self.window._assistant_command_label(
            _operation("Bake/Annealing", "Photoresist", temperature_c=110.0, time_s=60.0))
        self.assertEqual(label, "Bake / anneal Photoresist — 110 °C · 60 s")

    def test_all_of_a_layer_uses_its_thickness(self):
        oxide = {"operation": "Deposit", "material": "Silicon Dioxide (SiO2)", "thickness": "500 nm"}
        etch = {"operation": "Etch", "material": "Silicon Dioxide (SiO2)", "depth": "all", "etch_mode": "anisotropic"}
        plan = self._plan("deposit 500 nm silicon dioxide, then etch all the oxide", oxide, etch)
        self.assertEqual(plan["commands"][-1]["depth_um"], 0.5)
        self.assertEqual(plan["doubts"], [])
        self.window._execute_assistant_command(
            _operation("Deposit", "Silicon Dioxide (SiO2)", thickness_um=0.3))
        self.assertEqual(self._plan("etch all the oxide", etch)["commands"][-1]["depth_um"], 0.3)
        silicon = {**etch, "material": "Silicon (Si)"}
        self.assertEqual(self._plan("etch all the silicon", silicon)["status"], "needs_clarification")

    def test_etch_order_follows_layers_added_by_the_plan(self):
        def etch(material, depth):
            return {"operation": "Etch", "material": material, "depth": depth, "etch_mode": "anisotropic"}
        oxide = {"operation": "Deposit", "material": "Silicon Dioxide (SiO2)", "thickness": "500 nm"}
        for etches in (
            [etch("Silicon Dioxide (SiO2)", "500 nm"), etch("Silicon (Si)", "2 µm")],
            [etch("Silicon (Si)", "2 µm"), etch("Silicon Dioxide (SiO2)", "500 nm")],
        ):
            plan = self._plan("deposit 500 nm oxide, etch 500 nm oxide and 2 µm silicon", oxide, *etches)
            self.assertEqual([command["material"] for command in plan["commands"][-2:]],
                             ["Silicon Dioxide (SiO2)", "Silicon (Si)"])

    def test_dimension_left_out_of_the_plan_is_reported(self):
        planner = self.window._assistant_planner()
        context = self.window._build_assistant_context()
        raw = '{"steps": ["x"], "commands": [{"action": "operation", "operation": "Deposit", "material": "Gold", "thickness": "50 nm"}]}'
        with patch.object(planner, "_generate_command_json_with_model", return_value=raw):
            notes = planner.generate_command_plan("on a glass wafer of 525 um deposit 50 nm gold", context)["doubts"]
            self.assertEqual(notes, ["You wrote 525 µm, but this plan doesn’t use it. What is it for?"])
            self.assertEqual(planner.generate_command_plan("deposit 50 nm gold", context)["doubts"], [])

    def _doubtful(self, sent="deposit 50 nm gold on a 525 um glass wafer"):
        self._finish(sent, status="ready", missing=[], notes=[], doubts=["What is 525 µm for?"],
                     commands=[_operation("Deposit", "Gold", thickness_um=0.05)])
        return self.window._last_assistant_response()

    def test_doubtful_plan_asks_before_it_can_be_applied(self):
        shown = self._doubtful()
        self.assertIsNone(self.window._assistant_pending_plan)
        self.assertIn("Deposit Gold — 0.05 µm", shown)
        self.assertIn("What is 525 µm for?", shown)
        self.assertEqual(self._reply("ok, that's fine"), ["Deposit"])

    def test_answer_to_a_doubt_goes_to_the_model_and_is_asked_once(self):
        self._doubtful()
        sent = self._send("yes but the wafer is glass")
        self.assertIn("deposit 50 nm gold", sent)
        self.assertTrue(sent.endswith("the wafer is glass"))
        self.assertIn("What is 525 µm for?", self._doubtful(sent))
        self.assertIsNotNone(self.window._assistant_pending_plan)

    def test_full_sentence_answer_keeps_the_open_request(self):
        self._finish("spin 2 µm photoresist, then deposit chrome and gold", status="needs_clarification",
                     missing=["How thick should the Gold layer be?"], commands=[])
        self.assertIn("spin 2 µm", self._send("deposit 20 nm chrome and 100 nm gold"))

    def test_question_names_the_layer(self):
        gold = {"operation": "Deposit", "material": "Gold", "thickness": "unknown"}
        chrome = {"operation": "Deposit", "material": "Chromium", "thickness": "unknown"}
        missing = self._plan("deposit chrome and gold", chrome, gold)["missing"]
        self.assertEqual(len(missing), 2)
        self.assertIn("Chromium", missing[0])
        self.assertIn("Gold", missing[1])

    def test_lift_off_message_reaches_the_model_clearly(self):
        self.assertEqual(self._send("no lift off operation"), "lift off the photoresist")
        for text in ("don't lift off", "lift off, then deposit 20 nm gold"):
            self.assertEqual(self._send(text), text)

    def test_applying_a_covered_strip_asks_and_keeps_the_later_steps(self):
        gold = _operation("Deposit", "Gold", thickness_um=0.1)
        titanium = _operation("Deposit", "Titanium", thickness_um=0.05)
        self.window._run_assistant_command_sequence([*self._covered_by(gold), titanium])
        self.assertIn("Did you mean lift-off?", self.window._last_assistant_response())
        self.assertEqual(self._reply("make a lift off then"), ["Lift-off", "Deposit"])
        self.window._run_assistant_command_sequence(self.window._assistant_pending_plan["commands"])
        width = self.window.xsec.grid.shape[1]
        self.assertAlmostEqual(self._columns_with("Gold") / width, 0.3, places=2)
        self.assertEqual(self._columns_with("Titanium"), width)

    def test_model_strip_becomes_the_requested_lift_off(self):
        self.window._execute_assistant_command(_operation("Spincoating", "Photoresist", thickness_um=1.0))
        planner = self.window._assistant_planner()
        context = self.window._build_assistant_context()
        raw = '{"steps": ["x"], "commands": [{"action": "operation", "operation": "Strip material", "material": "Photoresist"}]}'
        with patch.object(planner, "_generate_command_json_with_model", return_value=raw):
            for text, expected in (("do the lift off", "Lift-off"), ("strip the resist", "Strip material"),
                                   ("skip the lift off", "Strip material")):
                with self.subTest(text):
                    commands = planner.generate_command_plan(text, context)["commands"]
                    self.assertEqual(commands[-1]["operation"], expected)

    def test_lift_off_uses_the_resist_on_the_wafer(self):
        cases = {
            "specific resist": ("PR_SU-8 Photoresist", False),
            "baked resist": ("Photoresist", True),
        }
        for name, (resist, bake) in cases.items():
            with self.subTest(name):
                self.window = MainWindow()
                self.addCleanup(self.window.deleteLater)
                steps = [_operation("Spincoating", resist, thickness_um=1.0)]
                if bake:
                    steps.append(_operation("Bake/Annealing", resist, temperature_c=110, time_s=60))
                steps += [
                    _lithography(),
                    _operation("Deposit", "Gold", thickness_um=0.1),
                    _operation("Lift-off", "Photoresist"),
                ]
                for step in steps:
                    ok, message = self.window._execute_assistant_command(step)
                    self.assertTrue(ok, message)
                width = self.window.xsec.grid.shape[1]
                self.assertAlmostEqual(self._columns_with("Gold") / width, 0.3, places=2)
                resists = [
                    index for index, material in enumerate(self.window.material_names)
                    if self.window.is_photoresist_name(material)
                ]
                self.assertFalse(np.isin(self.window.xsec.grid, resists).any())


if __name__ == "__main__":
    unittest.main()
