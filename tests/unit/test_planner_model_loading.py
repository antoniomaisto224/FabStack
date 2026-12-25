"""Loading, prompting, and number checks for the local assistant model."""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fabstack.assistant.planner import LocalStepPlanner
from fabstack.assistant.prompts import COMMAND_SYSTEM_PROMPT, SYSTEM_PROMPT
from fabstack.resource_paths import model_file_path


class _FakeLlama:
    calls = []
    fail_on_gpu = None

    def __init__(self, **kwargs):
        type(self).calls.append(kwargs)
        self.on_gpu = kwargs.get("n_gpu_layers", 0) != 0
        self.closed = False
        if self.on_gpu and self.fail_on_gpu == "load":
            raise ValueError("no GPU memory")

    def token_bos(self):
        return 1

    def eval(self, tokens):
        if self.on_gpu and self.fail_on_gpu == "decode":
            raise RuntimeError("llama_decode returned -3")

    def reset(self):
        pass

    def close(self):
        self.closed = True


class PlannerModelLoadingTests(unittest.TestCase):
    def _load(self, *, fail_on_gpu=None, env=None):
        class Llama(_FakeLlama):
            calls = []

        Llama.fail_on_gpu = fail_on_gpu
        with patch.dict(os.environ, env or {}), patch.dict(
            sys.modules, {"llama_cpp": SimpleNamespace(Llama=Llama)}
        ):
            for name in ("QT_QPA_PLATFORM", "GGML_METAL_DEVICES"):
                if name not in (env or {}):
                    os.environ.pop(name, None)
            model = LocalStepPlanner(model_path=__file__)._load_model()
            metal_devices = os.environ.get("GGML_METAL_DEVICES")
        return model, Llama.calls, metal_devices

    def test_desktop_session_offloads_every_layer(self):
        model, calls, metal_devices = self._load()
        self.assertTrue(model.on_gpu)
        self.assertEqual([call["n_gpu_layers"] for call in calls], [-1])
        self.assertIsNone(metal_devices)

    def test_gpu_failures_fall_back_to_cpu(self):
        for stage in ("load", "decode"):
            with self.subTest(stage=stage), self.assertLogs(
                "fabstack.assistant.planner", "WARNING"
            ):
                model, calls, _ = self._load(fail_on_gpu=stage)
                self.assertFalse(model.on_gpu)
                self.assertEqual([call["n_gpu_layers"] for call in calls], [-1, 0])

    def test_headless_session_stays_on_cpu(self):
        model, calls, metal_devices = self._load(env={"QT_QPA_PLATFORM": "offscreen"})
        self.assertFalse(model.on_gpu)
        self.assertEqual(len(calls), 1)
        self.assertEqual(metal_devices, "-1")

    def test_existing_metal_setting_is_respected(self):
        _, _, metal_devices = self._load(env={"GGML_METAL_DEVICES": "-1"})
        self.assertEqual(metal_devices, "-1")


class _FakeChatModel:
    def __init__(self, reply):
        self.reply = reply
        self.messages = None

    def create_chat_completion(self, *, messages, **_kwargs):
        self.messages = messages
        return {"choices": [{"message": {"content": self.reply}}]}


class PlannerPromptTests(unittest.TestCase):
    REQUEST = "Deposit 0.1 µm gold, then spincoat 1 µm photoresist"
    CONTEXT = {
        "active_materials": ["Silicon"],
        "library_materials": ["Gold", "Photoresist"],
        "photoresist_materials": ["Photoresist"],
    }

    def _planner(self, reply=""):
        planner = LocalStepPlanner(model_path=__file__)
        planner._model = _FakeChatModel(reply)
        return planner

    def test_instructions_are_sent_without_a_system_role(self):
        planner = self._planner()
        for generate, instructions in (
            (planner._generate_command_json_with_model, COMMAND_SYSTEM_PROMPT),
            (planner._generate_with_model, SYSTEM_PROMPT),
        ):
            generate(self.REQUEST, self.CONTEXT)
            messages = planner._model.messages
            self.assertEqual([m["role"] for m in messages], ["user"])
            self.assertTrue(messages[0]["content"].startswith(instructions.strip()))
            self.assertTrue(messages[0]["content"].endswith(self.REQUEST))

    def test_model_unit_error_is_not_used(self):
        reply = json.dumps({
            "status": "ready",
            "commands": [
                {"action": "operation", "operation": "Deposit",
                 "material": "Gold", "thickness_um": 0.1},
                {"action": "operation", "operation": "Spincoating",
                 "material": "Photoresist", "thickness_um": 1000.0},
            ],
        })
        plan = self._planner(reply).generate_command_plan(self.REQUEST, self.CONTEXT)
        self.assertEqual(plan["status"], "ready")
        self.assertEqual(
            [c["thickness_um"] for c in plan["commands"] if c["action"] == "operation"],
            [0.1, 1.0],
        )

    def _model_only(self, reply):
        planner = LocalStepPlanner(model_path=__file__, use_builtin_planner=False)
        planner._model = _FakeChatModel(reply)
        with patch.object(
            planner, "_fallback_command_plan", side_effect=AssertionError("built-in planner used")
        ):
            return planner.generate_command_plan(self.REQUEST, self.CONTEXT)

    def test_model_only_keeps_and_flags_a_wrong_number(self):
        plan = self._model_only(json.dumps({"commands": [
            {"action": "operation", "operation": "Deposit",
             "material": "Gold", "thickness_um": 0.1},
            {"action": "operation", "operation": "Spincoating",
             "material": "Photoresist", "thickness_um": 1000.0},
        ]}))
        self.assertEqual(plan["status"], "ready")
        self.assertEqual(plan["commands"][-1]["thickness_um"], 1000.0)
        self.assertEqual(plan["doubts"], [
            "Spin coat Photoresist: I planned 1000 µm, but you wrote 1 µm. Which one is right?",
        ])

    def test_model_only_reports_failures_instead_of_hiding_them(self):
        for reply in ("Sure! First, deposit the gold.", '{"commands": []}'):
            with self.subTest(reply=reply):
                plan = self._model_only(reply)
                self.assertEqual(plan["status"], "model_error")
                self.assertEqual(plan["commands"], [])

    def test_preload_shares_its_text_with_the_first_request(self):
        planner = self._planner("{}")
        planner.preload(self.CONTEXT)
        preloaded = planner._model.messages[0]["content"]
        planner._generate_command_json_with_model(self.REQUEST, self.CONTEXT)
        self.assertTrue(planner._model.messages[0]["content"].startswith(preloaded))

    def test_shutdown_stops_a_running_model_between_batches(self):
        planner = self._planner()
        seen = []
        model = SimpleNamespace(eval=lambda tokens: (seen.append(len(tokens)), planner._closing.set()))
        planner._make_interruptible(model, 2)
        with self.assertRaisesRegex(RuntimeError, "closing"):
            model.eval([1, 2, 3, 4])
        self.assertEqual(seen, [2])

    def test_app_converts_the_units_the_model_copied(self):
        for text, expected in (
            ("50 nm", 0.05), ("1 µm", 1.0), ("1 \u03bcm", 1.0), ("2 um", 2.0),
            ("0.02 mm", 20.0), ("0,15 µm", 0.15), ("unknown", None), ("5", None),
        ):
            with self.subTest(text=text):
                value = LocalStepPlanner._command_measure_um({"thickness": text}, "thickness")
                if expected is None:
                    self.assertIsNone(value)
                else:
                    self.assertAlmostEqual(value, expected, places=12)

    def test_unknown_value_becomes_a_question(self):
        plan = self._model_only(json.dumps({"steps": ["Deposit gold"], "commands": [
            {"action": "operation", "operation": "Deposit",
             "material": "Gold", "thickness": "unknown"},
        ]}))
        self.assertEqual(plan["status"], "needs_clarification")
        self.assertIn("How thick should the Gold layer be?", plan["missing"][0])

    def test_dropped_step_is_flagged(self):
        plan = self._model_only(json.dumps({
            "steps": ["Deposit 0.1 µm gold", "spincoat 1 µm photoresist"],
            "commands": [{"action": "operation", "operation": "Deposit",
                          "material": "Gold", "thickness": "0.1 µm"}],
        }))
        self.assertEqual(plan["status"], "ready")
        self.assertIn("Which one is missing?", plan["doubts"][0])

    def test_app_places_the_window_the_model_copied(self):
        for text, expected in (
            ("central window of 0.2", [(0.4, 0.6)]),
            ("0.2 to 0.4", [(0.2, 0.4)]),
            ("window centered at 0.3 with width 0.2", [(0.2, 0.4)]),
            ("windows 0.1-0.3 and 0.6-0.8", [(0.1, 0.3), (0.6, 0.8)]),
            ("unknown", []),
        ):
            with self.subTest(text=text):
                windows = LocalStepPlanner._command_windows({"window": text})
                self.assertEqual(len(windows), len(expected))
                for got, want in zip(windows, expected):
                    self.assertAlmostEqual(got[0], want[0], places=9)
                    self.assertAlmostEqual(got[1], want[1], places=9)

    def test_window_that_was_not_requested_is_flagged(self):
        plan = self._model_only(json.dumps({"steps": ["litho"], "commands": [
            {"action": "operation", "operation": "Lithography", "material": "Photoresist",
             "windowing_mode": "auto", "window": "central window of 0.7"},
        ]}))
        self.assertEqual(plan["status"], "ready")
        self.assertIn("0.7", plan["doubts"][0])

    def test_calculator_calls_are_worked_out_by_the_app(self):
        for text, expected in (
            ("calc: 0.6 µm / 2", 0.3), ("calc: 5 µm - 1 µm", 4.0),
            ("calc: 5 µm - 200 nm - 0,3 µm", 4.5), ("calc: 1 µm + 500 nm * 2", 2.0),
            ("calc: 1 µm / 0", None), ("calc: 5 - 1 µm", None), ("calc: open('x')", None),
        ):
            with self.subTest(text=text):
                value = LocalStepPlanner._command_measure_um({"depth": text}, "depth")
                if expected is None:
                    self.assertIsNone(value)
                else:
                    self.assertAlmostEqual(value, expected, places=9)

    def test_calculated_value_is_shown_to_the_user(self):
        plan = self._model_only(json.dumps({"steps": ["etch half the gold"], "commands": [
            {"action": "operation", "operation": "Etch", "material": "Gold",
             "depth": "calc: 0.1 µm / 2", "etch_mode": "anisotropic"},
        ]}))
        self.assertAlmostEqual(plan["commands"][-1]["depth_um"], 0.05)
        self.assertIn("I calculated 0.05 µm as 0.1 µm / 2", plan["notes"][0])

    def test_lift_off_turned_into_a_strip_is_flagged(self):
        for operation, flagged in (("Strip material", True), ("Lift-off", False)):
            with self.subTest(operation=operation):
                plan = self._model_only(json.dumps({
                    "steps": ["lift off the photoresist"],
                    "commands": [{"action": "operation", "operation": operation,
                                  "material": "Photoresist"}],
                }))
                self.assertEqual(any("lift-off" in doubt for doubt in plan["doubts"]), flagged)

    def test_value_from_an_answer_is_not_flagged(self):
        request = "Deposit gold\nQuestion about these steps: What thickness?\nAnswer: 50 nm"
        for text, flagged in (("50 nm", False), ("70 nm", True)):
            with self.subTest(text=text):
                planner = LocalStepPlanner(model_path=__file__, use_builtin_planner=False)
                planner._model = _FakeChatModel(json.dumps({"steps": ["Deposit gold"], "commands": [
                    {"action": "operation", "operation": "Deposit",
                     "material": "Gold", "thickness": text},
                ]}))
                plan = planner.generate_command_plan(request, self.CONTEXT)
                self.assertEqual(bool(plan["doubts"]), flagged)

    def test_app_adds_the_materials_a_plan_needs(self):
        plan = self._model_only(json.dumps({"steps": ["Deposit gold"], "commands": [
            {"action": "operation", "operation": "Deposit",
             "material": "Gold", "thickness": "0.1 µm"},
        ]}))
        self.assertEqual(plan["commands"][0], {"action": "add_material", "material": "Gold"})

    def test_manual_lithography_needs_no_window(self):
        plan = self._model_only(json.dumps({"steps": ["litho, windows manually"], "commands": [
            {"action": "operation", "operation": "Lithography", "material": "Photoresist",
             "windowing_mode": "manual", "window": "", "invert_lithography": False},
        ]}))
        self.assertEqual(plan["status"], "ready")
        self.assertEqual(plan["commands"][-1]["windowing_mode"], "manual")



class ModelLocationTests(unittest.TestCase):
    def test_model_is_found_beside_the_program_or_in_the_data_folder(self):
        with tempfile.TemporaryDirectory() as program, tempfile.TemporaryDirectory() as data:
            with patch("fabstack.resource_paths.resource_path", lambda name: os.path.join(program, name)):
                self.assertEqual(model_file_path("m.gguf", data), os.path.join(program, "m.gguf"))
                open(os.path.join(data, "m.gguf"), "w").close()
                self.assertEqual(model_file_path("m.gguf", data), os.path.join(data, "m.gguf"))
                open(os.path.join(program, "m.gguf"), "w").close()
                self.assertEqual(model_file_path("m.gguf", data), os.path.join(program, "m.gguf"))


if __name__ == "__main__":
    unittest.main()
