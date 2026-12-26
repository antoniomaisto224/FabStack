"""Local LLM chat integration for process-step planning."""

import html
import importlib.util
import logging
import os
import re

import numpy as np
from PyQt5.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
)

from fabstack.assistant.planner import (
    ALLOWED_OPERATIONS,
    LocalStepPlanner,
    _canonical_material,
    _coerce_bool,
)
from fabstack.materials.colors import natural_color
from fabstack.terminology import operation_label

LOGGER = logging.getLogger(__name__)

# With the local model installed, every plan is the model's own. Without it, the
# built-in planner is used. FABSTACK_BUILTIN_PLANNER=1 always uses the built-in
# planner together with the model; 0 never uses it.
BUILTIN_PLANNER_SETTING = os.environ.get("FABSTACK_BUILTIN_PLANNER", "auto")

ASSISTANT_WELCOME_MESSAGE = (
    "Hi, I’m Fabrix. Describe the fabrication process in order, including each "
    "material, dimension, and unit. I’ll prepare the steps for your review before applying them."
)
ASSISTANT_REWRITE_INSTRUCTIONS_MESSAGE = (
    "Answer only these points. I’ll keep the rest of your request."
)
ASSISTANT_PROMPTING_RULES_HTML = """
<div style="font-weight: 700; margin-bottom: 8px;">Process prompt checklist</div>
<ol style="margin: 0; padding-left: 18px;">
  <li>List the steps in order.</li>
  <li>Use one consistent name for each material.</li>
  <li>Include dimensions and units, such as 100 µm, 25 °C, or 60 s.</li>
  <li>Name the material being etched.</li>
  <li>For lithography, describe the windows and whether the resist tone is inverted.
  For more complex patterns, write “define the windows manually”. Fabrix will pause so you can add them yourself.</li>
</ol>
"""


class AssistantPromptEdit(QPlainTextEdit):
    sendRequested = pyqtSignal()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if event.modifiers() & Qt.ShiftModifier:
                super().keyPressEvent(event)
                return
            self.sendRequested.emit()
            return
        super().keyPressEvent(event)


class PlannerWorker(QObject):
    finished = pyqtSignal(object, str, str)

    def __init__(self, planner, prompt, context):
        super().__init__()
        self.planner = planner
        self.prompt = prompt
        self.context = context

    def run(self):
        error = ""
        response = {}
        try:
            response = self.planner.generate_command_plan(self.prompt, self.context)
        except Exception:
            LOGGER.exception("Fabrix process-plan generation failed")
            error = "generation_failed"
        self.finished.emit(response, error, self.planner.status_text())


class PreloadWorker(QObject):
    finished = pyqtSignal(str)

    def __init__(self, planner, context):
        super().__init__()
        self.planner = planner
        self.context = context

    def run(self):
        error = ""
        try:
            self.planner.preload(self.context)
        except Exception as exc:
            LOGGER.exception("AI model preload failed")
            error = str(exc) or "unknown error"
        self.finished.emit(error)


class LlmAssistantMixin:
    def _init_process_assistant_state(self):
        self.llm_chat_messages = []
        self.llm_chat_dialog = None
        self.llm_step_planner = None
        self._assistant_thread = None
        self._assistant_worker = None
        self._assistant_preload_thread = None
        self._assistant_preload_worker = None
        self._assistant_preload_status = ""
        # What is still unanswered or unapplied: {"request": ..., "question": ...}
        self._assistant_open_request = None
        self._assistant_sent_request = ""
        self._assistant_pending_plan = None
        self._assistant_manual_lithography_pause = None

    def _assistant_chat_for_save(self):
        cleaned = []
        for msg in getattr(self, "llm_chat_messages", []):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip()
            content = str(msg.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                cleaned.append({"role": role, "content": content})
        return cleaned

    def _set_assistant_chat_messages(self, messages):
        cleaned = []
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "")).strip()
                content = str(msg.get("content", "")).strip()
                if role in {"user", "assistant"} and content:
                    cleaned.append({"role": role, "content": content})
        self.llm_chat_messages = cleaned
        self._assistant_open_request = None
        self._assistant_sent_request = ""
        self._assistant_pending_plan = None
        self._refresh_assistant_dialog()

    def _assistant_planner(self):
        if self.llm_step_planner is None:
            planner = LocalStepPlanner()
            # Without the optional model, the built-in planner does the work.
            has_model = planner.model_exists() and importlib.util.find_spec("llama_cpp") is not None
            planner.use_builtin_planner = (
                BUILTIN_PLANNER_SETTING == "1" if BUILTIN_PLANNER_SETTING in {"0", "1"} else not has_model
            )
            self.llm_step_planner = planner
            if not has_model:
                self._assistant_preload_status = "Built-in planner (AI model not installed)"
            QApplication.instance().aboutToQuit.connect(self._shutdown_assistant)
        return self.llm_step_planner

    def _assistant_idle_status(self):
        return self._assistant_preload_status or self._assistant_planner().status_text()

    def _start_assistant_preload(self):
        """Load the model and its instructions once, without blocking the window."""
        self._assistant_planner()
        if self._assistant_preload_thread is not None or self._assistant_preload_status:
            return
        self._assistant_preload_status = "Loading AI model…"
        thread = QThread(self)
        worker = PreloadWorker(self._assistant_planner(), self._build_assistant_context())
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._assistant_preload_finished)
        worker.finished.connect(thread.quit)
        self._assistant_preload_thread = thread
        self._assistant_preload_worker = worker
        thread.start()

    def _assistant_preload_finished(self, error: str):
        self._assistant_preload_status = "AI model not available" if error else ""
        if self._assistant_thread is None:
            self._refresh_assistant_dialog()

    def _shutdown_assistant(self):
        """Stop the model before Qt destroys the threads that use it."""
        self.llm_step_planner.shutdown()
        for thread in (self._assistant_preload_thread, self._assistant_thread):
            if thread is not None:
                thread.quit()
                thread.wait(10000)

    def open_process_assistant_chat(self):
        if self.llm_chat_dialog is None:
            self._build_process_assistant_dialog()
        self._start_assistant_preload()
        self._refresh_assistant_dialog()
        self.llm_chat_dialog.show()
        self.llm_chat_dialog.raise_()
        self.llm_chat_dialog.activateWindow()
        self.assistant_prompt_edit.setFocus()

    def _build_process_assistant_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Fabrix process assistant")
        dlg.setModal(False)
        dlg.resize(760, 660)
        dlg.setMinimumSize(620, 500)
        self.llm_chat_dialog = dlg

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header_row = QHBoxLayout()
        self.assistant_title_label = QLabel("Fabrix process assistant")
        self.assistant_title_label.setObjectName("assistantTitleLabel")
        header_row.addWidget(self.assistant_title_label, 1)

        self.assistant_status_label = QLabel(self._assistant_planner().status_text())
        self.assistant_status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header_row.addWidget(self.assistant_status_label, 0)
        layout.addLayout(header_row)

        self.assistant_transcript = QTextEdit(dlg)
        self.assistant_transcript.setReadOnly(True)
        self.assistant_transcript.setAcceptRichText(True)
        self.assistant_transcript.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.assistant_rules_panel = QTextEdit(dlg)
        self.assistant_rules_panel.setReadOnly(True)
        self.assistant_rules_panel.setAcceptRichText(True)
        self.assistant_rules_panel.setHtml(ASSISTANT_PROMPTING_RULES_HTML)
        self.assistant_rules_panel.setFixedWidth(280)
        self.assistant_rules_panel.setFocusPolicy(Qt.NoFocus)
        self.assistant_rules_panel.setToolTip("Details needed to build an accurate process plan.")
        self.assistant_rules_panel.setStyleSheet(
            "QTextEdit {"
            " border: 1px solid palette(mid);"
            " border-radius: 8px;"
            " padding: 8px;"
            " background-color: palette(alternate-base);"
            "}"
        )

        body_row = QHBoxLayout()
        body_row.setSpacing(8)
        body_row.addWidget(self.assistant_transcript, 1)
        body_row.addWidget(self.assistant_rules_panel, 0)
        layout.addLayout(body_row, 1)

        self.assistant_prompt_edit = AssistantPromptEdit(dlg)
        self.assistant_prompt_edit.setPlaceholderText(
            "Describe the process in order, with materials, dimensions, and units"
        )
        self.assistant_prompt_edit.setFixedHeight(88)
        self.assistant_prompt_edit.sendRequested.connect(self._send_assistant_prompt)
        layout.addWidget(self.assistant_prompt_edit, 0)

        buttons_row = QHBoxLayout()
        self.assistant_send_button = QPushButton("Create plan")
        self.assistant_regen_button = QPushButton("Regenerate plan")
        self.assistant_run_button = QPushButton("Apply plan")
        self.assistant_copy_button = QPushButton("Copy response")
        self.assistant_delete_button = QPushButton("Clear chat")
        buttons_row.addWidget(self.assistant_send_button)
        buttons_row.addWidget(self.assistant_regen_button)
        buttons_row.addWidget(self.assistant_run_button)
        buttons_row.addWidget(self.assistant_copy_button)
        buttons_row.addStretch(1)
        buttons_row.addWidget(self.assistant_delete_button)
        layout.addLayout(buttons_row)

        self.assistant_send_button.clicked.connect(self._send_assistant_prompt)
        self.assistant_regen_button.clicked.connect(self._regenerate_last_assistant_response)
        self.assistant_run_button.clicked.connect(self._apply_assistant_pending_plan)
        self.assistant_copy_button.clicked.connect(self._copy_last_assistant_plan)
        self.assistant_delete_button.clicked.connect(self._delete_assistant_chat)

        close_box = QDialogButtonBox(QDialogButtonBox.Close)
        close_box.rejected.connect(dlg.close)
        layout.addWidget(close_box)

    def _refresh_assistant_dialog(self):
        if self.llm_chat_dialog is None:
            return

        tab_name = self._assistant_current_tab_name()
        self.llm_chat_dialog.setWindowTitle(f"Fabrix — {tab_name}")
        self.assistant_title_label.setText(f"Fabrix — {tab_name}")
        if self._assistant_is_paused_for_manual_lithography():
            status_text = "Waiting for lithography windows"
        elif self._assistant_plan_is_runnable(getattr(self, "_assistant_pending_plan", None)):
            status_text = "Plan ready"
        else:
            status_text = self._assistant_idle_status()
        self.assistant_status_label.setText(status_text)
        self._render_assistant_transcript()
        self._sync_assistant_buttons()

    def _assistant_current_tab_name(self):
        if hasattr(self, "project_tabs"):
            idx = self.project_tabs.currentIndex()
            if idx >= 0:
                txt = str(self.project_tabs.tabText(idx) or "").strip()
                if txt:
                    return txt
        return "current process"

    def _render_assistant_transcript(self):
        if not hasattr(self, "assistant_transcript"):
            return

        messages = getattr(self, "llm_chat_messages", [])
        blocks = [self._assistant_message_html("assistant", ASSISTANT_WELCOME_MESSAGE)]
        for msg in messages:
            blocks.append(self._assistant_message_html(msg.get("role"), msg.get("content", "")))
        self.assistant_transcript.setHtml("".join(blocks))
        self.assistant_transcript.moveCursor(QTextCursor.End)

    def _assistant_message_html(self, role, content):
        label = "You" if role == "user" else "Fabrix"
        text = html.escape(str(content or "")).replace("\n", "<br>")
        return (
            "<div style='margin: 0 0 10px 0;'>"
            f"<div style='font-weight: 700;'>{label}</div>"
            f"<div style='white-space: normal;'>{text}</div>"
            "</div>"
        )

    def _sync_assistant_buttons(self):
        busy = self._assistant_thread is not None and self._assistant_thread.isRunning()
        paused = self._assistant_is_paused_for_manual_lithography()
        has_last_user = self._last_user_prompt() != ""
        has_last_assistant = self._last_assistant_response() != ""
        can_run = self._assistant_plan_is_runnable(getattr(self, "_assistant_pending_plan", None)) or paused
        if hasattr(self, "assistant_send_button"):
            self.assistant_send_button.setEnabled(not busy)
            self.assistant_regen_button.setEnabled((not busy) and has_last_user)
            self.assistant_run_button.setText("Continue" if paused else "Apply plan")
            self.assistant_run_button.setEnabled((not busy) and can_run)
            self.assistant_copy_button.setEnabled(has_last_assistant)
            self.assistant_delete_button.setEnabled((not busy) and bool(getattr(self, "llm_chat_messages", [])))

    def _assistant_mark_dirty(self):
        if bool(getattr(self, "tab_switch_in_progress", False)):
            return
        if hasattr(self, "_snapshot_active_tab_state"):
            self._snapshot_active_tab_state()

    def _assistant_append_message(self, role: str, content: str):
        role = str(role or "").strip()
        content = str(content or "").strip()
        if role not in {"user", "assistant"} or not content:
            return
        self.llm_chat_messages.append({"role": role, "content": content})
        self._render_assistant_transcript()
        self._sync_assistant_buttons()
        self._assistant_mark_dirty()

    def _send_assistant_prompt(self):
        if self._assistant_thread is not None and self._assistant_thread.isRunning():
            return
        prompt = self.assistant_prompt_edit.toPlainText().strip()
        if not prompt:
            return
        self.assistant_prompt_edit.clear()
        self._assistant_append_message("user", prompt)
        if self._assistant_choose_layer(prompt) or self._assistant_keep_planned_steps(prompt):
            return
        choice = self._assistant_lift_off_choice(prompt)
        if choice and self._assistant_apply_lift_off_choice(choice):
            return
        if choice == "Lift-off" and self._assistant_pending_plan and any(
            command.get("operation") == "Lift-off" for command in self._assistant_unapplied_commands()
        ):
            self._assistant_append_message(
                "assistant",
                "The plan already uses the lift-off operation. Apply it, or send the whole request again to change it.",
            )
            return
        if choice == "Lift-off":
            self._assistant_open_request = None
            prompt = "lift off the photoresist"
        self._start_assistant_generation(self._assistant_request_with_answer(prompt))

    def _assistant_choose_layer(self, prompt: str) -> bool:
        """Put the layer from the answer into the waiting plan and keep the rest."""
        open_request = self._assistant_open_request or {}
        commands = [dict(command) for command in open_request.get("commands", [])]
        waiting = [command for command in commands if command.get("layer_choices")]
        if not waiting:
            return False
        layer = self._assistant_planner().layer_from_answer(
            prompt, waiting[0]["layer_choices"], self._build_assistant_context()
        )
        if not layer:
            return False
        waiting[0]["material"] = layer
        del waiting[0]["layer_choices"]
        used = {command.get("material") for command in commands if command.get("action") != "add_material"}
        commands = [
            command for command in commands
            if command.get("action") != "add_material" or command.get("material") in used
        ]
        left = open_request["missing"][1:]
        self._assistant_sent_request = open_request["request"]
        self._assistant_open_request = None
        self._assistant_generation_finished({
            "status": "needs_clarification" if left else "ready",
            "missing": left,
            "commands": commands,
            "notes": open_request.get("notes", []),
            "doubts": open_request.get("doubts", []),
        }, "", "")
        return True

    def _assistant_keep_planned_steps(self, prompt: str) -> bool:
        """Show the plan as it is when the user accepts it despite a question."""
        open_request = self._assistant_open_request or {}
        doubts = open_request.get("doubts")
        agrees = r"yes|yeah|yep|ok|okay|sure|correct|right|fine|good|keep|apply|continue|go ahead"
        filler = r"it|it's|that|that's|this|the|plan|is|as|all|please|thanks|already"
        if not doubts or open_request.get("lift_off_question") or not re.fullmatch(
            rf"\W*(?:{agrees})(?:\W+(?:{agrees}|{filler}))*\W*", prompt.lower().replace("’", "'")
        ):
            return False
        self._assistant_sent_request = open_request["request"]
        self._assistant_open_request = None
        self._assistant_generation_finished({
            "status": "ready",
            "missing": [],
            "commands": open_request["commands"],
            "notes": open_request["notes"],
        }, "", "")
        return True

    def _assistant_lift_off_choice(self, prompt: str) -> str:
        """Read a message that is only about lift-off or strip.

        Returns the operation the user means, or "" when the message says
        anything else and the model has to read it.
        """
        if self._assistant_planner().use_builtin_planner:
            return ""
        text = prompt.lower().replace("’", "'")
        asked = bool((self._assistant_open_request or {}).get("lift_off_question"))
        if asked and re.fullmatch(r"\W*(yes|yeah|yep|ok|okay|sure|correct|right)\b[\w\s]{0,12}\W*", text):
            return "Lift-off"
        if asked and re.fullmatch(r"\W*(no|nope)\W*", text):
            return "Strip material"
        if re.search(r"\d+\s*(nm|um|µm|μm|mm)\b", text) or re.search(
            r"\b(deposit|evaporat|sputter|grow|spin|coat|etch|litho|pattern|bake|anneal|bond|flip|clean)", text
        ):
            return ""
        lift_off = r"lift(?:ed|ing)?[-\s]?off"
        strip = r"strip\w*"
        rejected = r"\b(?:not|don't|do not|without|skip|instead of|rather than)\s+(?:(?:a|the|do|want|mean)\s+)*"
        rejects_lift_off = re.search(rejected + lift_off, text)
        text = re.sub(rejected + f"(?:{lift_off}|{strip})", "", text)
        wants_lift_off = re.search(rf"\b{lift_off}\b", text)
        wants_strip = re.search(rf"\b{strip}", text)
        if wants_lift_off and not wants_strip:
            return "Lift-off"
        if asked and not wants_lift_off and (wants_strip or rejects_lift_off):
            return "Strip material"
        return ""

    def _assistant_unapplied_commands(self):
        source = self._assistant_pending_plan or self._assistant_open_request or {}
        return [command for command in source.get("commands", []) if isinstance(command, dict)]

    def _assistant_apply_lift_off_choice(self, choice: str) -> bool:
        """Use the choice in the plan that is waiting, without asking the model."""
        commands = [dict(command) for command in self._assistant_unapplied_commands()]
        strips = [command for command in commands if self._assistant_is_resist_strip(command)]
        if not strips:
            return False
        covered = self._assistant_covered_strip(commands)
        target = covered[0] if covered else strips[-1]
        if choice == "Lift-off":
            target["operation"] = "Lift-off"
            target.pop("method", None)
        else:
            target["strip_confirmed"] = True
        source = self._assistant_pending_plan or self._assistant_open_request or {}
        notes = list(source.get("notes", []))
        doubts = list(source.get("doubts", []))
        if self._assistant_open_request:
            self._assistant_sent_request = self._assistant_open_request["request"]
        self._assistant_open_request = None
        self._assistant_generation_finished(
            {"status": "ready", "missing": [], "commands": commands, "notes": notes, "doubts": doubts}, "", ""
        )
        return True

    def _assistant_is_resist_strip(self, command) -> bool:
        return command.get("operation") == "Strip material" and self.is_photoresist_name(
            command.get("material", "")
        )

    def _assistant_covered_strip(self, commands):
        """Find the first resist strip with any other layer above the resist.

        Returns (command, layers above the resist), or None. Follows the plan
        from the layers now on the wafer. Etched layers count as removed; the
        wafer is checked again just before the strip is applied.
        """
        grid = self.xsec.grid
        tops = []
        for index, name in enumerate(self.material_names):
            rows = np.where((grid == index).any(axis=1))[0]
            if str(name) != "Void" and rows.size:
                tops.append((int(rows[0]), str(name)))
        stack = [name for _row, name in sorted(tops, reverse=True)]

        def topmost(material):
            if material in stack:
                return len(stack) - 1 - stack[::-1].index(material)
            if not self.is_photoresist_name(material):
                return None
            resists = [i for i, name in enumerate(stack) if self.is_photoresist_name(name)]
            return resists[-1] if resists else None

        for command in commands:
            operation = command.get("operation")
            material = self._assistant_resolve_material(command.get("material", "")) or ""
            if operation in {"Deposit", "Spincoating", "Bond"}:
                stack.append(material)
            elif operation == "Flip":
                stack.reverse()
            elif operation in {"Etch", "Strip material", "Lift-off"}:
                position = topmost(material)
                if position is None:
                    continue
                above = list(dict.fromkeys(reversed(stack[position + 1:])))
                if above and self._assistant_is_resist_strip(command) and not command.get("strip_confirmed"):
                    return command, above
                if operation == "Lift-off":
                    del stack[position:]
                else:
                    del stack[position]
        return None

    def _assistant_unreachable_etches(self, commands):
        """Return a question for each etch whose layer is fully covered.

        Layers count as open once they are patterned or etched, so a partial
        etch never raises a false question.
        """
        grid = self.xsec.grid
        layers = []
        for index, name in enumerate(self.material_names):
            present = grid == index
            if str(name) != "Void" and present.any():
                top = int(np.where(present.any(axis=1))[0][0])
                layers.append((top, str(name), bool(present.any(axis=0).all())))
        # Bottom to top: [material, covers the whole wafer]
        stack = [[name, full] for _top, name, full in sorted(layers, reverse=True)]
        questions = []
        for command in commands:
            operation = command.get("operation")
            material = self._assistant_resolve_material(command.get("material", "")) or ""
            if command.get("action") == "set_substrate" and stack:
                stack[0][0] = material
            elif operation in {"Deposit", "Spincoating", "Bond"}:
                stack.append([material, True])
            elif operation == "Flip":
                stack.reverse()
            elif operation == "Lithography":
                for layer in stack:
                    if self.is_photoresist_name(layer[0]):
                        layer[1] = False
            elif operation in {"Strip material", "Lift-off"}:
                resist = [i for i, layer in enumerate(stack) if self.is_photoresist_name(layer[0])]
                same = [i for i, layer in enumerate(stack) if layer[0] == material]
                position = (same or resist or [None])[-1]
                if position is not None:
                    del stack[position:None if operation == "Lift-off" else position + 1]
            elif operation == "Etch":
                same = [i for i, layer in enumerate(stack) if layer[0] == material]
                if not same:
                    continue
                covering = [name for name, full in reversed(stack[same[-1] + 1:]) if full]
                if covering:
                    questions.append(
                        f"{covering[0]} still covers the {material} at the etch step, so the etch can’t reach it. "
                        f"Should I etch the {covering[0]} first, and how deep?"
                    )
                stack[same[-1]][1] = same[-1] == 0
        return questions

    @staticmethod
    def _assistant_lift_off_question(layers) -> str:
        names = " and ".join(filter(None, [", ".join(layers[:-1]), layers[-1]]))
        return (
            f"{names} will be on top of the photoresist, and a strip only removes exposed resist. "
            "Did you mean lift-off? It removes the resist and everything on top of it. "
            "Reply “lift-off” or “strip”."
        )

    def _assistant_request_with_answer(self, prompt: str) -> str:
        """Join an answer to the steps it is about, and to nothing else.

        Steps that were already applied are never sent again. Without an open
        question, the message stands on its own.
        """
        open_request = self._assistant_open_request
        self._assistant_open_request = None
        if not open_request or self._assistant_planner().use_builtin_planner:
            return prompt
        if self._assistant_planner().is_new_request(
            prompt, f"{open_request['request']} {open_request['question']}", self._build_assistant_context()
        ):
            return prompt
        return (
            f"{open_request['request']}\n"
            f"Question about these steps: {open_request['question']}\n"
            f"Answer: {prompt}"
        )

    def _start_assistant_generation(self, prompt: str):
        context = self._build_assistant_context()
        planner = self._assistant_planner()
        self._assistant_sent_request = prompt
        self._assistant_open_request = None
        self._assistant_pending_plan = None
        self._assistant_manual_lithography_pause = None
        self.assistant_status_label.setText("Creating process plan…")
        self._sync_assistant_buttons()

        thread = QThread(self)
        worker = PlannerWorker(planner, prompt, context)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._assistant_generation_finished)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._assistant_thread = thread
        self._assistant_worker = worker
        thread.start()

    def _assistant_generation_finished(self, response, error: str, _status: str):
        self._assistant_thread = None
        self._assistant_worker = None
        try:
            if error:
                response_text = (
                    "I couldn’t create the process plan. Review the request and try again."
                )
                self._assistant_pending_plan = None
                status_text = "Plan not created"
            else:
                plan = response if isinstance(response, dict) else {}
                covered = None
                if not self._assistant_planner().use_builtin_planner and self._assistant_plan_is_runnable(plan):
                    covered = self._assistant_covered_strip(plan["commands"])
                if covered:
                    plan = {
                        **plan,
                        "status": "needs_clarification",
                        "missing": [self._assistant_lift_off_question(covered[1])],
                    }
                if not self._assistant_planner().use_builtin_planner and self._assistant_plan_is_runnable(plan):
                    plan = {
                        **plan,
                        "doubts": [*plan.get("doubts", []), *self._assistant_unreachable_etches(plan["commands"])],
                    }
                # Ask about each doubt once. After that it is only a note.
                doubts = [doubt for doubt in plan.get("doubts", []) if doubt not in self._assistant_sent_request]
                asking = bool(doubts) and self._assistant_plan_is_runnable(plan)
                if asking:
                    plan = {**plan, "status": "needs_clarification", "missing": doubts}
                elif not covered:
                    plan = {**plan, "notes": [*plan.get("notes", []), *plan.get("doubts", [])]}
                self._assistant_pending_plan = plan if self._assistant_plan_is_runnable(plan) else None
                if plan.get("status") == "needs_clarification":
                    self._assistant_open_request = {
                        "request": self._assistant_sent_request,
                        "question": " ".join(plan.get("missing", [])),
                        "commands": plan.get("commands", []),
                        "missing": plan.get("missing", []),
                        "doubts": plan.get("doubts", []),
                        "notes": plan.get("notes", []),
                        "lift_off_question": bool(covered),
                    }
                response_text = self._format_assistant_plan_response(plan)
                if asking:
                    planned = "\n".join(
                        f"{idx}. {self._assistant_command_label(command)}"
                        for idx, command in enumerate(plan["commands"], 1)
                    )
                    response_text = (
                        f"This is what I understood:\n{planned}\n\n{response_text}\n"
                        "If the plan is already right, reply “ok”."
                    )
                status_text = (
                    "Plan ready"
                    if self._assistant_pending_plan is not None
                    else "Plan not created"
                    if plan.get("status") == "model_error"
                    else "More details needed"
                )
            self._assistant_append_message("assistant", response_text)
            if hasattr(self, "assistant_status_label"):
                self.assistant_status_label.setText(status_text)
        finally:
            self._sync_assistant_buttons()

    def _last_user_prompt(self):
        for msg in reversed(getattr(self, "llm_chat_messages", [])):
            if msg.get("role") == "user":
                return str(msg.get("content", "")).strip()
        return ""

    def _last_assistant_response(self):
        for msg in reversed(getattr(self, "llm_chat_messages", [])):
            if msg.get("role") == "assistant":
                return str(msg.get("content", "")).strip()
        return ""

    def _regenerate_last_assistant_response(self):
        if self._assistant_thread is not None and self._assistant_thread.isRunning():
            return
        prompt = self._last_user_prompt()
        if not prompt:
            return

        while self.llm_chat_messages and self.llm_chat_messages[-1].get("role") == "assistant":
            self.llm_chat_messages.pop()
        self._assistant_pending_plan = None
        self._assistant_manual_lithography_pause = None
        self._render_assistant_transcript()
        self._assistant_mark_dirty()
        self._start_assistant_generation(self._assistant_sent_request or prompt)

    def _copy_last_assistant_plan(self):
        content = self._last_assistant_response()
        if not content:
            return
        QApplication.clipboard().setText(content)
        self.statusBar().showMessage("Response copied.", 2500)

    def _confirm_assistant_action(
        self,
        title: str,
        text: str,
        action_label: str,
        *,
        destructive: bool = False,
    ) -> bool:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Question)
        dialog.setWindowTitle(title)
        dialog.setText(text)
        role = QMessageBox.DestructiveRole if destructive else QMessageBox.AcceptRole
        action_button = dialog.addButton(action_label, role)
        cancel_button = dialog.addButton(QMessageBox.Cancel)
        dialog.setDefaultButton(cancel_button if destructive else action_button)
        dialog.exec_()
        return dialog.clickedButton() is action_button

    def _delete_assistant_chat(self):
        if not getattr(self, "llm_chat_messages", []):
            return
        if not self._confirm_assistant_action(
            "Clear chat?",
            f"Clear the Fabrix conversation for “{self._assistant_current_tab_name()}”?",
            "Clear chat",
            destructive=True,
        ):
            return
        self.llm_chat_messages = []
        self._assistant_open_request = None
        self._assistant_sent_request = ""
        self._assistant_pending_plan = None
        self._assistant_manual_lithography_pause = None
        self._render_assistant_transcript()
        self._sync_assistant_buttons()
        if hasattr(self, "assistant_status_label"):
            self.assistant_status_label.setText("Ready")
        self._assistant_mark_dirty()

    def _assistant_plan_is_runnable(self, plan):
        return (
            isinstance(plan, dict)
            and plan.get("status") == "ready"
            and isinstance(plan.get("commands"), list)
            and len(plan.get("commands")) > 0
        )

    def _format_assistant_plan_response(self, plan):
        if not isinstance(plan, dict):
            return "I couldn’t create a valid process plan. Review the request and try again."

        if plan.get("status") == "model_error":
            return plan["message"]

        missing = plan.get("missing", [])
        if plan.get("status") != "ready" or missing:
            return self._format_assistant_clarification(missing or ["Provide the missing process details."])

        commands = plan.get("commands", [])
        lines = ["Process plan:"]
        for idx, command in enumerate(commands, 1):
            lines.append(f"{idx}. {self._assistant_command_label(command)}")
        notes = plan.get("notes", [])
        if notes:
            lines.extend(["", "Check before applying:"])
            lines.extend(f"- {note}" for note in notes)
        return "\n".join(lines)

    def _format_assistant_clarification(self, missing):
        items = [str(item).strip() for item in (missing or []) if str(item).strip()]
        if not items:
            items = ["Provide the missing process details."]
        lines = ["Before I continue:"]
        for idx, item in enumerate(items, 1):
            lines.append(f"{idx}. {item}")
        lines.append("")
        lines.append(ASSISTANT_REWRITE_INSTRUCTIONS_MESSAGE)
        return "\n".join(lines)

    def _assistant_command_label(self, command):
        if not isinstance(command, dict):
            return "Invalid step"
        action = command.get("action")
        if action == "add_material":
            return f"Add {command.get('material', '')} to this process"
        if action == "set_substrate":
            label = f"Set substrate: {command.get('material', '')}"
            if "thickness_um" in command:
                label += f" ({float(command['thickness_um']):g} µm)"
            return label
        if action == "operation":
            op = command.get("operation", "")
            display_op = operation_label(op)
            mat = command.get("material", "")
            method = str(command.get("method", "") or "").strip()
            if op == "Flip":
                return "Flip stack"
            if op in {"Deposit", "Spincoating", "Bond"}:
                details = [f"{float(command.get('thickness_um', 0.0)):g} µm"]
                if method:
                    details.append(method)
                if op == "Spincoating" and "temperature_c" in command:
                    details.append(f"{float(command.get('temperature_c', 0.0)):g} rpm")
                return f"{display_op} {mat} — {' · '.join(details)}"
            if op == "Etch":
                details = [
                    command.get("etch_mode", "anisotropic"),
                ]
                if method:
                    details.append(method)
                depth = f"{float(command.get('depth_um', 0.0)):g} µm"
                return f"Etch {mat} by {depth} — {' · '.join(str(x) for x in details if str(x).strip())}"
            if op == "Lithography":
                windows = command.get("windows", [])
                details = []
                if self._assistant_command_is_manual_lithography(command):
                    details.append("manual window selection")
                elif windows:
                    ranges = []
                    for start, end in windows:
                        ranges.append(f"{float(start):g}–{float(end):g}")
                    details.append(f"windows {', '.join(ranges)}")
                if method:
                    details.append(method)
                if bool(_coerce_bool(command.get("invert_lithography"))):
                    details.append("inverted")
                suffix = f" — {' · '.join(details)}" if details else ""
                return f"Lithography {mat}{suffix}"
            details = [method] if method else []
            if op == "Bake/Annealing":
                if "temperature_c" in command:
                    details.append(f"{float(command['temperature_c']):g} °C")
                if "time_s" in command:
                    details.append(f"{float(command['time_s']):g} s")
            suffix = f" — {' · '.join(details)}" if details else ""
            return f"{display_op} {mat}{suffix}".strip()
        return "Unsupported step"

    def _apply_assistant_pending_plan(self):
        if self._assistant_is_paused_for_manual_lithography():
            self._continue_assistant_manual_lithography()
            return

        plan = getattr(self, "_assistant_pending_plan", None)
        if not self._assistant_plan_is_runnable(plan):
            return

        errors = self._validate_assistant_commands(plan.get("commands", []))
        if errors:
            self._assistant_pending_plan = None
            self._assistant_open_request = {
                "request": self._assistant_sent_request,
                "question": " ".join(errors),
                "commands": plan.get("commands", []),
            }
            self._assistant_append_message("assistant", self._format_assistant_clarification(errors))
            if hasattr(self, "assistant_status_label"):
                self.assistant_status_label.setText("Action needed")
            self._sync_assistant_buttons()
            return

        summary = "\n".join(
            f"{idx}. {self._assistant_command_label(command)}"
            for idx, command in enumerate(plan.get("commands", []), 1)
        )
        reply = QMessageBox.question(
            self,
            "Apply process plan?",
            f"Apply these steps to “{self._assistant_current_tab_name()}”?\n\n{summary}",
            QMessageBox.Apply | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        # QMessageBox.Yes remains accepted for non-interactive compatibility
        # with older validation harnesses that mocked the previous dialog.
        if reply not in {QMessageBox.Apply, QMessageBox.Yes}:
            return

        if hasattr(self, "assistant_status_label"):
            self.assistant_status_label.setText("Applying steps…")
        self._run_assistant_command_sequence(plan.get("commands", []))

    def _run_assistant_command_sequence(self, commands, initial_applied=None):
        applied = []
        if initial_applied:
            applied.extend(str(item) for item in initial_applied if str(item).strip())
        warnings = []
        commands = list(commands or [])
        for index, command in enumerate(commands):
            if self._assistant_command_is_manual_lithography(command):
                self._pause_assistant_for_manual_lithography(
                    command,
                    commands[index + 1:],
                    applied,
                )
                return
            covered = None
            if self._assistant_is_resist_strip(command) and not self._assistant_planner().use_builtin_planner:
                covered = self._assistant_covered_strip([command])
            try:
                if covered:
                    ok, message = False, self._assistant_lift_off_question(covered[1])
                else:
                    ok, message = self._execute_assistant_command(command)
            except Exception:
                LOGGER.exception("Fabrix failed while applying a process step")
                ok = False
                message = "A step could not be applied. Review the process plan and try again."
            if ok:
                applied.append(message)
            else:
                warnings.append(message)
                self._assistant_open_request = {
                    "request": ", then ".join(
                        self._assistant_command_label(item)
                        for item in commands[index:]
                        if item.get("action") != "add_material"
                    ),
                    "question": message,
                    "commands": commands[index:],
                    "lift_off_question": bool(covered),
                }
                break

        lines = []
        if applied:
            lines.append("Applied steps:")
            lines.extend(f"{idx}. {msg}" for idx, msg in enumerate(applied, 1))
        if warnings:
            lines.append("")
            lines.append(self._format_assistant_clarification(warnings))

        self._assistant_pending_plan = None
        self._assistant_manual_lithography_pause = None
        self._assistant_append_message("assistant", "\n".join(lines) if lines else "No steps were applied.")
        if hasattr(self, "assistant_status_label"):
            self.assistant_status_label.setText("Action needed" if warnings else "Steps applied")
        self._sync_assistant_buttons()
        self._assistant_mark_dirty()

    def _assistant_command_is_manual_lithography(self, command):
        if not isinstance(command, dict):
            return False
        return (
            command.get("action") == "operation"
            and command.get("operation") == "Lithography"
            and str(command.get("windowing_mode", "") or "").strip().lower() == "manual"
        )

    def _assistant_is_paused_for_manual_lithography(self):
        pause = getattr(self, "_assistant_manual_lithography_pause", None)
        return isinstance(pause, dict) and isinstance(pause.get("command"), dict)

    def _pause_assistant_for_manual_lithography(self, command, remaining_commands, applied):
        ok, message = self._prepare_manual_lithography(command)
        if not ok:
            self._assistant_pending_plan = None
            self._assistant_manual_lithography_pause = None
            lines = []
            if applied:
                lines.append("Applied steps:")
                lines.extend(f"{idx}. {msg}" for idx, msg in enumerate(applied, 1))
                lines.append("")
            lines.append(self._format_assistant_clarification([message]))
            self._assistant_append_message("assistant", "\n".join(lines))
            if hasattr(self, "assistant_status_label"):
                self.assistant_status_label.setText("Action needed")
            self._sync_assistant_buttons()
            self._assistant_mark_dirty()
            return

        self._assistant_pending_plan = None
        self._assistant_manual_lithography_pause = {
            "command": dict(command),
            "remaining_commands": list(remaining_commands or []),
            "applied": list(applied or []),
        }

        lines = []
        if applied:
            lines.append("Applied steps:")
            lines.extend(f"{idx}. {msg}" for idx, msg in enumerate(applied, 1))
            lines.append("")
        lines.append("I paused before lithography.")
        lines.append(f"Add at least one window for {command.get('material', '')}, then choose Continue.")
        self._assistant_append_message("assistant", "\n".join(lines))
        if hasattr(self, "assistant_status_label"):
            self.assistant_status_label.setText("Waiting for lithography windows")
        self._sync_assistant_buttons()
        self._assistant_mark_dirty()

    def _prepare_manual_lithography(self, command):
        material = self._assistant_resolve_material(command.get("material", ""))
        if not material:
            return False, f"The lithography material was not found: {command.get('material', '')}."
        self._assistant_ensure_material(material)

        op_idx = self.op_combo.findText("Lithography", Qt.MatchFixedString)
        if op_idx < 0:
            return False, "Lithography is not available."
        self.op_combo.setCurrentIndex(op_idx)
        self.update_op_controls()

        mat_idx = self._material_combo_index_by_full_name(material)
        if mat_idx < 0:
            self.refresh_operation_material_combo(preferred_name=material)
            mat_idx = self._material_combo_index_by_full_name(material)
        if mat_idx < 0:
            return False, f"FabStack could not select {material}."
        self.material_combo.setCurrentIndex(mat_idx)
        self.update_etchant_options()

        method = str(command.get("method", "") or "").strip()
        if method:
            self._set_etchant_combo_value(method)
        invert_lithography = _coerce_bool(command.get("invert_lithography")) if "invert_lithography" in command else None
        if invert_lithography is None:
            invert_lithography = self._lithography_invert_from_text(method)
        self._set_lithography_invert(bool(invert_lithography) if invert_lithography is not None else False, sync_method=True)

        self.clear_litho_windows(refresh_plot=True)
        self.open_windowing_dialog()
        self.statusBar().showMessage("Add lithography windows, then choose Continue in Fabrix.", 6000)
        return True, "Manual lithography ready."

    def _continue_assistant_manual_lithography(self):
        pause = getattr(self, "_assistant_manual_lithography_pause", None)
        if not isinstance(pause, dict):
            self._sync_assistant_buttons()
            return

        windows = [
            (float(start), float(end))
            for start, end in (getattr(self, "litho_windows", []) or [])
            if float(end) > float(start)
        ]
        if not windows:
            QMessageBox.warning(
                self,
                "Add a lithography window",
                "Add at least one window, then choose Continue.",
            )
            if hasattr(self, "assistant_status_label"):
                self.assistant_status_label.setText("Waiting for lithography windows")
            self._sync_assistant_buttons()
            return

        lithography_command = dict(pause.get("command") or {})
        lithography_command["windows"] = windows
        lithography_command.pop("windowing_mode", None)
        commands = [lithography_command] + list(pause.get("remaining_commands") or [])
        errors = self._validate_assistant_commands(commands)
        if errors:
            self._assistant_append_message("assistant", self._format_assistant_clarification(errors))
            if hasattr(self, "assistant_status_label"):
                self.assistant_status_label.setText("Action needed")
            self._sync_assistant_buttons()
            return

        applied = list(pause.get("applied") or [])
        self._assistant_manual_lithography_pause = None
        self._run_assistant_command_sequence(commands, initial_applied=applied)

    def _validate_assistant_commands(self, commands):
        errors = []
        if not isinstance(commands, list) or not commands:
            return ["The plan has no steps to apply."]
        for command in commands:
            if not isinstance(command, dict):
                errors.append("One planned step is invalid. Regenerate the plan.")
                continue
            action = command.get("action")
            if action == "add_material":
                material = self._assistant_resolve_material(command.get("material", ""))
                if not material:
                    errors.append(f"Material not found: {command.get('material', '')}.")
                continue
            if action == "set_substrate":
                material = self._assistant_resolve_material(command.get("material", ""))
                if not material:
                    errors.append(f"Substrate material not found: {command.get('material', '')}.")
                continue
            if action != "operation":
                errors.append("One planned step is not supported. Regenerate the plan.")
                continue

            op = str(command.get("operation", "")).strip()
            if op not in ALLOWED_OPERATIONS:
                errors.append(f"The plan contains an unsupported operation: {op}.")
                continue
            if op == "Flip":
                continue

            material = self._assistant_resolve_material(command.get("material", ""))
            if not material:
                errors.append(f"Material not found for {operation_label(op)}: {command.get('material', '')}.")
                continue
            if self._is_material_restricted_for_operation(op, material):
                errors.append(f"{material} cannot be used for {operation_label(op)}.")
            if op in {"Deposit", "Spincoating", "Bond"} and float(command.get("thickness_um", 0.0) or 0.0) <= 0.0:
                errors.append(f"Enter a positive thickness for {operation_label(op)}.")
            if op == "Etch" and float(command.get("depth_um", 0.0) or 0.0) <= 0.0:
                errors.append("Enter a positive etch depth.")
            if op in {"Lithography", "Lift-off"} and not self.is_photoresist_name(material):
                errors.append(f"Select a photoresist for {operation_label(op)}.")
            if (
                op == "Lithography"
                and not command.get("windows")
                and not self._assistant_command_is_manual_lithography(command)
            ):
                errors.append("Add at least one lithography window.")
        return errors

    def _execute_assistant_command(self, command):
        action = command.get("action")
        if action == "add_material":
            material = self._assistant_resolve_material(command.get("material", ""))
            if not material:
                return False, f"Material not found: {command.get('material', '')}."
            self._assistant_ensure_material(material)
            return True, f"Added {material} to this process"

        if action == "set_substrate":
            material = self._assistant_resolve_material(command.get("material", ""))
            if not material:
                return False, f"Substrate material not found: {command.get('material', '')}."
            self._assistant_ensure_material(material)
            if hasattr(self, "_begin_substrate_control_update"):
                self._begin_substrate_control_update()
            try:
                idx = self.substrate_combo.findText(material)
                if idx >= 0:
                    self.substrate_combo.setCurrentIndex(idx)
                if "thickness_um" in command:
                    self.substrate_thick_spin.setValue(int(round(float(command["thickness_um"]))))
            finally:
                if hasattr(self, "_end_substrate_control_update"):
                    self._end_substrate_control_update()
            if hasattr(self, "apply_substrate_change_process_wide"):
                if not self.apply_substrate_change_process_wide(warn_on_failure=False, snapshot=True):
                    return (
                        False,
                        "The substrate was not changed because this process flow cannot be rebuilt safely.",
                    )
            else:
                self.reset_wafer()
            return True, self._assistant_command_label(command)

        if action != "operation":
            return False, "One planned step is not supported. Regenerate the plan."

        op = str(command.get("operation", "")).strip()
        if op == "Flip":
            before = len(getattr(self, "history", []))
            self.flip_active_stack_from_top()
            if len(getattr(self, "history", [])) > before:
                return True, "Flip stack"
            return False, "The stack was not flipped. Add or load a stack, then try again."

        if self._assistant_command_is_manual_lithography(command) and not command.get("windows"):
            return False, "Add at least one lithography window before continuing."

        material = self._assistant_resolve_material(command.get("material", ""))
        if not material:
            return False, f"Material not found for {operation_label(op)}: {command.get('material', '')}."
        self._assistant_ensure_material(material)
        material = self._assistant_runtime_material_for_operation(op, material)

        op_idx = self.op_combo.findText(op, Qt.MatchFixedString)
        if op_idx < 0:
            return False, f"{operation_label(op)} is not available."
        self.op_combo.setCurrentIndex(op_idx)
        self.update_op_controls()

        mat_idx = self._material_combo_index_by_full_name(material)
        if mat_idx < 0:
            self.refresh_operation_material_combo(preferred_name=material)
            mat_idx = self._material_combo_index_by_full_name(material)
        if mat_idx < 0:
            return False, f"FabStack could not select {material}."
        self.material_combo.setCurrentIndex(mat_idx)
        self.update_etchant_options()
        self.update_deposit_methods_for_material()

        if op in {"Deposit", "Spincoating", "Bond"}:
            self.thick_spin.setValue(float(command["thickness_um"]))
        if op == "Etch":
            self.depth_spin.setValue(float(command["depth_um"]))
            mode = str(command.get("etch_mode", "anisotropic")).strip().lower()
            self.current_etch_mode = "isotropic" if mode == "isotropic" else "anisotropic"
            if hasattr(self, "isotropic_etch_checkbox"):
                self.isotropic_etch_checkbox.setChecked(self.current_etch_mode == "isotropic")

        if "temperature_c" in command:
            value = max(self.temp_spin.minimum(), min(self.temp_spin.maximum(), float(command["temperature_c"])))
            self.temp_spin.setValue(value)
        if "time_s" in command:
            self._set_process_time_s(float(command["time_s"]))

        method = str(command.get("method", "") or "").strip()
        lithography_method = ""
        bake_method = ""
        if method:
            if op == "Deposit":
                idx = self.deposit_method_combo.findText(method, Qt.MatchFixedString)
                if idx < 0:
                    for i in range(self.deposit_method_combo.count()):
                        if self.deposit_method_combo.itemText(i).strip().lower() == method.lower():
                            idx = i
                            break
                if idx < 0:
                    return False, f"The {method} deposition method is not available for {material}."
                self.deposit_method_combo.setCurrentIndex(idx)
            elif op == "Lithography":
                lithography_method = method
                self.update_etchant_options()
                self._set_etchant_combo_value(method)
            elif op == "Bake/Annealing":
                bake_method = method
            elif op in {"Etch", "Bond", "Strip material", "Lift-off", "Clean / Surface prep"}:
                self._set_etchant_combo_value(method)

        if op == "Etch":
            mode = str(command.get("etch_mode", "anisotropic")).strip().lower()
            self.current_etch_mode = "isotropic" if mode == "isotropic" else "anisotropic"
            if hasattr(self, "isotropic_etch_checkbox"):
                self.isotropic_etch_checkbox.setChecked(self.current_etch_mode == "isotropic")

        if op == "Lithography":
            self.clear_litho_windows(refresh_plot=False)
            for start, end in command.get("windows", []):
                self.add_litho_window_range(float(start), float(end), show_warning=False, refresh_plot=False)
            invert_lithography = _coerce_bool(command.get("invert_lithography")) if "invert_lithography" in command else None
            if invert_lithography is None:
                invert_lithography = self._lithography_invert_from_text(method)
            if invert_lithography is None:
                invert_lithography = False
            self._set_lithography_invert(bool(invert_lithography), sync_method=True)
            method_invert = self._lithography_invert_from_text(lithography_method)
            if method_invert is not None and bool(method_invert) != bool(invert_lithography):
                lithography_method = self._lithography_method_for_invert(bool(invert_lithography))

        include_method = bool(
            str(command.get("method", "") or "").strip()
            or "temperature_c" in command
            or "time_s" in command
        )
        prev_include_method = bool(getattr(self, "include_method_in_step_titles", True))
        had_lithography_override = hasattr(self, "_assistant_lithography_method_override")
        prev_lithography_method = getattr(self, "_assistant_lithography_method_override", "")
        had_bake_override = hasattr(self, "_assistant_bake_method_override")
        prev_bake_method = getattr(self, "_assistant_bake_method_override", "")
        had_value_overrides = hasattr(self, "_operation_value_overrides")
        prev_value_overrides = getattr(self, "_operation_value_overrides", None)
        value_overrides = {}
        for source_key, target_key in (
            ("thickness_um", "thickness_um"),
            ("depth_um", "depth_um"),
            ("temperature_c", "temperature_c"),
            ("time_s", "time_s"),
        ):
            if source_key in command:
                value_overrides[target_key] = command.get(source_key)
        before = len(getattr(self, "history", []))
        try:
            if not include_method:
                self.include_method_in_step_titles = False
            if lithography_method:
                self._assistant_lithography_method_override = lithography_method
            if bake_method:
                self._assistant_bake_method_override = bake_method
            self._operation_value_overrides = value_overrides
            self.apply_operation()
        finally:
            self.include_method_in_step_titles = prev_include_method
            if had_value_overrides:
                self._operation_value_overrides = prev_value_overrides
            elif hasattr(self, "_operation_value_overrides"):
                delattr(self, "_operation_value_overrides")
            if had_lithography_override:
                self._assistant_lithography_method_override = prev_lithography_method
            elif hasattr(self, "_assistant_lithography_method_override"):
                delattr(self, "_assistant_lithography_method_override")
            if had_bake_override:
                self._assistant_bake_method_override = prev_bake_method
            elif hasattr(self, "_assistant_bake_method_override"):
                delattr(self, "_assistant_bake_method_override")
            if hasattr(self, "act_toggle_method_in_titles"):
                self.act_toggle_method_in_titles.setChecked(prev_include_method)
        after = len(getattr(self, "history", []))
        label = self._assistant_command_label(command)
        if after <= before:
            return (
                False,
                f"{label} made no change. Check the current stack and step settings, "
                "then try again.",
            )
        return True, label

    def _assistant_runtime_material_for_operation(self, operation: str, material: str) -> str:
        material = str(material or "").strip()
        if operation not in {"Etch", "Strip material", "Lift-off", "Lithography"} or not material:
            return material
        if not getattr(self, "material_names", None) or getattr(self, "xsec", None) is None:
            return material

        try:
            original_idx = self.material_names.index(material)
        except ValueError:
            original_idx = -1

        if operation != "Etch" and self.is_photoresist_name(material):
            return self._assistant_resist_on_stack(material)

        variant_candidates = []
        material_low = material.lower()
        for index, name in enumerate(self.material_names):
            name = str(name)
            low = name.lower()
            if index == original_idx:
                continue
            if low.startswith(material_low + " ") and ("baked" in low or "annealed" in low):
                variant_candidates.append((index, name))

        if not variant_candidates:
            return material

        grid = getattr(self.xsec, "grid", None)
        if grid is None:
            return material

        try:
            original_present = original_idx >= 0 and bool(np.any(grid == original_idx))
            visible_variants = [
                (index, name)
                for index, name in variant_candidates
                if bool(np.any(grid == index))
            ]
        except Exception:
            return material

        if visible_variants and not original_present:
            return visible_variants[0][1]
        return material

    def _assistant_resist_on_stack(self, material: str) -> str:
        """Return the resist that is really on the wafer.

        Plans often say "Photoresist" for a specific resist, and baking gives a
        resist a new name. Prefer the named resist, then its baked form, then
        the topmost resist.
        """
        grid = self.xsec.grid
        present = []
        for index, name in enumerate(self.material_names):
            if self.is_photoresist_name(str(name)):
                rows = np.where((grid == index).any(axis=1))[0]
                if rows.size:
                    present.append((int(rows[0]), str(name)))
        names = [name for _row, name in sorted(present)]
        if not names or material in names:
            return material
        for name in names:
            if name.lower().startswith(material.lower() + " "):
                return name
        return names[0]

    def _assistant_resolve_material(self, name):
        target = str(name or "").strip()
        if not target:
            return ""
        candidates = []
        for material in getattr(self, "material_names", []):
            if str(material) != "Void":
                candidates.append(str(material))
        for names in getattr(self, "material_library_by_cat", {}).values():
            if isinstance(names, list):
                for material in names:
                    txt = str(material)
                    if txt != "Void" and txt not in candidates:
                        candidates.append(txt)

        target_low = target.lower()
        for material in candidates:
            if material.lower() == target_low:
                return material
        canonical = _canonical_material(target, candidates)
        if canonical:
            return canonical
        for material in candidates:
            short = self._material_short_name(material).lower()
            if short and short == target_low:
                return material
        for material in candidates:
            head = material.split("(", 1)[0].strip().lower()
            if head and head == target_low:
                return material
        for material in candidates:
            if target_low in material.lower() or material.lower() in target_low:
                return material
        return ""

    def _assistant_ensure_material(self, material):
        material = self._assistant_resolve_material(material)
        if not material or material == "Void":
            return False

        if material in self.material_names:
            self.deleted_materials.discard(material)
        else:
            self.material_names.append(material)
            self.material_colors.append(self._assistant_default_color_for_material(material))

        if material != "Void" and self.substrate_combo.findText(material) < 0:
            self.substrate_combo.addItem(material)

        self.refresh_operation_material_combo(preferred_name=material)
        self.refresh_materials_list()
        self.update_etchant_options()
        self.update_deposit_methods_for_material()
        return True

    def _assistant_default_color_for_material(self, material):
        preferred = natural_color(material, self._assistant_material_category(material))
        if hasattr(self, "_unique_material_color"):
            return self._unique_material_color(preferred, exclude_name=material)
        return preferred

    def _assistant_material_category(self, material):
        for category, names in getattr(self, "material_library_by_cat", {}).items():
            if isinstance(names, list) and material in names:
                return str(category)
        return ""

    def _assistant_stack_layer_context(self):
        layers = []
        history = getattr(self, "history", [])
        if hasattr(self, "history_list") and self.history_list is not None:
            row = self.history_list.currentRow()
            if 0 <= row < len(history):
                history = history[:row + 1]

        for item in history:
            if not isinstance(item, dict):
                continue
            op = str(item.get("operation", "") or "").strip()
            material = str(item.get("material_name", "") or "").strip()
            if not material:
                continue

            if op in {"Deposit", "Spincoating", "Bond"}:
                try:
                    thickness = float(item.get("thickness_um", 0.0) or 0.0)
                except (TypeError, ValueError):
                    thickness = 0.0
                if thickness > 0.0:
                    layers.append({
                        "material": material, "thickness_um": thickness, "full_um": thickness,
                    })
                continue

            if op == "Etch":
                try:
                    remaining = float(item.get("depth_um", 0.0) or 0.0)
                except (TypeError, ValueError):
                    remaining = 0.0
                for layer in reversed(layers):
                    if remaining <= 0.0:
                        break
                    if layer.get("material") != material:
                        continue
                    take = min(float(layer.get("thickness_um", 0.0) or 0.0), remaining)
                    layer["thickness_um"] = max(0.0, float(layer.get("thickness_um", 0.0) or 0.0) - take)
                    remaining -= take
                # A window only opens the layer there. The rest is still under
                # the next mask, at its full thickness.
                grid = np.asarray(item.get("grid"))
                present = {
                    str(self.material_names[int(index)]) for index in np.unique(grid)
                    if 0 <= int(index) < len(self.material_names)
                } if grid.ndim == 2 else set()
                for layer in layers:
                    if layer["thickness_um"] <= 1e-12 and layer["material"] in present:
                        layer["thickness_um"] = layer["full_um"]
                layers = [layer for layer in layers if float(layer.get("thickness_um", 0.0) or 0.0) > 1e-12]
                continue

            if op == "Strip material":
                for index in range(len(layers) - 1, -1, -1):
                    if layers[index].get("material") == material:
                        layers.pop(index)
                        break
                continue

            if op == "Flip":
                layers.reverse()

        material_thickness = {}
        top_order = []
        for layer in reversed(layers):
            material = str(layer.get("material", "") or "").strip()
            if not material:
                continue
            if material not in material_thickness:
                material_thickness[material] = float(layer.get("thickness_um", 0.0) or 0.0)
            if material not in top_order:
                top_order.append(material)

        substrate = ""
        if hasattr(self, "substrate_combo"):
            substrate = str(self.substrate_combo.currentText() or "").strip()
        if substrate and substrate not in top_order:
            top_order.append(substrate)

        return material_thickness, top_order

    def _assistant_recent_operation(self):
        operation_terms = [
            ("Clean / Surface prep", ("surface preparation", "surface prep", "clean")),
            ("Spincoating", ("spin coating", "spin-coating", "spin coat", "spin-coat", "spincoat", "spincoating")),
            ("Strip material", ("remove photoresist", "remove resist", "remove pr", "strip")),
            ("Bake/Annealing", ("annealing", "anneal", "bake", "cure")),
            ("Lithography", ("lithography", "litho", "pattern", "develop")),
            ("Lift-off", ("lift-off", "lift off", "liftoff")),
            ("Deposit", (
                "deposit", "deposition", "deposion", "depostion", "deposite", "depositon",
                "evaporate", "sputter", "ald", "cvd",
            )),
            ("Bond", ("bonding", "bond")),
            ("Etch", ("etch", "rie", "drie")),
            ("Flip", ("flip",)),
        ]
        for msg in reversed(getattr(self, "llm_chat_messages", [])):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = str(msg.get("content", "") if isinstance(msg, dict) else "").lower()
            if not content:
                continue
            best = (-1, "")
            for operation, terms in operation_terms:
                for term in terms:
                    idx = content.rfind(term)
                    if idx > best[0]:
                        best = (idx, operation)
            if best[1]:
                return best[1]
        return ""

    def _build_assistant_context(self):
        active_materials = [
            str(n)
            for n in getattr(self, "material_names", [])
            if str(n) != "Void" and str(n) not in getattr(self, "deleted_materials", set())
        ]
        library_materials = []
        non_stack_categories = {"Etchants", "Solvents", "Developers"}
        for category, names in getattr(self, "material_library_by_cat", {}).items():
            if str(category) in non_stack_categories:
                continue
            if isinstance(names, list):
                for name in names:
                    txt = str(name)
                    if txt and txt not in library_materials:
                        library_materials.append(txt)

        history_titles = []
        for item in getattr(self, "history", []):
            if isinstance(item, dict):
                title = str(item.get("title", "")).strip()
                if title:
                    history_titles.append(title)

        recent_user_requests = []
        recent_chat_messages = []
        for msg in getattr(self, "llm_chat_messages", [])[-8:]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "") or "").strip()
            content = str(msg.get("content", "") or "").strip()
            if role in {"user", "assistant"} and content:
                recent_chat_messages.append({"role": role, "content": content})
            if role == "user" and content:
                recent_user_requests.append(content)

        substrate = ""
        if hasattr(self, "substrate_combo") and hasattr(self, "substrate_thick_spin"):
            substrate = f"{self.substrate_combo.currentText()} ({self.substrate_thick_spin.value()} µm)"

        library_summary = []
        for cat, names in sorted(getattr(self, "material_library_by_cat", {}).items()):
            if not isinstance(names, list) or not names:
                continue
            shown = ", ".join(str(x) for x in names[:10])
            suffix = "..." if len(names) > 10 else ""
            library_summary.append(f"{cat}: {shown}{suffix}")

        compatibility_notes = []
        for material in active_materials[:16]:
            dep = []
            etch = []
            try:
                dep = self.compatible_deposit_methods(material)
            except Exception:
                dep = []
            try:
                etch = self.compatible_etchants(material)
            except Exception:
                etch = []
            if dep:
                compatibility_notes.append(f"Deposit {material}: {', '.join(dep[:8])}")
            if etch:
                compatibility_notes.append(f"Etch {material}: {', '.join(etch[:8])}")

        restrictions = []
        for op in ALLOWED_OPERATIONS:
            blocked = getattr(self, "operation_restrictions_by_operation", {}).get(op, [])
            if isinstance(blocked, list) and blocked:
                restrictions.append(f"{op}: {', '.join(str(x) for x in blocked[:12])}")

        material_thickness_um, top_material_order = self._assistant_stack_layer_context()

        grid = self.xsec.grid
        wafer_materials = [
            str(name) for index, name in enumerate(self.material_names)
            if str(name) != "Void" and bool((grid == index).any())
        ]

        return {
            "substrate": substrate,
            "wafer_materials": wafer_materials,
            "active_materials": active_materials,
            "library_materials": library_materials,
            "photoresist_materials": list(getattr(self, "material_library_by_cat", {}).get("Photoresists", [])),
            "process_flow": history_titles,
            "material_thickness_um": material_thickness_um,
            "top_material_order": top_material_order,
            "recent_operation": self._assistant_recent_operation(),
            "recent_user_requests": recent_user_requests,
            "recent_chat_messages": recent_chat_messages,
            "library_summary": library_summary,
            "compatibility_notes": compatibility_notes,
            "operation_restrictions": restrictions,
        }
