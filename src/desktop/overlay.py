"""Компактное окно сверху по центру: сквозь него можно кликать, Ctrl+B прячет."""

from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.audio.live import LiveAudio, looks_like_question
from src.desktop.engine import (
    _api_key,
    save_api_key,
    stream_image,
    stream_text,
    transcribe_live,
    transcribe_wav,
)

WDA_EXCLUDEFROMCAPTURE = 0x00000011
AUTO_INTERVAL = 16.0


def _root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


PORTRAIT = _root() / "prjpictures" / "capri.png"

QSS = """
#shell {
    background-color: rgba(12, 12, 14, 112);
    border: 1px solid rgba(255, 255, 255, 18);
    border-radius: 14px;
}
#title {
    color: rgba(236, 236, 234, 220);
    font-size: 15px;
    font-weight: 600;
    background: transparent;
}
#hint {
    color: rgba(210, 210, 208, 120);
    font-size: 11px;
    background: transparent;
}
#status {
    color: rgba(196, 196, 194, 150);
    font-size: 12px;
    background: transparent;
}
#section {
    color: rgba(186, 186, 184, 140);
    font-size: 10px;
    font-weight: 600;
    background: transparent;
}
QTextEdit {
    background-color: rgba(0, 0, 0, 22);
    color: rgba(244, 244, 242, 235);
    border: 1px solid rgba(255, 255, 255, 14);
    border-radius: 8px;
    padding: 8px 10px;
    selection-background-color: rgba(255, 255, 255, 40);
}
QTextEdit#answer {
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 13px;
}
QTextEdit#heard {
    font-size: 12px;
    color: rgba(230, 230, 228, 200);
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 8px 2px 8px 0;
}
QScrollBar::handle:vertical {
    background: rgba(255, 255, 255, 50);
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
    height: 0;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
}
QScrollBar::handle:horizontal {
    background: rgba(255, 255, 255, 40);
    border-radius: 4px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
    background: transparent;
}
"""


class Portrait(QWidget):
    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAutoFillBackground(False)
        self.setFixedSize(84, 104)
        self._pix = QPixmap(str(path)) if path.exists() else QPixmap()

    def paintEvent(self, event):
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._pix.isNull():
            painter.setPen(QColor(220, 220, 218))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "CAPRI")
            return
        scaled = self._pix.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - scaled.width()) // 2
        y = self.height() - scaled.height()
        painter.setOpacity(0.84)
        painter.drawPixmap(x, y, scaled)


class _Listener(QThread):
    heard = Signal(str)
    submit = Signal()
    failed = Signal(str)

    def __init__(self, recorder):
        super().__init__()
        device = recorder.default_speakers
        self.audio = LiveAudio(
            int(device["defaultSampleRate"]),
            device["maxInputChannels"],
            recorder.CHUNK_SIZE,
        )

    def run(self):
        try:
            for samples in self.audio.phrases(self.isInterruptionRequested):
                if self.isInterruptionRequested():
                    break
                if samples is None:
                    self.submit.emit()
                else:
                    text = transcribe_live(samples).strip()
                    if text:
                        self.heard.emit(text)
        except Exception as error:
            self.failed.emit(str(error))


class _Job(QThread):
    chunk = Signal(str)
    failed = Signal(str)
    done = Signal(str)

    def __init__(self, kind: str, payload):
        super().__init__()
        self.kind = kind
        self.payload = payload

    def run(self) -> None:
        try:
            if self.kind == "whisper":
                text = transcribe_wav(self.payload)
                self.chunk.emit(text)
            elif self.kind == "chat":
                for piece in stream_text(self.payload):
                    self.chunk.emit(piece)
            else:
                got = False
                for piece in stream_image(self.payload):
                    got = True
                    self.chunk.emit(piece)
                if not got:
                    self.chunk.emit("Модель ничего не ответила по скриншоту.")
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.done.emit(self.kind)


class SettingsWindow(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("CorporateCracker — Настройки")
        self.setFixedWidth(440)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowStaysOnTopHint)

        layout = QVBoxLayout(self)

        self.key_status = QLabel()
        layout.addWidget(self.key_status)

        self.key_input = QLineEdit()
        self.key_input.setPlaceholderText("Вставь API Key...")
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)

        layout.addWidget(self.key_input)

        self.save_button = QPushButton("Сохранить новый ключ")
        self.save_button.clicked.connect(self.save_key)
        layout.addWidget(self.save_button)
        self.auto = QCheckBox("F9 · Отвечать на вопросы автоматически до выхода")
        layout.addWidget(self.auto)
        note = QLabel(
            "По умолчанию F9 распознаёт звук локально, F8 отправляет текст в Gemini. "
            "Галочка сразу включает автоответы с интервалом от 16 с. "
            "Фильтр вопросов может ошибаться."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        self.setStyleSheet("""
            QDialog {
                background-color: #18181b;
                color: white;
            }

            QLabel, QCheckBox {
                color: #eeeeee;
                font-size: 13px;
            }

            QLineEdit {
                background-color: #27272a;
                color: white;
                border: 1px solid #444444;
                border-radius: 6px;
                padding: 8px;
            }

            QPushButton {
                background-color: #3b82f6;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 9px;
            }

            QPushButton:hover {
                background-color: #2563eb;
            }
        """)

    def showEvent(self, event):
        super().showEvent(event)
        self.key_input.clear()
        try:
            _api_key()
            self.key_status.setText("Ключ Gemini найден. Введи новый для замены.")
        except (RuntimeError, ValueError, OSError):
            self.key_status.setText("Укажи ключ Gemini для получения ответов")

    def save_key(self):
        key = self.key_input.text().strip()

        try:
            save_api_key(key)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Ошибка", str(error))
            return

        self.key_input.clear()
        QMessageBox.information(self, "Готово", "Ключ сохранён для следующих запросов.")
        self.close()


class OverlayWindow(QWidget):
    def __init__(self, recorder, screenshot):
        super().__init__()
        self.recorder = recorder
        self.screenshot = screenshot
        self._jobs: list[_Job] = []
        self._busy = False
        self._chat: list[dict] = []
        self._pending_reply = ""
        self._reply_kind = ""
        self._listener = None
        self._waiting_submit = False
        self._phrases = deque(maxlen=3)
        self._next_auto = 0.0
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._try_auto)
        self._auto_pending = ""
        self.settings_window = SettingsWindow(self)
        self.settings_window.auto.toggled.connect(self._auto_changed)

        self.setWindowTitle("CorporateCracker")
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowOpacity(1.0)
        self._answer_origin = 0
        screen = QApplication.primaryScreen().availableGeometry()
        self.setFixedSize(
            min(680, screen.width() - 48), min(560, int(screen.height() * 0.56))
        )
        self._place()
        self._build()

    def open_settings(self):
        if not self.settings_window.isVisible():
            self.settings_window.show()

        self.settings_window.raise_()
        self.settings_window.activateWindow()

    def _place(self) -> None:
        screen = QApplication.primaryScreen().availableGeometry()
        x = screen.x() + (screen.width() - self.width()) // 2 - 300
        y = screen.y() + 24
        self.move(x, y)

    def _build(self) -> None:
        shell = QWidget(self)
        shell.setObjectName("shell")
        shell.setGeometry(0, 0, self.width(), self.height())
        self._shell = shell

        row = QHBoxLayout(shell)
        row.setContentsMargins(14, 10, 12, 10)
        row.setSpacing(10)

        lay = QVBoxLayout()
        lay.setSpacing(4)
        row.addLayout(lay, 1)

        title = QLabel("Corporate Cracker")
        title.setObjectName("title")
        title.setFont(QFont("Segoe UI", 11, QFont.Weight.DemiBold))
        lay.addWidget(title)

        hint = QLabel(
            "F9 эфир   F8 запись / отправить   F10 скрин   Ctrl+B скрыть   Ctrl+Shift+K настройки"
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.live_status = QLabel()
        self.live_status.setStyleSheet("color: #82e1be")
        self.live_status.setWordWrap(True)
        self.live_status.hide()
        lay.addWidget(self.live_status)
        self.status = QLabel("скрыто с захвата экрана")
        self.status.setObjectName("status")
        lay.addWidget(self.status)

        self.answer = QTextEdit()
        self.answer.setObjectName("answer")
        self.answer.setReadOnly(True)
        self.answer.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.answer.setFont(QFont("Consolas", 13))
        self.answer.viewport().setAutoFillBackground(False)
        self.answer.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.answer.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        lay.addWidget(self.answer, 1)

        self.heard = QTextEdit()
        self.heard.setObjectName("heard")
        self.heard.setReadOnly(True)
        self.heard.setFixedHeight(72)
        self.heard.setPlaceholderText("Слышно")
        self.heard.viewport().setAutoFillBackground(False)
        lay.addWidget(self.heard)

        self.portrait = Portrait(PORTRAIT)
        row.addWidget(self.portrait, alignment=Qt.AlignmentFlag.AlignTop)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._shell.setGeometry(self.rect())

    def showEvent(self, event):
        super().showEvent(event)
        self._place()
        hwnd = int(self.winId())
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        get_long = user32.GetWindowLongPtrW
        set_long = user32.SetWindowLongPtrW
        get_long.restype = ctypes.c_void_p
        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        set_long.restype = ctypes.c_void_p
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        style = get_long(hwnd, GWL_EXSTYLE) or 0
        set_long(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)
        self._install_wheel_hook()

    def _install_wheel_hook(self) -> None:
        if getattr(self, "_wheel_hook", None):
            return
        import ctypes
        from ctypes import wintypes

        WH_MOUSE_LL = 14
        WM_MOUSEWHEEL = 0x020A
        WM_MOUSEHWHEEL = 0x020E

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        class MSLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("pt", POINT),
                ("mouseData", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        user32 = ctypes.windll.user32
        user32.CallNextHookEx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
        ]
        user32.CallNextHookEx.restype = ctypes.c_ssize_t
        hookproc = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, ctypes.c_int, ctypes.c_size_t, ctypes.c_ssize_t
        )

        def on_wheel(n_code, w_param, l_param):
            if (
                n_code >= 0
                and self.isVisible()
                and w_param in (WM_MOUSEWHEEL, WM_MOUSEHWHEEL)
            ):
                info = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                if self.frameGeometry().contains(info.pt.x, info.pt.y):
                    delta = ctypes.c_short(info.mouseData >> 16).value
                    steps = int(delta / 120) or (1 if delta > 0 else -1)
                    if w_param == WM_MOUSEWHEEL:
                        bar = self.answer.verticalScrollBar()
                        bar.setValue(bar.value() - steps * 60)
                    else:
                        bar = self.answer.horizontalScrollBar()
                        bar.setValue(bar.value() - steps * 60)
                    return 1
            return user32.CallNextHookEx(None, n_code, w_param, l_param)

        self._wheel_proc = hookproc(on_wheel)
        self._wheel_hook = user32.SetWindowsHookExW(
            WH_MOUSE_LL, self._wheel_proc, None, 0
        )

    def toggle_visible(self) -> None:
        if self.isVisible():
            if self._listener:
                self._stop_live()
            self.hide()
        else:
            self.show()
            self.raise_()
            self.activateWindow()

    def on_live_hotkey(self) -> None:
        if self._listener:
            self._stop_live()
            return
        if not self.isVisible():
            return
        if self.recorder.recording or (self._reply_kind == "whisper" and self._busy):
            self.status.setText("сначала заверши запись F8")
            return
        try:
            listener = _Listener(self.recorder)
            self.recorder.start_recording(on_audio=listener.audio.push)
        except Exception as error:
            self.status.setText(str(error))
            return
        self._listener = listener
        listener.heard.connect(self._live_heard)
        listener.submit.connect(self._submit_live)
        listener.failed.connect(self._live_error)
        listener.finished.connect(self._listener_finished)
        self.heard.clear()
        self._show_live_mode()
        self.live_status.show()
        self.status.setText("слушаю системный звук…")
        listener.start()

    def _stop_live(self):
        self._listener.requestInterruption()
        self._auto_timer.stop()
        self._auto_pending = ""
        self._waiting_submit = False
        self._phrases.clear()
        self.live_status.hide()
        self.recorder.stop_recording()
        self.status.setText("эфир остановлен")

    def _listener_finished(self):
        self._listener = None

    def _live_error(self, message):
        if self._listening():
            self._stop_live()
            self.status.setText(message)

    def _listening(self):
        return self._listener is not None and self.recorder.recording

    def _show_live_mode(self):
        if self.settings_window.auto.isChecked():
            mode = "автоответы на вопросы"
        else:
            mode = "локально · F8 отправить до 3 последних реплик"
        self.live_status.setText(f"● Системный звук · {mode} · F9 стоп")

    def _auto_changed(self, enabled):
        if not enabled:
            self._auto_timer.stop()
            self._auto_pending = ""
            if self._listening() and not self._busy:
                self.status.setText("автоответы выключены")
        self._show_live_mode()

    def _live_heard(self, text):
        if not self._listening():
            return
        self._phrases.append(text)
        self.heard.setPlainText("\n".join(self._phrases))
        bar = self.heard.verticalScrollBar()
        bar.setValue(bar.maximum())
        if self.settings_window.auto.isChecked() and looks_like_question(text):
            self._auto_pending = text
            self._try_auto()

    def _try_auto(self):
        if not self._auto_pending or self._waiting_submit or self._busy:
            return
        remaining = self._next_auto - time.monotonic()
        if remaining > 0:
            self.status.setText(f"следующий автоответ через {int(remaining) + 1} с")
            self._auto_timer.start(int(remaining * 1000) + 1)
            return
        # Автоответ отправляет только последний вопрос, без соседних реплик.
        text = self._auto_pending
        self._auto_pending = ""
        self._phrases.clear()
        self._on_transcript(text)

    def _submit_live(self):
        if not self._listening():
            return
        self._waiting_submit = False
        self._auto_timer.stop()
        self._auto_pending = ""
        if not self._phrases:
            self.status.setText("новой речи пока нет")
            return
        text = " ".join(self._phrases)
        self._phrases.clear()
        self._on_transcript(text)

    def on_record_hotkey(self) -> None:
        if self._busy:
            self.status.setText("подожди, ещё считаю прошлый фрагмент")
            return
        if self._listener:
            if self._listening() and not self._waiting_submit:
                self._waiting_submit = True
                self.status.setText("заканчиваю распознавание…")
                self._listener.audio.finish_phrase()
            return
        if self.recorder.recording:
            self.recorder.stop_recording()
            self.status.setText("распознаю…")
            self._start_job("whisper", self.recorder.filename)
        else:
            try:
                self.recorder.start_recording()
            except Exception as error:
                self.status.setText(str(error))
                return
            self.status.setText("запись системного звука")

    def on_shot_hotkey(self) -> None:
        if self._busy or self._waiting_submit:
            self.status.setText("подожди, ещё считаю прошлый фрагмент")
            return
        self._busy = True
        self.status.setText("снимаю экран…")
        self.answer.append("\n— скрин —\n")
        QApplication.processEvents()
        was_visible = self.isVisible()
        if was_visible:
            self.hide()
            QApplication.processEvents()
        try:
            path = self.screenshot.create_screenshot()
        except Exception as error:
            self._busy = False
            if was_visible:
                self.show()
            self.status.setText(str(error))
            self.answer.append(f"\n[скриншот: {error}]\n")
            return
        if was_visible:
            self.show()
        self.status.setText("смотрю скриншот…")
        self._start_job("vision", path)

    def _trim_chat(self) -> None:
        while len(self._chat) > 12:
            del self._chat[:2]

    def _start_job(self, kind: str, payload) -> None:
        self._busy = True
        self._reply_kind = kind
        if kind != "whisper":
            self._next_auto = time.monotonic() + AUTO_INTERVAL
            self._answer_origin = max(0, self.answer.document().characterCount() - 1)
        job = _Job(kind, payload)
        self._jobs.append(job)
        job.finished.connect(
            lambda j=job: self._jobs.remove(j) if j in self._jobs else None
        )
        if kind == "whisper":
            job.chunk.connect(self._on_transcript)
        else:
            job.chunk.connect(self._on_chunk)
        job.failed.connect(self._on_fail)
        job.done.connect(self._on_done)
        job.start()

    def _on_transcript(self, text: str) -> None:
        text = text.strip()
        if not text:
            self.status.setText("речь не распознана")
            self._busy = False
            return
        self.heard.setPlainText(text)
        self.answer.append("\n")
        self.status.setText("модель отвечает…")
        self._chat.append({"role": "user", "content": text})
        self._trim_chat()
        self._pending_reply = ""
        self._start_job("chat", list(self._chat))

    def _on_chunk(self, text: str) -> None:
        if self._reply_kind == "chat":
            self._pending_reply += text
        cursor = self.answer.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        self.answer.setTextCursor(cursor)
        self.answer.ensureCursorVisible()

    def _on_fail(self, message: str) -> None:
        if (
            self._reply_kind == "chat"
            and self._chat
            and self._chat[-1]["role"] == "user"
        ):
            failed = self._chat.pop()
            if self._listening() and len(self._phrases) < self._phrases.maxlen:
                self._phrases.appendleft(failed["content"])
        if self.settings_window.auto.isChecked():
            self.settings_window.auto.setChecked(False)
        self.status.setText(message)
        self.answer.append(f"\n[{message}]\n")
        self._reveal_answer()
        self._busy = False

    def _on_done(self, kind: str) -> None:
        if kind == "whisper":
            return
        if kind == "chat" and self._pending_reply.strip():
            self._chat.append(
                {"role": "assistant", "content": self._pending_reply.strip()}
            )
            self._trim_chat()
        self.answer.append("\n")
        self._reveal_answer()
        self.status.setText("готово")
        self._busy = False
        self._try_auto()

    def _reveal_answer(self) -> None:
        cursor = self.answer.textCursor()
        end = max(0, self.answer.document().characterCount() - 1)
        cursor.setPosition(min(self._answer_origin, end))
        self.answer.setTextCursor(cursor)
        self.answer.ensureCursorVisible()
        rect = self.answer.cursorRect(cursor)
        bar = self.answer.verticalScrollBar()
        bar.setValue(max(bar.minimum(), bar.value() + rect.top() - 6))
        self.answer.horizontalScrollBar().setValue(0)


class _Hotkeys(QObject):
    toggle = Signal()
    record = Signal()
    live = Signal()
    shot = Signal()
    settings = Signal()


def main() -> None:
    import sys

    import keyboard

    from src.audio.recorder import Recorder
    from src.utils.screenshot import Screenshot

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)
    app.setStyleSheet(QSS)
    window = OverlayWindow(Recorder(), Screenshot())
    icon = QPixmap(str(PORTRAIT))
    if not icon.isNull():
        window.setWindowIcon(QIcon(icon))
        app.setWindowIcon(QIcon(icon))
    window.show()
    import threading

    from src.desktop.engine import warmup_whisper

    threading.Thread(target=warmup_whisper, daemon=True).start()
    hooks = _Hotkeys()
    hooks.toggle.connect(window.toggle_visible)
    hooks.record.connect(window.on_record_hotkey)
    hooks.live.connect(window.on_live_hotkey)
    hooks.shot.connect(window.on_shot_hotkey)
    hooks.settings.connect(window.open_settings)

    keyboard.add_hotkey("ctrl+b", hooks.toggle.emit, suppress=False)
    keyboard.add_hotkey("f8", hooks.record.emit, suppress=False)
    keyboard.add_hotkey("f9", hooks.live.emit, suppress=False, trigger_on_release=True)
    keyboard.add_hotkey("f10", hooks.shot.emit, suppress=False)
    keyboard.add_hotkey("ctrl+shift+k", hooks.settings.emit, suppress=False)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
