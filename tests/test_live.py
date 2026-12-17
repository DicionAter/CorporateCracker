import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import numpy as np

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import QApplication

from src.audio.live import (
    BLOCK,
    MAX_BLOCKS,
    LiveAudio,
    SpeechBuffer,
    looks_like_question,
)
from src.audio.recorder import Recorder
from src.desktop import engine, overlay


class AudioTests(unittest.TestCase):
    def test_live_callback_does_not_open_wav(self):
        with patch("src.audio.recorder.pyaudio.PyAudio"), patch("wave.open") as wav:
            recorder = Recorder()
            recorder.default_speakers = {
                "maxInputChannels": 2,
                "defaultSampleRate": 48000,
                "index": 1,
            }
            sink = Mock()
            recorder.start_recording(on_audio=sink)
            recorder.callback(b"data", 1, None, 0)
            recorder.stop_recording()
            wav.assert_not_called()
            sink.assert_called_once_with(b"data")
            recorder.start_recording()
            recorder.callback(b"wav", 1, None, 0)
            recorder.stop_recording()
            wav.return_value.writeframes.assert_called_once_with(b"wav")
            wav.return_value.close.assert_called_once()

    def test_silence_short_noise_and_pause(self):
        buffer = SpeechBuffer(lambda x: x[-5:])

        def feed(sequence):
            return [
                phrase
                for value in sequence
                if (phrase := buffer.feed(np.full(BLOCK, value))) is not None
            ]

        self.assertEqual(feed([0] * 8 + [1] + [0] * 6), [])
        phrases = feed([1, 1, 0, 0, 1, 1] + [0] * 5 + [1, 1] + [0] * 5)
        self.assertEqual(len(phrases), 2)
        self.assertEqual([x.sum() for x in phrases], [4 * BLOCK, 2 * BLOCK])
        self.assertEqual(len(feed([1] * MAX_BLOCKS)), 1)

    def test_manual_flush_includes_last_audio_before_marker(self):
        for rate in (44100, 48000):
            audio = LiveAudio(rate, 2, 512)
            audio.push(np.full(rate * 2, 24000, dtype=np.int16).tobytes())
            audio.finish_phrase()
            with patch(
                "faster_whisper.vad.get_vad_model", return_value=lambda x: x[-5:]
            ):
                results = list(audio.phrases(audio.queue.empty))
            self.assertEqual(len(results), 2)
            self.assertGreater(len(results[0]), 15000)
            self.assertIsNone(results[-1])

    def test_question_filter(self):
        for text in ("Всё понятно?", "А чем отличаются списки", "Объясните замыкания"):
            self.assertTrue(looks_like_question(text))
        for text in ("Спасибо.", "Мы уже обсудили, как работает код.", "Привет"):
            self.assertFalse(looks_like_question(text))


class OverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = overlay.OverlayWindow(Mock(recording=True), Mock())
        self.window._listener = Mock()
        self.window._start_job = Mock(wraps=self.window._start_job)
        worker = patch.object(overlay, "_Job")
        worker.start()
        self.addCleanup(worker.stop)
        self.addCleanup(self.window._stop_live)

    def test_local_until_manual_submit(self):
        w = self.window
        for text in ("старое", "один", "два", "три?"):
            w._live_heard(text)
        w._start_job.assert_not_called()
        w.on_record_hotkey()
        w._listener.audio.finish_phrase.assert_called_once()
        w._submit_live()
        self.assertEqual(w._chat[-1]["content"], "один два три?")
        self.assertFalse(w._phrases)

    def test_auto_throttle_and_stop(self):
        w = self.window
        w.settings_window.auto.setChecked(True)
        w._live_heard("Привет.")
        w._start_job.assert_not_called()
        w._live_heard("Первый?")
        w._live_heard("Второй?")
        w._on_chunk("Ответ")
        w._on_done("chat")
        self.assertTrue(w._auto_timer.isActive())
        w._live_heard("Третий?")
        self.assertEqual(w._auto_pending, "Третий?")
        w._stop_live()
        self.assertFalse(w._auto_timer.isActive())
        w._try_auto()
        w._start_job.assert_called_once()

    def test_failure_disables_auto_and_keeps_text(self):
        w = self.window
        w.settings_window.auto.setChecked(True)
        w._live_heard("Как это работает?")
        w._on_fail("Gemini 429")
        self.assertFalse(w.settings_window.auto.isChecked())
        self.assertFalse(w._chat)
        self.assertEqual(list(w._phrases), ["Как это работает?"])


class GeminiTests(unittest.TestCase):
    def test_key_dialog_never_prefills_secret(self):
        app = QApplication.instance() or QApplication([])
        with patch.object(overlay, "_api_key", return_value="example"):
            dialog = overlay.SettingsWindow()
            dialog.show()
            app.processEvents()
            self.assertEqual(dialog.key_input.text(), "")
            self.assertFalse(dialog.auto.isChecked())
            dialog.close()

    def test_fallback_before_first_chunk(self):
        with patch.object(
            engine, "_gemini_once", side_effect=[engine._RetryModel(), iter(["ok"])]
        ) as send:
            self.assertEqual(list(engine.stream_text([])), ["ok"])
            self.assertEqual(send.call_count, 2)

    def test_reload_key_and_stop_on_quota(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                engine, "_config_path", return_value=Path(folder) / "config.json"
            ),
            patch("urllib.request.urlopen") as send,
        ):
            for key in ("test-one", "test-two"):
                engine.save_api_key(key)
                send.side_effect = HTTPError(
                    "https://example.org", 429, "", {}, io.BytesIO()
                )
                with self.assertRaisesRegex(RuntimeError, "429"):
                    list(engine.stream_text([{"role": "user", "content": "test"}]))
                self.assertEqual(
                    send.call_args.args[0].get_header("X-goog-api-key"), key
                )
            self.assertEqual(send.call_count, 2)

    def test_no_retry_after_partial_response(self):
        def partial(*args):
            yield "первая часть"
            raise TimeoutError

        with patch.object(engine, "_gemini_once", side_effect=partial) as send:
            with self.assertRaises(TimeoutError):
                list(engine.stream_text([]))
            send.assert_called_once()
