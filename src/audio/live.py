"""Выделение реплик из потока WASAPI без записи звука на диск."""

import re
from collections import deque
from queue import Empty, Full, Queue

import av
import numpy as np

RATE = 16000
# Silero оценивает речь окнами по 512 отсчётов (32 мс).
BLOCK = 5 * 512
PAUSE_BLOCKS = 5
MAX_BLOCKS = 90


def looks_like_question(text: str) -> bool:
    """Локальный фильтр для необязательной автоотправки."""
    return "?" in text or bool(
        re.search(
            r"(?:^|[.!…]\s+)(?:(?:а|ну|и|тогда|теперь|пожалуйста|давайте)[, ]+)*"
            r"(?:как|како\w+|почему|зачем|когда|где|куда|кто|сколько|чем|"
            r"что (?:такое|будет|делает|значит|произойдёт)|в ч[её]м|"
            r"\w+ ли|може(?:шь|те)|(?:объясни|расскажи|покажи|назови|приведи|"
            r"напиши|опиши|сравни|реши|реализуй)(?:те)?)\b",
            text.strip(),
            re.IGNORECASE,
        )
    )


class SpeechBuffer:
    def __init__(self, vad):
        self.vad = vad
        self.context = deque(maxlen=8)
        self.phrase = []
        self.voiced = 0
        self.quiet = 0

    def feed(self, block):
        """Принимает 160 мс звука. Возвращает одну законченную реплику или None."""
        self.context.append(block)
        # У Silero из faster-whisper состояние обнуляется при каждом вызове.
        # Смотрим на последние 160 мс с короткой предысторией.
        scores = self.vad(np.concatenate(self.context))[-5:]
        speech = np.count_nonzero(scores >= 0.5) >= 2
        if not self.phrase:
            if not speech:
                return None
            self.phrase = list(self.context)[-3:]  # захватить начало слова
        else:
            self.phrase.append(block)
        if speech:
            self.voiced += 1
            self.quiet = 0
        else:
            self.quiet += 1
        pause = 2 if len(self.phrase) >= 50 else PAUSE_BLOCKS
        if self.quiet < pause and len(self.phrase) < MAX_BLOCKS:
            return None

        # Оставляем небольшой хвост, чтобы не обрезать последнее слово.
        end = len(self.phrase) - max(0, self.quiet - 2)
        audio = np.concatenate(self.phrase[:end]) if self.voiced >= 2 else None
        self.phrase.clear()
        self.context.clear()
        self.voiced = self.quiet = 0
        return audio


class LiveAudio:
    def __init__(self, rate, channels, chunk_size):
        self.rate = rate
        self.channels = channels
        self.queue = Queue(maxsize=max(1, rate * 30 // chunk_size))
        self.overflow = False

    def push(self, data):
        """Вызывается потоком PortAudio. Здесь нельзя ждать Whisper."""
        try:
            self.queue.put_nowait(data)
        except Full:
            self.overflow = True

    def finish_phrase(self):
        # Метка идёт после всех пакетов, полученных до нажатия F8.
        self.push(None)

    def phrases(self, stopped):
        from faster_whisper.vad import get_vad_model

        detector = SpeechBuffer(get_vad_model())
        resampler = av.AudioResampler(
            format="flt", layout="mono", rate=RATE, frame_size=BLOCK
        )
        # При полной тишине WASAPI может вообще не присылать пакеты.
        silence = bytes(round(self.rate * BLOCK / RATE) * self.channels * 2)
        while not stopped():
            if self.overflow:
                raise RuntimeError(
                    "Распознавание отстаёт более чем на 30 с. Перезапусти F9."
                )
            try:
                data = self.queue.get(timeout=BLOCK / RATE)
            except Empty:
                data = silence
            submit = data is None
            if submit:
                data = silence * (PAUSE_BLOCKS + 2)
            pcm = np.frombuffer(data, dtype=np.int16).reshape(-1, self.channels)
            mono = pcm.mean(axis=1, dtype=np.float32) / 32768.0
            frame = av.AudioFrame.from_ndarray(
                mono[None, :], format="flt", layout="mono"
            )
            frame.sample_rate = self.rate
            for output in resampler.resample(frame):
                phrase = detector.feed(output.to_ndarray()[0])
                if phrase is not None:
                    yield phrase
            if submit:
                yield None
