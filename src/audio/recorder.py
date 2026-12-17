import queue
import threading
import wave

import pyaudiowpatch as pyaudio


class Recorder:
    def __init__(self):
        self.filename = "loopback_record.wav"
        self.CHUNK_SIZE = 512
        self.DURATION = 5.0

        self.wasapi_info = None
        self.default_speakers = None
        self.wave_file = None
        self.on_audio = None
        self.threads = None
        self.recording = False
        self.stream = None
        self.audio = pyaudio.PyAudio()
        self.lock = threading.Lock()
        self.setup_device()

        self.audio_queue = queue.Queue()

    def setup_device(self):
        self.wasapi_info = self.audio.get_host_api_info_by_type(pyaudio.paWASAPI)

        self.default_speakers = self.audio.get_device_info_by_index(
            self.wasapi_info["defaultOutputDevice"]
        )
        if not self.default_speakers["isLoopbackDevice"]:
            for loopback in self.audio.get_loopback_device_info_generator():
                if self.default_speakers["name"] in loopback["name"]:
                    self.default_speakers = loopback
                    break
            else:
                raise RuntimeError("Loopback device not found")

    def start_recording(self, on_audio=None):
        if self.recording:
            raise RuntimeError("Уже идёт запись")
        self.on_audio = on_audio
        try:
            if on_audio is None:
                self.wave_file = wave.open(self.filename, "wb")
                self.wave_file.setnchannels(self.default_speakers["maxInputChannels"])
                self.wave_file.setsampwidth(self.audio.get_sample_size(pyaudio.paInt16))
                self.wave_file.setframerate(
                    int(self.default_speakers["defaultSampleRate"])
                )

            self.stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=self.default_speakers["maxInputChannels"],
                rate=int(self.default_speakers["defaultSampleRate"]),
                frames_per_buffer=self.CHUNK_SIZE,
                input=True,
                input_device_index=self.default_speakers["index"],
                stream_callback=self.callback,
            )
            self.recording = True
            print("Recording started")
        except Exception as error:
            self.recording = False
            self.on_audio = None
            if self.wave_file is not None:
                self.wave_file.close()
                self.wave_file = None
            raise RuntimeError(f"Не удалось начать запись: {error}") from error

    def stop_recording(self):
        if not self.recording:
            return

        self.stream.stop_stream()
        self.stream.close()
        self.stream = None

        with self.lock:
            self.on_audio = None
            if self.wave_file is not None:
                self.wave_file.close()
                self.wave_file = None

        self.recording = False

        print("Recording stopped")

    def toggle_recording(self):
        if self.recording:
            self.stop_recording()
        else:
            self.start_recording()

    def close(self):
        if self.recording:
            self.stop_recording()

        self.audio.terminate()

    def check_what_in_queue(self):
        check = self.audio_queue.get()
        print(check)
        return check

    def callback(self, in_data, frame_count, time_info, status):
        """Write frames and return PA flag"""
        del frame_count, time_info, status
        with self.lock:
            if self.on_audio is not None:
                self.on_audio(in_data)
            elif self.wave_file is not None:
                self.wave_file.writeframes(in_data)
        return (None, pyaudio.paContinue)
