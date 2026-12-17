import asyncio
import ctypes
from src.transcription.transcriber import transcribe
from src.utils.screenshot import Screenshot


class Keyboards:
    def __init__(self, recorder, screenshot):
        self.recorder = recorder
        self.screenshot = screenshot
        self.user32 = ctypes.windll.user32

    async def start_listening(self):
        print("F8 - start/stop recording")
        print("F10 - screenshot")
        print("ESC - exit")

        vk_f8 = 0x77
        vk_f10 = 0x79
        vk_esc = 0x1B

        was_pressed_f8 = False
        was_pressed_f10 = False

        while True:
            if self.user32.GetAsyncKeyState(vk_esc) & 0x8000:
                break

            is_pressed_f8 = bool(self.user32.GetAsyncKeyState(vk_f8) & 0x8000)

            is_pressed_f10 = bool(self.user32.GetAsyncKeyState(vk_f10) & 0x8000)

            if is_pressed_f8 and not was_pressed_f8:
                if self.recorder.recording:
                    self.recorder.stop_recording()
                    asyncio.create_task(
                        asyncio.to_thread(transcribe, self.recorder.filename)
                    )

                else:
                    self.recorder.start_recording()

            if is_pressed_f10 and not was_pressed_f10:
                self.screenshot.create_screenshot()

            was_pressed_f8 = is_pressed_f8
            was_pressed_f10 = is_pressed_f10

            await asyncio.sleep(0.03)
