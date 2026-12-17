import asyncio

from src.audio.recorder import Recorder
from src.utils.screenshot import Screenshot
from src.hotkeys.hotkey_manager import Keyboards
from src.ai.ai_manager import Capri
from src.transcription.transcriber import transcribe, text_queue


async def main():
    recorder = Recorder()
    screenshot = Screenshot()

    keyboards = Keyboards(recorder, screenshot)
    capri = Capri()

    ai_task_chat = asyncio.create_task(capri.run())
    ai_task_screen = asyncio.create_task(capri.run_screenshot())
    try:
        await keyboards.start_listening()
    finally:
        ai_task_chat.cancel()
        ai_task_screen.cancel()
        await asyncio.gather(ai_task_chat, return_exceptions=True)
        await asyncio.gather(ai_task_screen, return_exceptions=True)
        recorder.close()


if __name__ == "__main__":
    asyncio.run(main())
