from ollama import AsyncClient
from src.utils.decorators import time_checker_ttft
import asyncio
from src.transcription.transcriber import text_queue
from src.utils.screenshot import screenshot_queue


class Capri:
    def __init__(self):
        self.host = "http://localhost:11434"
        self.client = AsyncClient(host=self.host)
        self.filename = "response.txt"

    # @time_checker_ttft()
    # async def async_chat(self):
    # message = {"role": "user", "content": "Why is the sky blue?"}

    # return await self.client.chat(
    # model="qwen3-vl:4b", messages=[message], stream=True, think=False
    # )

    async def run(self):
        try:
            while True:
                text = await asyncio.to_thread(text_queue.get)
                message = {"role": "user", "content": text}
                response = await self.client.chat(
                    model="qwen2.5:3b", messages=[message], stream=True, think=False
                )
                async for chunk in response:
                    print(chunk["message"]["content"], end="", flush=True)

        except Exception as error:
            print(f"AI error: {error}")

    async def run_screenshot(self):
        try:
            while True:
                screen = await asyncio.to_thread(screenshot_queue.get)
                print(f"Получен скриншот: {screen}")
                message = {
                    "role": "user",
                    "content": "Если на скрине кодовая задача — ответь полным рабочим кодом, без комментариев и пояснений внутри кода. Если в коде на экране есть ошибка, устрани её и отдай уже исправленный код. После кода отдельно укажи, в чём была ошибка и как ты её устранил. Если ошибок нет, после кода ничего не добавляй. Если это не код, а схема или другой вопрос — ответь коротко по пунктам, каждый с «- ».",
                    "images": [screen],
                }
                print("Отправляю изображение в qwen3-vl...")
                response = await self.client.chat(
                    model="qwen3-vl:4b", messages=[message], stream=True, think=False
                )
                async for chunk in response:
                    print(chunk["message"]["content"], end="", flush=True)
        except Exception as error:
            print(f"AI error: {error}")
