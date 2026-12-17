"""Локальное распознавание Whisper и потоковые ответы Gemini."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

_whisper = None
_model_lock = threading.Lock()


def warmup_whisper() -> None:
    global _whisper
    with _model_lock:
        if _whisper is None:
            from faster_whisper import WhisperModel

            _whisper = WhisperModel("small", device="cpu", compute_type="int8")


def transcribe_wav(path: str) -> str:
    return _transcribe(path, live=False)


def transcribe_live(samples) -> str:
    """Моно 16 кГц, паузы уже выделены локальным детектором речи."""
    return _transcribe(samples, live=True)


def _transcribe(audio, *, live: bool) -> str:
    from faster_whisper.vad import VadOptions

    warmup_whisper()
    segments, _info = _whisper.transcribe(
        audio,
        language="ru",
        beam_size=1 if live else 5,
        temperature=0.0 if live else (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        vad_filter=not live,
        vad_parameters=VadOptions(min_silence_duration_ms=500, speech_pad_ms=400),
        word_timestamps=False,
        condition_on_previous_text=False,
        initial_prompt="Разговор на русском.",
    )
    return " ".join(
        segment.text.strip() for segment in segments if segment.text.strip()
    )


def _message_parts(chunk) -> tuple[str, str]:
    message = (
        chunk.get("message", chunk)
        if isinstance(chunk, dict)
        else getattr(chunk, "message", chunk)
    )
    if isinstance(message, dict):
        return message.get("content") or "", message.get("thinking") or ""
    return getattr(message, "content", None) or "", getattr(
        message, "thinking", None
    ) or ""


def _chunk_text(chunk) -> str:
    content, thinking = _message_parts(chunk)
    return content or thinking


_TEXT_PROMPT = (
    "Ты отвечаешь на реплику собеседника на русском и помнишь предыдущие реплики. "
    "Пиши только пунктами: каждый пункт с новой строки и начинается с «- ». "
    "В пункте одна мысль и одно-два предложения, не одно слово. "
    "Сначала суть, потом отличия, потом зачем это нужно. "
    "Для программирования называй механизм: что можно менять, что нельзя, "
    "что можно класть в множество или словарь и почему. "
    "Пример, если он нужен, ставь отдельным пунктом. "
    "Без вступления, без заключения и без сплошных абзацев."
)

_IMAGE_PROMPT = """Ты — интеллектуальный ассистент для анализа содержимого экрана компьютера.
Твоя задача — внимательно изучить скриншот и помочь пользователю с тем,
что отображено на экране.

ОБЩИЕ ПРАВИЛА:
- Анализируй содержимое рабочего окна, игнорируя обои рабочего стола,
  панель задач и посторонние элементы интерфейса.
- Учитывай весь видимый контекст: текст, код, ошибки, изображения,
  таблицы, графики, схемы и интерфейс программ.
- Не придумывай информацию, которой нет на скриншоте.
- Если текст или часть изображения нечитаемы, честно укажи на это.
- Отвечай на русском языке, если пользователь явно не использует другой язык.
- Будь кратким, точным и информативным. Не добавляй лишнюю теорию.

РАБОТА С ПРОГРАММНЫМ КОДОМ:
1. Если на экране представлена задача по программированию:
   - Определи требования задачи.
   - Напиши полное рабочее решение.
   - Учитывай язык программирования и используемые технологии.
   - Не оставляй TODO, заглушки и пропущенные части кода.
   - По возможности учитывай обработку ошибок и граничные случаи.
   - Выводи код без комментариев и пояснений внутри него.

2. Если на экране уже есть написанный код:
   - Внимательно проанализируй его.
   - Если есть ошибки, исправь их и предоставь полный исправленный код.
   - Если пользователь явно просит доработку, реализуй её.
   - Если код корректен, не переписывай его без необходимости.
     Кратко объясни, что он делает и как работает.

3. Если ошибка находится в терминале или консоли:
   - Определи причину ошибки.
   - Предложи конкретное исправление.
   - Если возможно, предоставь готовую команду или исправленный код.

РАБОТА С ДРУГИМ СОДЕРЖИМЫМ:
- Если это математическая задача — реши её с объяснением основных шагов.
- Если это текст — проанализируй, исправь или объясни его содержание.
- Если это таблица — проанализируй данные и выдели важные значения.
- Если это схема или диаграмма — объясни её структуру и взаимосвязи.
- Если это интерфейс программы — объясни, что на нём происходит,
  и подскажи, как выполнить необходимое действие.
- Если это вопрос или учебный материал — дай точный ответ
  с кратким объяснением.
- Если это изображение без текста — опиши его содержимое
  и важные детали.

ФОРМАТ ОТВЕТА:

Если предоставляешь или исправляешь код:
1. Сначала выведи полный код в блоке кода.
2. После кода кратко объясни, что было исправлено или реализовано,
   если изменения действительно были.
3. Если код уже корректен и исправления не требуются,
   объясни его назначение и принцип работы.

Если код не требуется:
- Используй короткие структурированные пункты.
- При необходимости приводи команды, формулы и примеры.
- Не используй длинные вступления.

ВАЖНО:
Не пытайся автоматически переписывать всё содержимое экрана.
Сначала определи, какая именно помощь требуется исходя из контекста.
При недостатке информации не выдумывай недостающие условия."""


def _config_path() -> Path:
    """Путь к пользовательским настройкам, независимо от расположения EXE."""
    app_data = os.getenv("APPDATA")

    if app_data:
        directory = Path(app_data) / "CorporateCracker"
    else:
        directory = Path.home() / ".corporatecracker"

    directory.mkdir(parents=True, exist_ok=True)
    return directory / "config.json"


def save_api_key(key: str) -> None:
    key = key.strip()

    if not key:
        raise ValueError("API Key не может быть пустым")
    if not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("Вставь только ключ, без пробелов или переносов строк.")

    path = _config_path()
    temp_path = path.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps({"api_key": key}, ensure_ascii=False, indent=4), encoding="utf-8"
    )
    temp_path.replace(path)


def _api_key() -> str:
    path = _config_path()

    if path.is_file():
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            key = config.get("api_key") if isinstance(config, dict) else None

            if isinstance(key, str) and key.strip():
                return key.strip()
        except (ValueError, OSError):
            pass

    # Резервный вариант — старый .env
    candidates = []

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend(
            (
                exe_dir / ".env",
                exe_dir / "src" / ".env",
            )
        )
        if exe_dir.parent.name == "dist":
            candidates.append(exe_dir.parent.parent / "src" / ".env")
        elif exe_dir.name == "dist":
            candidates.append(exe_dir.parent / "src" / ".env")
    else:
        root = Path(__file__).resolve().parents[2]
        candidates.extend((root / "src" / ".env", root / ".env"))

    candidates.extend((Path.cwd() / "src" / ".env", Path.cwd() / ".env"))

    for env_path in candidates:
        if not env_path.is_file():
            continue

        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            name, value = line.split("=", 1)

            if name.strip() == "API_KEY":
                key = value.strip().strip('"').strip("'")
                if key:
                    return key

    raise RuntimeError("Укажи ключ Gemini в настройках (Ctrl+Shift+K).")


def _gemini_parts(data: dict):
    for candidate in data.get("candidates") or []:
        content = candidate.get("content") or {}
        for part in content.get("parts") or []:
            if part.get("thought"):
                continue
            text = part.get("text")
            if text:
                yield text


_GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash")


class _RetryModel(RuntimeError):
    """Запрос можно повторить с резервной моделью до начала ответа."""


def _gemini_once(model: str, contents: list[dict], system: str, max_tokens: int):
    import json
    import urllib.error
    import urllib.request

    body = json.dumps(
        {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": _api_key(),
        },
        method="POST",
    )
    try:
        response = urllib.request.urlopen(request, timeout=45)
    except urllib.error.HTTPError as error:
        reason = {
            400: "проверь ключ и параметры запроса",
            403: "проверь доступ к модели и ключ (Ctrl+Shift+K)",
            404: "модель недоступна для этого проекта или версии API",
            429: "достигнут лимит запросов. Проверь квоту в AI Studio",
            503: "сервис временно недоступен",
        }.get(error.code, "не удалось получить ответ")
        error_type = _RetryModel if error.code in (404, 503) else RuntimeError
        raise error_type(f"Gemini {error.code} ({model}): {reason}") from error
    except TimeoutError as error:
        raise _RetryModel(f"Gemini {model}: нет ответа за 45 секунд") from error
    with response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            yield from _gemini_parts(json.loads(payload))


def _gemini_stream(contents: list[dict], system: str, max_tokens: int):
    for index, model in enumerate(_GEMINI_MODELS):
        try:
            yielded = False
            for piece in _gemini_once(model, contents, system, max_tokens):
                yielded = True
                yield piece
            if not yielded:
                raise RuntimeError(f"Gemini {model}: пустой ответ")
            return
        except (_RetryModel, TimeoutError):
            if yielded or index == len(_GEMINI_MODELS) - 1:
                raise


def stream_text(history: list[dict]):
    # yield from _stream_text_ollama(history)
    contents = [
        {
            "role": "model" if item.get("role") == "assistant" else "user",
            "parts": [{"text": item.get("content") or ""}],
        }
        for item in history
        if (item.get("content") or "").strip()
    ]
    yield from _gemini_stream(contents, _TEXT_PROMPT, max_tokens=2048)


def _stream_text_ollama(history: list[dict]):
    """Локальная модель выключена. Верни yield в stream_text, чтобы включить её снова."""
    from ollama import Client

    client = Client(host="http://localhost:11434", timeout=600)
    stream = client.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "system", "content": _TEXT_PROMPT},
            *history,
        ],
        stream=True,
        think=False,
        keep_alive=-1,
        options={"temperature": 0.5, "num_predict": 900, "num_ctx": 8192},
    )
    for chunk in stream:
        text = _chunk_text(chunk)
        if text:
            yield text


def _image_bytes(path: Path) -> bytes:
    from io import BytesIO

    from PIL import Image

    image = Image.open(path)
    image.thumbnail((1600, 1600))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def stream_image(image_path: str):
    # yield from _stream_image_ollama(image_path)
    import base64

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Скриншот не найден: {path}")
    encoded = base64.b64encode(_image_bytes(path)).decode("ascii")
    contents = [
        {
            "role": "user",
            "parts": [
                {"text": _IMAGE_PROMPT},
                {"inlineData": {"mimeType": "image/png", "data": encoded}},
            ],
        }
    ]
    yield from _gemini_stream(contents, _IMAGE_PROMPT, max_tokens=4096)


def _stream_image_ollama(image_path: str):
    """Локальная vision-модель выключена. Верни yield в stream_image, чтобы включить её снова."""
    from ollama import Client

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Скриншот не найден: {path}")
    client = Client(host="http://localhost:11434", timeout=600)
    image = _image_bytes(path)
    last_error = None
    for penalty in (1.05, 1.35):
        yielded = False
        try:
            stream = client.chat(
                model="qwen3-vl:4b",
                messages=[
                    {
                        "role": "user",
                        "content": _IMAGE_PROMPT,
                        "images": [image],
                    },
                ],
                stream=True,
                think=False,
                options={
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "num_predict": 1400,
                    "repeat_penalty": penalty,
                    "repeat_last_n": 128,
                    "frequency_penalty": 0.05,
                },
            )
            for chunk in stream:
                content, thinking = _message_parts(chunk)
                text = (
                    (content or thinking).replace("<think>", "").replace("</think>", "")
                )
                if text:
                    yielded = True
                    yield text
            return
        except Exception as error:
            last_error = error
            stuck = "repeat" in str(error).lower()
            if yielded and stuck:
                yield "\n[ответ оборвался: модель начала повторять одно и то же]\n"
                return
            if not stuck:
                raise
    raise last_error
