from faster_whisper import WhisperModel
import queue

text_queue = queue.Queue()

model = WhisperModel("tiny", device="cpu", compute_type="int8")


def transcribe(jfk_path):
    segments, info = model.transcribe(jfk_path, word_timestamps=True)

    result = " ".join(segment.text.strip() for segment in segments)

    text_queue.put(result)

    print(result)
    return result
