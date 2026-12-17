import time
from functools import wraps
from src.audio.recorder import Recorder


def time_checker_ttft():
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            ttft = None
            start_time = time.perf_counter()
            stream = await func(*args, **kwargs)

            async for i in stream:
                content = i["message"].get("content", "")

                if content.strip() and ttft is None:
                    ttft = time.perf_counter()
                    print(f"\nTTFT: {ttft - start_time:.4f} sec\n")
                yield i

        return wrapper

    return decorator


# def queue_getter():
# def decorator(func):
# @wraps(func):
# async def wrapper(*args,**kwargs):
# Recorder.callback()
