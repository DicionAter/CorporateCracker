import queue
import sys
from pathlib import Path

from PIL import ImageGrab

screenshot_queue = queue.Queue()


def _active_window_bbox():
    """Окно под оверлеем, а не весь рабочий стол с обоями."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width < 480 or height < 320:
        return None
    return (rect.left, rect.top, rect.right, rect.bottom)


def _shot_path() -> Path:
    if getattr(sys, "frozen", False):
        folder = Path(sys.executable).parent
    else:
        folder = Path(__file__).resolve().parents[2]
    return folder / "my_screenshot.png"


class Screenshot:
    def __init__(self):
        self.screenshot = None
        self.path = str(_shot_path())

    def create_screenshot(self):
        image = ImageGrab.grab(bbox=_active_window_bbox(), all_screens=True)
        image.thumbnail((1600, 1600))
        destination = Path(self.path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="PNG")
        self.screenshot = image
        screenshot_queue.put(str(destination))
        return str(destination)
