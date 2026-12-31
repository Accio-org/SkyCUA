"""Bounded process-local pixel caches shared by the serving routes."""

import hashlib
import threading
from collections import OrderedDict

from PIL import Image


def image_key(image):
    # Pillow detaches a readonly core before edits (paste, putpixel, draw).
    # Never trust metadata from an encoded image or an arbitrary mutable PIL input.
    if image.readonly and hasattr(image, "_cua_pixel_key"):
        return image._cua_pixel_key
    return image.mode, image.size, hashlib.sha256(image.tobytes()).digest()


class PixelCache:
    """Keep cache-owned pixels private. Compute misses outside the LRU lock."""

    def __init__(self, capacity, max_bytes):
        if capacity < 0 or max_bytes < 0:
            raise ValueError("Negative image cache limit")
        self.capacity, self.max_bytes = capacity, max_bytes
        self.entries = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = self.nbytes = 0

    @staticmethod
    def _bytes(image):
        # Pillow stores RGB in four bytes per pixel.
        return image.width * image.height * 4

    def get(self, key, create, *, read_only=False):
        with self.lock:
            image = self.entries.get(key)
            if image is None:
                self.misses += 1
            else:
                self.hits += 1
                self.entries.move_to_end(key)
        if image is None:
            image = create()
            size = self._bytes(image)
            if not self.capacity or size > self.max_bytes:
                return image
            with self.lock:
                if key not in self.entries:
                    self.entries[key] = image
                    self.nbytes += size
                    while len(self.entries) > self.capacity or self.nbytes > self.max_bytes:
                        self.nbytes -= self._bytes(self.entries.popitem(last=False)[1])
        # Only internal history rendering may borrow the immutable core. Each
        # wrapper owns its metadata. Pillow detaches the core on standard edits.
        # External callers always receive independently allocated pixels.
        result = image._new(image.im) if read_only else image.copy()
        result.readonly = 1
        result._cua_pixel_key = key
        return result


class HistoryResizeCache(PixelCache):
    def __init__(self, capacity=128, max_bytes=384 << 20):
        super().__init__(capacity, max_bytes)

    def resize(self, image, size):
        key = ("lanczos", image_key(image), tuple(size))
        return self.get(key, lambda: image.resize(size, Image.Resampling.LANCZOS))
