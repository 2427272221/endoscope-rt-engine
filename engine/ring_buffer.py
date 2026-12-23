import threading


class OverwriteRingBuffer:
    """Fixed-capacity overwrite ring buffer with condition-based synchronization."""

    def __init__(self, capacity: int = 4):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._slots = [None] * capacity
        self._head = 0
        self._tail = 0
        self._count = 0
        self._closed = False
        self._condition = threading.Condition()
        self.overwritten_count = 0

    @property
    def closed(self):
        with self._condition:
            return self._closed

    @property
    def count(self):
        with self._condition:
            return self._count

    def put(self, item):
        if item is None:
            raise ValueError("item must not be None")
        with self._condition:
            if self._closed:
                raise RuntimeError("buffer is closed")
            if self._count == self.capacity:
                self._slots[self._head] = None
                self._head = (self._head + 1) % self.capacity
                self.overwritten_count += 1
            else:
                self._count += 1
            self._slots[self._tail] = item
            self._tail = (self._tail + 1) % self.capacity
            self._condition.notify_all()

    def get_latest(self, timeout=None):
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._count > 0 or self._closed, timeout
            ):
                return None
            if self._count == 0:
                return None
            latest_index = (self._tail - 1) % self.capacity
            item = self._slots[latest_index]
            discarded = self._count - 1
            for offset in range(self._count):
                self._slots[(self._head + offset) % self.capacity] = None
            self.overwritten_count += discarded
            self._head = self._tail
            self._count = 0
            self._condition.notify_all()
            return item

    def pop(self, timeout=None):
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._count > 0 or self._closed, timeout
            ):
                return None
            if self._count == 0:
                return None
            item = self._slots[self._head]
            self._slots[self._head] = None
            self._head = (self._head + 1) % self.capacity
            self._count -= 1
            self._condition.notify_all()
            return item

    pop_latest = get_latest

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
