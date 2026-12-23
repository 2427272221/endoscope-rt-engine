import threading
import time
import unittest

from engine.ring_buffer import OverwriteRingBuffer


class RingBufferBasicsTests(unittest.TestCase):
    def test_capacity_must_be_positive(self):
        with self.assertRaises(ValueError):
            OverwriteRingBuffer(0)
        with self.assertRaises(ValueError):
            OverwriteRingBuffer(-1)

    def test_put_overwrites_oldest_and_increments_count(self):
        buffer = OverwriteRingBuffer(capacity=3)
        for value in range(1, 5):
            buffer.put(value)
        self.assertEqual(buffer.count, 3)
        self.assertEqual(buffer.overwritten_count, 1)
        self.assertEqual([buffer.pop() for _ in range(3)], [2, 3, 4])

    def test_repeated_overwrite_counts(self):
        buffer = OverwriteRingBuffer(capacity=3)
        for value in range(1, 11):
            buffer.put(value)
        self.assertEqual(buffer.overwritten_count, 7)
        self.assertEqual([buffer.pop() for _ in range(3)], [8, 9, 10])

    def test_get_latest_returns_newest_and_counts_discarded(self):
        buffer = OverwriteRingBuffer(capacity=3)
        for value in (1, 2, 3):
            buffer.put(value)
        self.assertEqual(buffer.get_latest(timeout=1.0), 3)
        self.assertEqual(buffer.overwritten_count, 2)
        self.assertEqual(buffer.count, 0)
        buffer.put(4)
        self.assertEqual(buffer.get_latest(timeout=1.0), 4)
        self.assertEqual(buffer.overwritten_count, 2)

    def test_pop_latest_alias(self):
        buffer = OverwriteRingBuffer(capacity=2)
        buffer.put("a")
        buffer.put("b")
        self.assertEqual(buffer.pop_latest(timeout=1.0), "b")
        self.assertEqual(buffer.overwritten_count, 1)

    def test_get_latest_timeout_on_empty_buffer(self):
        buffer = OverwriteRingBuffer(capacity=2)
        self.assertIsNone(buffer.get_latest(timeout=0.05))
        self.assertFalse(buffer.closed)
        self.assertEqual(buffer.overwritten_count, 0)

    def test_pop_is_fifo(self):
        buffer = OverwriteRingBuffer(capacity=3)
        for value in (1, 2, 3):
            buffer.put(value)
        self.assertEqual([buffer.pop(), buffer.pop(), buffer.pop()], [1, 2, 3])
        self.assertIsNone(buffer.pop(timeout=0.05))

    def test_put_none_is_rejected(self):
        buffer = OverwriteRingBuffer(capacity=2)
        with self.assertRaises(ValueError):
            buffer.put(None)

    def test_put_after_close_raises(self):
        buffer = OverwriteRingBuffer(capacity=2)
        buffer.close()
        with self.assertRaises(RuntimeError):
            buffer.put(1)

    def test_close_is_idempotent(self):
        buffer = OverwriteRingBuffer(capacity=2)
        buffer.close()
        buffer.close()
        self.assertTrue(buffer.closed)

    def test_close_keeps_pending_frames_until_drained(self):
        buffer = OverwriteRingBuffer(capacity=3)
        buffer.put(1)
        buffer.put(2)
        buffer.close()
        self.assertEqual(buffer.get_latest(timeout=1.0), 2)
        self.assertIsNone(buffer.get_latest(timeout=1.0))
        self.assertEqual(buffer.overwritten_count, 1)


class RingBufferThreadingTests(unittest.TestCase):
    def test_blocked_get_latest_wakes_on_put(self):
        buffer = OverwriteRingBuffer(capacity=2)
        result = {}

        def consumer():
            result["value"] = buffer.get_latest(timeout=5.0)

        thread = threading.Thread(target=consumer)
        thread.start()
        time.sleep(0.05)
        buffer.put("frame")
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["value"], "frame")

    def test_close_wakes_blocked_get_latest(self):
        buffer = OverwriteRingBuffer(capacity=2)
        result = {}

        def consumer():
            result["value"] = buffer.get_latest(timeout=10.0)

        thread = threading.Thread(target=consumer)
        thread.start()
        time.sleep(0.05)
        buffer.close()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(result["value"])

    def test_close_wakes_blocked_pop(self):
        buffer = OverwriteRingBuffer(capacity=2)
        result = {}

        def consumer():
            result["value"] = buffer.pop(timeout=10.0)

        thread = threading.Thread(target=consumer)
        thread.start()
        time.sleep(0.05)
        buffer.close()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(result["value"])

    def test_concurrent_put_and_get_latest_conserves_frames(self):
        total = 500
        buffer = OverwriteRingBuffer(capacity=4)
        consumed = []
        errors = []

        def producer():
            try:
                for value in range(total):
                    buffer.put(value)
            except BaseException as exc:
                errors.append(exc)
            finally:
                buffer.close()

        def consumer():
            try:
                while True:
                    item = buffer.get_latest(timeout=0.1)
                    if item is None:
                        if buffer.closed:
                            break
                        continue
                    consumed.append(item)
            except BaseException as exc:
                errors.append(exc)

        producer_thread = threading.Thread(target=producer)
        consumer_thread = threading.Thread(target=consumer)
        producer_thread.start()
        consumer_thread.start()
        producer_thread.join(timeout=5.0)
        consumer_thread.join(timeout=5.0)
        self.assertFalse(producer_thread.is_alive())
        self.assertFalse(consumer_thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(consumed) + buffer.overwritten_count, total)
        self.assertEqual(buffer.count, 0)

    def test_multiple_producers_conserve_frames(self):
        producers_count = 3
        per_producer = 200
        total = producers_count * per_producer
        buffer = OverwriteRingBuffer(capacity=4)
        consumed = []
        errors = []
        lock = threading.Lock()
        remaining = [producers_count]

        def producer(start):
            try:
                for value in range(start, start + per_producer):
                    buffer.put(value)
            except BaseException as exc:
                with lock:
                    errors.append(exc)
            finally:
                with lock:
                    remaining[0] -= 1
                    if remaining[0] == 0:
                        buffer.close()

        def consumer():
            try:
                while True:
                    item = buffer.get_latest(timeout=0.1)
                    if item is None:
                        if buffer.closed:
                            break
                        continue
                    consumed.append(item)
            except BaseException as exc:
                with lock:
                    errors.append(exc)

        producer_threads = [
            threading.Thread(target=producer, args=(index * per_producer,))
            for index in range(producers_count)
        ]
        consumer_thread = threading.Thread(target=consumer)
        for thread in producer_threads:
            thread.start()
        consumer_thread.start()
        for thread in producer_threads:
            thread.join(timeout=5.0)
            self.assertFalse(thread.is_alive())
        consumer_thread.join(timeout=5.0)
        self.assertFalse(consumer_thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(consumed) + buffer.overwritten_count, total)


if __name__ == "__main__":
    unittest.main()
