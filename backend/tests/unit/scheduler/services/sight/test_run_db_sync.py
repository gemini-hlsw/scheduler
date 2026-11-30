import asyncio
import threading

import pytest

from scheduler.services.sight.database import connection


@pytest.fixture
def engine_loop(monkeypatch):
    """An event loop running in its own thread, set as the engine's loop (like the server's)."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(connection, "_engine_loop", loop)
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.close()


async def _current_loop():
    return asyncio.get_running_loop()


def test_runs_on_the_engine_loop_from_a_worker_thread(engine_loop):
    """Every run uses the loop that owns the pooled connections, never a throwaway one."""
    for _ in range(3):
        assert connection.run_db_sync(_current_loop()) is engine_loop


def test_runs_on_a_new_loop_when_the_engine_loop_is_not_running(monkeypatch):
    stopped = asyncio.new_event_loop()
    stopped.close()
    monkeypatch.setattr(connection, "_engine_loop", stopped)
    monkeypatch.setattr(connection, "_engine", None)
    loop = connection.run_db_sync(_current_loop())
    assert loop is not stopped
    assert loop.is_closed()
