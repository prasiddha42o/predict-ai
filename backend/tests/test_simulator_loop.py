"""The live simulator must survive anything a single tick can throw at it."""

from __future__ import annotations

import asyncio

from app import ws
from app.ml.registry import get_registry


class _FakeSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_text(self, text: str) -> None:
        self.sent.append(text)
        await asyncio.sleep(0)


class _JoinsDuringSend(_FakeSocket):
    """Simulates a client connecting while a broadcast is mid-flight."""

    async def send_text(self, text: str) -> None:
        ws.manager._connections.add(_FakeSocket())
        await super().send_text(text)


class _Dead(_FakeSocket):
    async def send_text(self, text: str) -> None:
        raise RuntimeError("socket closed")


def _reset_manager(*sockets) -> None:
    ws.manager._connections.clear()
    ws.manager._connections.update(sockets)


def test_broadcast_tolerates_connections_changing_mid_send():
    _reset_manager(_JoinsDuringSend())
    asyncio.run(ws.manager.broadcast({"hello": 1}))  # used to raise RuntimeError
    assert len(ws.manager._connections) == 2
    _reset_manager()


def test_broadcast_drops_dead_sockets_and_still_reaches_live_ones():
    live, dead = _FakeSocket(), _Dead()
    _reset_manager(live, dead)
    asyncio.run(ws.manager.broadcast({"hello": 1}))
    assert live.sent and dead not in ws.manager._connections
    _reset_manager()


def test_one_failing_machine_does_not_stop_the_rest(client, monkeypatch):
    ids = [
        client.post("/machines", json={"name": f"M{i}", "machine_type": "milling",
                                       "quality_type": "L"}).json()["id"]
        for i in range(3)
    ]
    ws._sim_states.clear()

    real_get = ws._get_sim_state

    def flaky(machine, db=None):
        if machine.id == ids[0]:
            raise FileNotFoundError("data missing for this machine")
        return real_get(machine, db)

    monkeypatch.setattr(ws, "_get_sim_state", flaky)
    sock = _FakeSocket()
    _reset_manager(sock)

    ok = asyncio.run(ws.run_simulator_tick(get_registry()))

    assert ok == 2
    assert len(sock.sent) == 2
    # the healthy machines were actually scored and persisted
    for mid in ids[1:]:
        assert len(client.get(f"/machines/{mid}/predictions").json()) == 1
    _reset_manager()


def test_simulator_loop_keeps_running_after_a_tick_raises(monkeypatch):
    calls = 0

    async def exploding_tick(registry):
        nonlocal calls
        calls += 1
        raise RuntimeError("database went away")

    monkeypatch.setattr(ws, "run_simulator_tick", exploding_tick)
    monkeypatch.setattr(ws.settings, "simulator_interval_seconds", 0.01)
    _reset_manager(_FakeSocket())

    async def run_briefly():
        task = asyncio.create_task(ws.simulator_loop())
        await asyncio.sleep(0.2)
        assert not task.done(), "simulator task died"
        task.cancel()

    asyncio.run(run_briefly())
    assert calls >= 3
    _reset_manager()
