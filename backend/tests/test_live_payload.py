"""What the dashboard receives: live ticks carry explanations; alerts name their machine."""

from __future__ import annotations

import asyncio
import json

from app import ws
from app.ml.registry import get_registry


class _Socket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))


def test_live_ticks_include_explanation_prediction_id_and_cycle(client):
    mill = client.post("/machines", json={"name": "Mill A", "machine_type": "milling",
                                          "quality_type": "L"}).json()["id"]
    eng = client.post(
        "/machines", json={"name": "Engine A", "machine_type": "turbofan"}
    ).json()["id"]
    ws._sim_states.clear()
    sock = _Socket()
    ws.manager._connections.clear()
    ws.manager._connections.add(sock)
    try:
        asyncio.run(ws.run_simulator_tick(get_registry()))
    finally:
        ws.manager._connections.clear()
        ws._sim_states.clear()

    by_id = {m["machine_id"]: m for m in sock.sent}
    mill_tick, eng_tick = by_id[mill], by_id[eng]

    assert mill_tick["prediction"]["explanation"]["failure_drivers"]
    assert mill_tick["cycle"] is None
    stored = client.get(f"/machines/{mill}/predictions").json()[-1]
    assert mill_tick["prediction"]["id"] == stored["id"]
    assert mill_tick["prediction"]["explanation"] == stored["explanation"]

    assert isinstance(eng_tick["cycle"], int)
    assert "note" in eng_tick["prediction"]["explanation"]  # warm-up explanation


def test_alerts_carry_the_machine_name(client):
    mid = client.post("/machines", json={"name": "Press #7", "machine_type": "milling",
                                         "quality_type": "L"}).json()["id"]
    client.post(f"/machines/{mid}/score", json={
        "air_temp_k": 302.5, "process_temp_k": 312.0, "rotational_speed_rpm": 1350,
        "torque_nm": 62.0, "tool_wear_min": 220,
    })
    alerts = client.get("/alerts").json()
    assert alerts and all(a["machine_name"] == "Press #7" for a in alerts)
