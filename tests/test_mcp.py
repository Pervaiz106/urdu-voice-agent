import asyncio
import json

import mcp_server


def test_tools_are_listed_with_safety_annotations():
    tools = {t.name: t for t in asyncio.run(mcp_server.server.list_tools())}
    assert tools["book_appointment"].annotations.destructive_hint is True
    assert tools["check_availability"].annotations.read_only_hint is True


def test_mcp_enforces_same_rules(open_day):
    def call(name, args):
        return json.loads(asyncio.run(mcp_server.server.call_tool(name, args)).content[0].text)
    assert call("book_appointment", {"name": "A", "phone": "03001234567", "service": "checkup",
                                     "date": open_day, "time": "10:00"})["ok"]
    assert not call("book_appointment", {"name": "B", "phone": "03111111111", "service": "checkup",
                                         "date": open_day, "time": "10:00"})["ok"]   # same slot
