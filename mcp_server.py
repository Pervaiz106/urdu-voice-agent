"""MCP server exposing the clinic's booking tools to any MCP client (Claude Desktop, IDEs, other agents).

It calls the same services.py functions as the voice agent, so every channel enforces the same rules.
Write tools are annotated as destructive, so MCP clients ask their user for approval before running them.

  python mcp_server.py                      # stdio (for Claude Desktop and most clients)
  python mcp_server.py --http               # streamable HTTP on http://127.0.0.1:8001/mcp
"""
import sys

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from app import services

server = MCPServer(
    name="clinic-booking",
    instructions="Book, reschedule and cancel appointments at Shifa Dental Clinic, Lahore. "
                 "Dates are YYYY-MM-DD, times HH:MM (24h, 30-minute slots). Phone numbers are Pakistani mobiles.",
)
READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)


@server.tool(annotations=READ)
def get_services() -> dict:
    """List services and prices in PKR."""
    return services.get_services()


@server.tool(annotations=READ)
def get_clinic_info(topic: str = "") -> dict:
    """Clinic facts: address, hours, parking, payment, insurance, aftercare, emergency."""
    return services.get_clinic_info(topic)


@server.tool(annotations=READ)
def check_availability(date: str) -> dict:
    """Free 30-minute slots on a date (YYYY-MM-DD)."""
    return services.check_availability(date)


@server.tool(annotations=READ)
def find_bookings(phone: str) -> dict:
    """Upcoming bookings for a Pakistani mobile number."""
    return services.find_bookings(phone)


@server.tool(annotations=WRITE)
def book_appointment(name: str, phone: str, service: str, date: str, time: str) -> dict:
    """Book an appointment. service: checkup, scaling, filling, root_canal or extraction."""
    return services.book_appointment(name, phone, service, date, time)


@server.tool(annotations=WRITE)
def cancel_booking(booking_id: int, phone: str) -> dict:
    """Cancel a booking (needs the phone number it was made with)."""
    return services.cancel_booking(booking_id, phone)


@server.tool(annotations=WRITE)
def reschedule_booking(booking_id: int, phone: str, new_date: str, new_time: str) -> dict:
    """Move a booking to a new date and time."""
    return services.reschedule_booking(booking_id, phone, new_date, new_time)


if __name__ == "__main__":
    if "--http" in sys.argv:
        server.run(transport="streamable-http", host="127.0.0.1", port=8001)
    else:
        server.run()
