"""Tools the agent can call. Thin wrappers over services.py; the docstrings and type hints
become the JSON schema the LLM sees, so they are written for the model."""
from typing import Literal

from langchain_core.tools import tool

from . import config, services

ServiceName = Literal["checkup", "scaling", "filling", "root_canal", "extraction"]
assert set(ServiceName.__args__) == set(config.SERVICES), "Keep ServiceName in sync with config.SERVICES"


@tool
def get_services() -> dict:
    """List the clinic's services and prices in PKR. Use for any question about services or cost."""
    return services.get_services()


@tool
def get_clinic_info(topic: str = "") -> dict:
    """Clinic facts: address, hours, parking, payment, insurance, aftercare_extraction,
    aftercare_scaling, emergency. Pass a topic, or leave empty for everything."""
    return services.get_clinic_info(topic)


@tool
def check_availability(date: str) -> dict:
    """List free 30-minute slots on a date (YYYY-MM-DD). Always check before suggesting times."""
    return services.check_availability(date)


@tool
def find_bookings(phone: str) -> dict:
    """Find a caller's upcoming bookings by Pakistani mobile number (e.g. 03001234567)."""
    return services.find_bookings(phone)


@tool
def book_appointment(name: str, phone: str, service: ServiceName, date: str, time: str) -> dict:
    """Book an appointment. date is YYYY-MM-DD, time is HH:MM (24-hour, on a 30-minute boundary).
    Call this as soon as you have all five details; the system asks the caller to confirm."""
    return services.book_appointment(name, phone, service, date, time)


@tool
def cancel_booking(booking_id: int, phone: str) -> dict:
    """Cancel a booking. Needs the booking ID and the phone number it was made with.
    The system asks the caller to confirm."""
    return services.cancel_booking(booking_id, phone)


@tool
def reschedule_booking(booking_id: int, phone: str, new_date: str, new_time: str) -> dict:
    """Move a booking to a new date (YYYY-MM-DD) and time (HH:MM). The system asks the caller to confirm."""
    return services.reschedule_booking(booking_id, phone, new_date, new_time)


@tool
def transfer_to_human(reason: str, phone: str = "") -> dict:
    """Hand the call to a staff member. Use for medical emergencies (severe pain, swelling, bleeding),
    complaints, billing disputes, or when the caller asks for a person."""
    return services.transfer_to_human(reason, phone)


ALL_TOOLS = [get_services, get_clinic_info, check_availability, find_bookings,
             book_appointment, cancel_booking, reschedule_booking, transfer_to_human]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

# Tools that change data. The graph will not run these without the caller's explicit "yes".
WRITE_TOOLS = {"book_appointment", "cancel_booking", "reschedule_booking"}
