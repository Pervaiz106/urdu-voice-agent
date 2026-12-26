"""Business logic: the single source of truth for what is allowed.
The LangGraph agent, the REST API and the MCP server all call these functions,
so every channel enforces the same rules. The LLM can be wrong; this code can't let it."""
import re
import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import config, db


def now() -> datetime:
    return datetime.now(ZoneInfo(config.TIMEZONE))


# ---------- validation ----------

def normalize_phone(raw: str) -> str | None:
    """Accept 03001234567, 0300-1234567, +92 300 1234567, 923001234567 → 03001234567."""
    digits = re.sub(r"\D", "", str(raw or ""))
    if digits.startswith("92") and len(digits) == 12:
        digits = "0" + digits[2:]
    return digits if re.fullmatch(r"03\d{9}", digits) else None


def all_slots() -> list[str]:
    slots, t = [], datetime(2000, 1, 1, config.OPEN_HOUR)
    while t < datetime(2000, 1, 1, config.CLOSE_HOUR):
        slots.append(t.strftime("%H:%M"))
        t += timedelta(minutes=config.SLOT_MINUTES)
    return slots


def check_date(date: str) -> str | None:
    """Return an error message, or None if the date is bookable."""
    try:
        d = datetime.strptime(date, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return "Date must be in YYYY-MM-DD format."
    today = now().date()
    if d < today:
        return "That date is in the past."
    if d > today + timedelta(days=config.MAX_DAYS_AHEAD):
        return f"Bookings are only open {config.MAX_DAYS_AHEAD} days ahead."
    if d.weekday() in config.CLOSED_WEEKDAYS:
        return "The clinic is closed on that day (Sunday)."
    return None


def free_slots(date: str) -> list[str]:
    taken = {r["time"] for r in db.query(
        "SELECT time FROM bookings WHERE date=? AND status='confirmed'", (date,))}
    slots = [s for s in all_slots() if s not in taken]
    if date == now().strftime("%Y-%m-%d"):
        cutoff = (now() + timedelta(minutes=30)).strftime("%H:%M")
        slots = [s for s in slots if s > cutoff]
    return slots


def _owned_booking(booking_id, phone) -> tuple[dict | None, str | None]:
    """Only the caller whose phone matches can change a booking."""
    try:
        rows = db.query("SELECT * FROM bookings WHERE id=?", (int(booking_id),))
    except (TypeError, ValueError):
        rows = []
    b = rows[0] if rows else None
    if not b or b["status"] != "confirmed" or b["phone"] != normalize_phone(phone):
        return None, "No confirmed booking found with that ID and phone number."
    return b, None


# ---------- read operations ----------

def get_services() -> dict:
    return {"ok": True, "services": config.SERVICES}


def get_clinic_info(topic: str = "") -> dict:
    topic = (topic or "").lower()
    matches = {k: v for k, v in config.CLINIC_INFO.items() if topic and (topic in k or k in topic)}
    return {"ok": True, "info": matches or config.CLINIC_INFO}


def check_availability(date: str) -> dict:
    if err := check_date(date):
        return {"ok": False, "error": err}
    slots = free_slots(date)
    return {"ok": True, "date": date, "free_slots": slots, "count": len(slots)}


def find_bookings(phone: str) -> dict:
    phone_n = normalize_phone(phone)
    if not phone_n:
        return {"ok": False, "error": "Invalid Pakistani mobile number. Expected 11 digits starting with 03."}
    rows = db.query("SELECT id, name, service, date, time FROM bookings "
                    "WHERE phone=? AND status='confirmed' ORDER BY date, time", (phone_n,))
    return {"ok": True, "bookings": rows}


# ---------- write operations (the agent must get the caller's confirmation first) ----------

def book_appointment(name: str, phone: str, service: str, date: str, time: str) -> dict:
    phone_n = normalize_phone(phone)
    if not (name or "").strip():
        return {"ok": False, "error": "Caller's name is required."}
    if not phone_n:
        return {"ok": False, "error": "Invalid Pakistani mobile number. Expected 11 digits starting with 03."}
    if service not in config.SERVICES:
        return {"ok": False, "error": f"Unknown service. Valid: {list(config.SERVICES)}"}
    if err := check_date(date):
        return {"ok": False, "error": err}
    if time not in free_slots(date):
        return {"ok": False, "error": "That slot is not available.", "free_slots": free_slots(date)[:6]}
    try:
        booking_id = db.execute("INSERT INTO bookings(name, phone, service, date, time) VALUES (?,?,?,?,?)",
                                (name.strip(), phone_n, service, date, time))
    except sqlite3.IntegrityError:  # someone else took the slot a moment ago
        return {"ok": False, "error": "That slot was just taken.", "free_slots": free_slots(date)[:6]}
    return {"ok": True, "booking_id": booking_id, "name": name.strip(), "service": service,
            "date": date, "time": time, "price_pkr": config.SERVICES[service]["price_pkr"]}


def cancel_booking(booking_id: int, phone: str) -> dict:
    b, err = _owned_booking(booking_id, phone)
    if err:
        return {"ok": False, "error": err}
    db.execute("UPDATE bookings SET status='cancelled' WHERE id=?", (b["id"],))
    return {"ok": True, "cancelled_booking_id": b["id"]}


def reschedule_booking(booking_id: int, phone: str, new_date: str, new_time: str) -> dict:
    b, err = _owned_booking(booking_id, phone)
    if err:
        return {"ok": False, "error": err}
    if err := check_date(new_date):
        return {"ok": False, "error": err}
    if new_time not in free_slots(new_date):
        return {"ok": False, "error": "That slot is not available.", "free_slots": free_slots(new_date)[:6]}
    try:
        db.execute("UPDATE bookings SET date=?, time=? WHERE id=?", (new_date, new_time, b["id"]))
    except sqlite3.IntegrityError:
        return {"ok": False, "error": "That slot was just taken.", "free_slots": free_slots(new_date)[:6]}
    return {"ok": True, "booking_id": b["id"], "date": new_date, "time": new_time}


def transfer_to_human(reason: str, phone: str = "", session_id: str = "") -> dict:
    handoff_id = db.execute("INSERT INTO handoffs(session_id, reason, phone) VALUES (?,?,?)",
                            (session_id, (reason or "unspecified")[:300], normalize_phone(phone) or ""))
    return {"ok": True, "handoff_id": handoff_id,
            "message": "A staff member has been notified and will join or call back shortly."}


# ---------- dashboards ----------

def upcoming_bookings() -> list[dict]:
    return db.query("SELECT id, name, phone, service, date, time FROM bookings "
                    "WHERE status='confirmed' AND date>=? ORDER BY date, time", (now().strftime("%Y-%m-%d"),))


def open_handoffs() -> list[dict]:
    return db.query("SELECT id, session_id, reason, phone, created_at FROM handoffs "
                    "WHERE status='open' ORDER BY id DESC LIMIT 50")
