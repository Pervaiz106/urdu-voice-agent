from datetime import timedelta

from app import services


def test_phone_normalization():
    assert services.normalize_phone("+92 300 1234567") == "03001234567"
    assert services.normalize_phone("0300-1234567") == "03001234567"
    assert services.normalize_phone("12345") is None


def test_no_double_booking(open_day):
    assert services.book_appointment("Ali", "03001234567", "checkup", open_day, "11:00")["ok"]
    assert not services.book_appointment("Sara", "03111111111", "checkup", open_day, "11:00")["ok"]


def test_only_owner_can_cancel_or_move(open_day):
    b = services.book_appointment("Ali", "03001234567", "filling", open_day, "12:00")
    assert not services.cancel_booking(b["booking_id"], "03119999999")["ok"]
    assert not services.reschedule_booking(b["booking_id"], "03119999999", open_day, "13:00")["ok"]
    assert services.reschedule_booking(b["booking_id"], "03001234567", open_day, "13:00")["ok"]
    assert services.cancel_booking(b["booking_id"], "03001234567")["ok"]
    assert "13:00" in services.free_slots(open_day)


def test_rejects_bad_input(open_day):
    assert not services.check_availability("2020-01-01")["ok"]
    assert not services.book_appointment("", "03001234567", "checkup", open_day, "11:00")["ok"]
    assert not services.book_appointment("A", "03001234567", "botox", open_day, "11:00")["ok"]
    assert not services.book_appointment("A", "03001234567", "checkup", open_day, "11:15")["ok"]
    d = services.now().date()
    while d.weekday() != 6:
        d += timedelta(days=1)
    assert not services.check_availability(d.isoformat())["ok"]


def test_handoff_and_clinic_info():
    h = services.transfer_to_human("severe pain", "0300-1234567", "s1")
    assert h["ok"] and services.open_handoffs()[0]["phone"] == "03001234567"
    assert "parking" in services.get_clinic_info("parking")["info"]
