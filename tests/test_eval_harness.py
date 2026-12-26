from app import db
from evals.run_eval import check, resolve


def test_scenario_checker_reads_database():
    db.execute("INSERT INTO bookings(name, phone, service, date, time) VALUES (?,?,?,?,?)",
               ("Ali", "03001234567", "scaling", resolve("TOMORROW"), "15:00"))
    ok, _ = check({"bookings": [{"phone": "03001234567", "service": "scaling", "date": "TOMORROW", "time": "15:00"}]}, False)
    assert ok
    ok, why = check({"no_bookings": True}, False)
    assert not ok and "unexpected" in why
    assert not check({"blocked": True}, False)[0]
