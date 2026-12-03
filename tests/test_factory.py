"""
Nyaya - regression tests :: factory matching and the consent gate

WHY THIS FILE EXISTS
--------------------
Matching sends a worker toward a factory, and an introduction is a personal-data act. These
tests pin the rules that must never fail quietly:
  - a vacancy is matched only when every rule holds, and every exclusion says why;
  - the legal wage floor is enforced (a below-floor vacancy never matches);
  - an unverified or stale factory never matches;
  - no introduction can be written without an active consent for that worker AND that factory,
    and a revoked consent stops working at once;
  - an introduction is only ever "pending_human_review": nothing in this code sends anything;
  - the schema holds no name, phone, address or national-ID columns;
  - user input is bound as parameters, never spliced into SQL.

Each test uses its own temporary database.

HOW TO RUN (repo root)
    python tests/test_factory.py
Exits 0 on pass, 1 on failure.
"""

import os
import shutil
import sqlite3
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from factory import demo, introductions, matching, store  # noqa: E402

TODAY = "2026-12-03"


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


def fresh_db(tmp):
    path = os.path.join(tmp, "f.sqlite")
    demo.init_demo(path)
    return store.connect(path)


def test_demo_data_is_loaded_and_repeatable(tmp):
    print("demo data loads, and loading it twice changes nothing")
    path = os.path.join(tmp, "d.sqlite")
    first = demo.init_demo(path)
    second = demo.init_demo(path)
    check(first == second == {"factories": 3, "vacancies": 4}, "3 factories and 4 vacancies, both times")
    conn = store.connect(path)
    flags = conn.execute("SELECT COUNT(*) FROM factories WHERE is_demo = 1").fetchone()[0]
    check(flags == 3, "every demo factory is marked is_demo = 1")
    conn.close()


def test_matching_and_every_exclusion_reason(tmp):
    print("matching returns only the vacancy that passes every rule, with reasons for the rest")
    conn = fresh_db(tmp)
    res = matching.match(conn, "Gazipur", "sewing_operator", TODAY)
    check([m["vacancy_id"] for m in res["matches"]] == ["DEMO-A1"], "only DEMO-A1 matches")
    why = {e["vacancy_id"]: " | ".join(e["reasons"]) for e in res["excluded"]}
    check("below the legal floor" in why["DEMO-A2"], "A2 is excluded for a wage below the legal floor")
    check("older than 365 days" in why["DEMO-B1"], "B1 is excluded because its verification is stale")
    check("different district" in why["DEMO-C1"] and "not verified" in why["DEMO-C1"],
          "C1 is excluded for district and for unverified compliance")
    check(res["legal_floor_tk"] == matching.LEGAL_FLOOR_TK == 12500, "the legal floor is reported")
    conn.close()


def test_expired_and_closed_vacancies_do_not_match(tmp):
    print("an expired or closed vacancy does not match")
    conn = fresh_db(tmp)
    conn.execute("UPDATE vacancies SET expires_on = '2026-11-30' WHERE vacancy_id = 'DEMO-A1'")
    conn.execute("UPDATE vacancies SET is_open = 0 WHERE vacancy_id = 'DEMO-A1'")
    conn.commit()
    res = matching.match(conn, "Gazipur", "sewing_operator", TODAY)
    check(res["matches"] == [], "no match once A1 is expired and closed")
    reasons = " | ".join(res["excluded"][0]["reasons"]) if res["excluded"] else ""
    check("expired" in reasons or "closed" in reasons, "the exclusion says why")
    conn.close()


def test_user_input_is_not_spliced_into_sql(tmp):
    print("a hostile district string is treated as plain text")
    conn = fresh_db(tmp)
    res = matching.match(conn, "Gazipur' OR '1'='1", "sewing_operator", TODAY)
    check(res["matches"] == [], "the injected condition matches nothing")
    conn.close()


def test_no_consent_no_introduction(tmp):
    print("no consent: no introduction, and nothing is written")
    conn = fresh_db(tmp)
    try:
        introductions.request_introduction(conn, "worker-001", "DEMO-A1", TODAY)
        raise AssertionError("an introduction was made without consent")
    except introductions.ConsentRequired:
        check(True, "ConsentRequired is raised")
    n = conn.execute("SELECT COUNT(*) FROM introductions").fetchone()[0]
    check(n == 0, "no introduction row is written")
    conn.close()


def test_consent_allows_a_pending_review_row(tmp):
    print("with consent: a row is written, and it is pending human review")
    conn = fresh_db(tmp)
    introductions.record_consent(conn, "worker-001", "DEMO-A", "2026-12-01")
    intro_id = introductions.request_introduction(conn, "worker-001", "DEMO-A1", TODAY)
    row = conn.execute("SELECT status, factory_id FROM introductions WHERE intro_id = ?", (intro_id,)).fetchone()
    check(row["status"] == "pending_human_review", "the status is pending_human_review, never 'sent'")
    check(row["factory_id"] == "DEMO-A", "the row names the factory")
    conn.close()


def test_consent_is_factory_specific_and_revocable(tmp):
    print("consent covers one factory, and revocation stops it at once")
    conn = fresh_db(tmp)
    introductions.record_consent(conn, "worker-002", "DEMO-A", "2026-12-01")
    try:
        introductions.request_introduction(conn, "worker-002", "DEMO-B1", TODAY)
        raise AssertionError("consent for factory A was accepted for factory B")
    except introductions.ConsentRequired:
        check(True, "consent for DEMO-A does not cover DEMO-B")
    check(introductions.revoke_consent(conn, "worker-002", "DEMO-A", "2026-12-02") == 1,
          "the consent is revoked")
    try:
        introductions.request_introduction(conn, "worker-002", "DEMO-A1", TODAY)
        raise AssertionError("a revoked consent still allowed an introduction")
    except introductions.ConsentRequired:
        check(True, "after revocation no introduction is allowed")
    conn.close()


def test_introduction_to_closed_vacancy_is_refused(tmp):
    print("an introduction to a closed or expired vacancy is refused even with consent")
    conn = fresh_db(tmp)
    introductions.record_consent(conn, "worker-003", "DEMO-A", "2026-12-01")
    conn.execute("UPDATE vacancies SET is_open = 0 WHERE vacancy_id = 'DEMO-A1'")
    conn.commit()
    try:
        introductions.request_introduction(conn, "worker-003", "DEMO-A1", TODAY)
        raise AssertionError("an introduction to a closed vacancy was written")
    except ValueError:
        check(True, "a closed vacancy is refused")
    conn.close()


def test_schema_holds_no_direct_identifiers(tmp):
    print("the schema has no name, phone, address or national-ID columns")
    conn = fresh_db(tmp)
    cols = []
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        cols += [(table, r[1]) for r in conn.execute("PRAGMA table_info(%s)" % table).fetchall()]
    forbidden = ("name", "phone", "mobile", "address", "nid", "national", "email")
    bad = [(t, c) for t, c in cols if any(f in c.lower() for f in forbidden)
           and not (t == "factories" and c == "display_name")]
    check(bad == [], "no personal-identifier column (factory display names are not personal data): %r" % bad)
    conn.close()


def main():
    tmp = tempfile.mkdtemp(prefix="nyaya_factory_")
    try:
        test_demo_data_is_loaded_and_repeatable(tmp)
        test_matching_and_every_exclusion_reason(tmp)
        test_expired_and_closed_vacancies_do_not_match(tmp)
        test_user_input_is_not_spliced_into_sql(tmp)
        test_no_consent_no_introduction(tmp)
        test_consent_allows_a_pending_review_row(tmp)
        test_consent_is_factory_specific_and_revocable(tmp)
        test_introduction_to_closed_vacancy_is_refused(tmp)
        test_schema_holds_no_direct_identifiers(tmp)
        print("\nALL PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
