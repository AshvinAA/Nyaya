"""
The consent gate and the review queue for introductions to factory HR.

  - An introduction is allowed only with an active consent for that worker AND that factory, in
    the scope "introduction_to_hr". A revoked consent stops counting at once.
  - The gate writes a row with status "pending_human_review". This code sends nothing. A person
    reviews every row before any contact with a factory, and that step is not built here.
  - Consent does not override safety: a vacancy that pays below the legal floor, or whose factory
    has no recent compliance check, is refused here too, not only left out of the matches.
"""

from datetime import date

from factory.matching import vacancy_blockers

SCOPE = "introduction_to_hr"


class ConsentRequired(Exception):
    """Raised when no active consent covers this worker, this factory and this scope."""


def record_consent(conn, worker_ref: str, factory_id: str, given_on: str) -> int:
    cur = conn.execute(
        "INSERT INTO consents (worker_ref, factory_id, scope, given_at) VALUES (?, ?, ?, ?)",
        (worker_ref, factory_id, SCOPE, given_on),
    )
    conn.commit()
    return cur.lastrowid


def revoke_consent(conn, worker_ref: str, factory_id: str, on: str) -> int:
    cur = conn.execute(
        "UPDATE consents SET revoked_at = ? WHERE worker_ref = ? AND factory_id = ? AND scope = ? "
        "AND revoked_at IS NULL",
        (on, worker_ref, factory_id, SCOPE),
    )
    conn.commit()
    return cur.rowcount


def has_consent(conn, worker_ref: str, factory_id: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM consents WHERE worker_ref = ? AND factory_id = ? AND scope = ? AND revoked_at IS NULL",
        (worker_ref, factory_id, SCOPE),
    ).fetchone()
    return row is not None


def request_introduction(conn, worker_ref: str, vacancy_id: str, on_date: str) -> int:
    # canonical YYYY-MM-DD, so the string comparison with expires_on below is a date comparison
    on_date = date.fromisoformat(on_date).isoformat()
    v = conn.execute(
        "SELECT v.factory_id, v.is_open, v.expires_on, v.offered_wage_tk, f.compliance_verified, "
        "f.verified_on FROM vacancies v JOIN factories f ON f.factory_id = v.factory_id "
        "WHERE v.vacancy_id = ?", (vacancy_id,)
    ).fetchone()
    if v is None:
        raise ValueError("unknown vacancy %r" % vacancy_id)
    if not v["is_open"] or v["expires_on"] < on_date:
        raise ValueError("vacancy %r is closed or expired" % vacancy_id)
    if not has_consent(conn, worker_ref, v["factory_id"]):
        raise ConsentRequired("no active consent from this worker for this factory")
    blockers = vacancy_blockers(v, on_date)
    if blockers:
        raise ValueError("vacancy %r cannot be introduced: %s" % (vacancy_id, "; ".join(blockers)))
    cur = conn.execute(
        "INSERT INTO introductions (worker_ref, vacancy_id, factory_id, status, created_on) "
        "VALUES (?, ?, ?, 'pending_human_review', ?)",
        (worker_ref, vacancy_id, v["factory_id"], on_date),
    )
    conn.commit()
    return cur.lastrowid
