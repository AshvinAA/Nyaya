"""
Which open vacancies fit a worker, and why each other vacancy does not.

A vacancy is a match only when ALL of these hold. Every exclusion is returned with its reasons,
so nothing is dropped silently.
  - same district and same trade as the worker asked for;
  - the vacancy is open and not expired on the date asked;
  - the offered wage is at or above the legal floor;
  - the factory's compliance has been verified, and that check is recent.

The legal floor is the lowest total monthly wage in the December 2023 RMG minimum-wage gazette
(Schedule KA, grade 4, Tk 12,500). It comes from the hand transcription in docs/transcriptions and
has not yet had the human proofread. Change it only with a source.
"""

from datetime import date, timedelta
from typing import Any, Dict, List

LEGAL_FLOOR_TK = 12500          # Dec 2023 RMG gazette, worker grade 4 total (proofread pending)
VERIFICATION_MAX_AGE_DAYS = 365  # a factory check older than this no longer counts


def vacancy_blockers(v, on_date: str) -> List[str]:
    """Why a worker must not be sent to this vacancy at all, whoever the worker is. Used by
    match() and again by introductions.request_introduction, so an introduction cannot be
    queued for a vacancy that matching would exclude. on_date is canonical YYYY-MM-DD."""
    cutoff = (date.fromisoformat(on_date) - timedelta(days=VERIFICATION_MAX_AGE_DAYS)).isoformat()
    reasons = []
    if v["offered_wage_tk"] < LEGAL_FLOOR_TK:
        reasons.append("offered wage Tk %d is below the legal floor Tk %d" % (v["offered_wage_tk"], LEGAL_FLOOR_TK))
    if not v["compliance_verified"]:
        reasons.append("factory compliance is not verified")
    elif not v["verified_on"] or v["verified_on"] < cutoff:
        reasons.append("factory verification is older than %d days" % VERIFICATION_MAX_AGE_DAYS)
    return reasons


def _same(a: str, b: str) -> bool:
    return (a or "").strip().casefold() == (b or "").strip().casefold()


def match(conn, district: str, trade: str, on_date: str) -> Dict[str, List[Dict[str, Any]]]:
    # Dates are compared as YYYY-MM-DD strings below. fromisoformat also accepts "20270115",
    # which compares wrongly against "2027-01-31" ('-' sorts before '0'), so use its
    # canonical form from here on.
    on_date = date.fromisoformat(on_date).isoformat()
    rows = conn.execute(
        """SELECT v.vacancy_id, v.trade, v.offered_wage_tk, v.expires_on, v.is_open,
                  f.factory_id, f.display_name, f.district, f.compliance_verified, f.verified_on, f.is_demo
           FROM vacancies v JOIN factories f ON f.factory_id = v.factory_id
           ORDER BY v.vacancy_id"""
    ).fetchall()
    matches, excluded = [], []
    for r in rows:
        reasons = []
        if not _same(r["district"], district):
            reasons.append("different district")
        if not _same(r["trade"], trade):
            reasons.append("different trade")
        if not r["is_open"]:
            reasons.append("vacancy is closed")
        if r["expires_on"] < on_date:
            reasons.append("vacancy has expired")
        reasons += vacancy_blockers(r, on_date)
        item = {
            "vacancy_id": r["vacancy_id"],
            "factory_id": r["factory_id"],
            "display_name": r["display_name"],
            "district": r["district"],
            "trade": r["trade"],
            "offered_wage_tk": r["offered_wage_tk"],
            "is_demo": bool(r["is_demo"]),
        }
        if reasons:
            item["reasons"] = reasons
            excluded.append(item)
        else:
            matches.append(item)
    return {"matches": matches, "excluded": excluded, "legal_floor_tk": LEGAL_FLOOR_TK}
