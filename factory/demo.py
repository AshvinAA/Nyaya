"""
Synthetic demo data for the matching code. NOT real factories, vacancies, or contacts.
Every row is marked is_demo = 1 and carries "(synthetic)" in its name, so it cannot be mistaken
for real data. Replace it with verified records only when that data exists.
"""

from factory import store

DEMO = {
    "factories": [
        # factory_id, display_name, district, compliance_verified, verified_on, is_demo
        ("DEMO-A", "Demo Garment Unit A (synthetic)", "Gazipur", 1, "2026-06-01", 1),
        ("DEMO-B", "Demo Garment Unit B (synthetic)", "Gazipur", 1, "2024-01-15", 1),
        ("DEMO-C", "Demo Garment Unit C (synthetic)", "Narayanganj", 0, None, 1),
    ],
    "vacancies": [
        # vacancy_id, factory_id, trade, offered_wage_tk, posted_on, expires_on, is_open
        ("DEMO-A1", "DEMO-A", "sewing_operator", 13000, "2026-11-20", "2027-01-31", 1),
        ("DEMO-A2", "DEMO-A", "sewing_operator", 11000, "2026-11-20", "2027-01-31", 1),
        ("DEMO-B1", "DEMO-B", "sewing_operator", 13500, "2026-11-25", "2027-01-31", 1),
        ("DEMO-C1", "DEMO-C", "sewing_operator", 14000, "2026-11-25", "2027-01-31", 1),
    ],
}


def init_demo(path: str = store.DEFAULT_DB) -> dict:
    conn = store.connect(path)
    conn.executemany("INSERT OR REPLACE INTO factories VALUES (?, ?, ?, ?, ?, ?)", DEMO["factories"])
    conn.executemany("INSERT OR REPLACE INTO vacancies VALUES (?, ?, ?, ?, ?, ?, ?)", DEMO["vacancies"])
    conn.commit()
    counts = {t: conn.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]
              for t in ("factories", "vacancies")}
    conn.close()
    return counts
