"""
SQLite schema and connection helper. Types are kept portable (TEXT, INTEGER) so the same DDL can
be moved to PostgreSQL later. Every query elsewhere uses bound parameters.

Privacy: a worker is identified only by worker_ref, a pseudonymous reference chosen by the caller.
There are no name, phone or address columns anywhere in this schema.
"""

import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(ROOT, "db", "factory.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS factories (
    factory_id          TEXT PRIMARY KEY,
    display_name        TEXT NOT NULL,
    district            TEXT NOT NULL,
    compliance_verified INTEGER NOT NULL DEFAULT 0,
    verified_on         TEXT,
    is_demo             INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS vacancies (
    vacancy_id      TEXT PRIMARY KEY,
    factory_id      TEXT NOT NULL REFERENCES factories(factory_id),
    trade           TEXT NOT NULL,
    offered_wage_tk INTEGER NOT NULL,
    posted_on       TEXT NOT NULL,
    expires_on      TEXT NOT NULL,
    is_open         INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS consents (
    consent_id  INTEGER PRIMARY KEY,
    worker_ref  TEXT NOT NULL,
    factory_id  TEXT NOT NULL REFERENCES factories(factory_id),
    scope       TEXT NOT NULL,
    given_at    TEXT NOT NULL,
    revoked_at  TEXT
);
CREATE TABLE IF NOT EXISTS introductions (
    intro_id    INTEGER PRIMARY KEY,
    worker_ref  TEXT NOT NULL,
    vacancy_id  TEXT NOT NULL REFERENCES vacancies(vacancy_id),
    factory_id  TEXT NOT NULL REFERENCES factories(factory_id),
    status      TEXT NOT NULL,
    created_on  TEXT NOT NULL
);
"""


def connect(path: str = DEFAULT_DB) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn
