"""
Nyaya - factory and vacancy matching (first version).

  store.py          SQLite schema (portable types, so a PostgreSQL port is mechanical) and reads/writes
  matching.py       which open vacancies fit a worker, and why the others do not
  introductions.py  the consent gate and the review queue for introductions to factory HR
  demo.py           synthetic demo data, clearly marked as such
  cli.py            init-demo and match, from the command line

Nothing in this package sends anything to a factory. An introduction is a row with the status
"pending_human_review" until a person reviews it. Real factory data, verification of factories,
and the legal basis for sharing a worker's details are open decisions (see the README).
"""
