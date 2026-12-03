"""
    python -m factory.cli init-demo                      # synthetic demo data (safe to re-run)
    python -m factory.cli match --district Gazipur --trade sewing_operator --date 2026-12-03
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from factory import demo, matching, store  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-demo")
    m = sub.add_parser("match")
    m.add_argument("--district", required=True)
    m.add_argument("--trade", required=True)
    m.add_argument("--date", required=True, help="YYYY-MM-DD")
    args = parser.parse_args(argv)
    if args.cmd == "init-demo":
        print("demo rows:", demo.init_demo())
        return 0
    conn = store.connect()
    result = matching.match(conn, args.district, args.trade, args.date)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
