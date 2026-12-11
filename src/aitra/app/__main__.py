"""Run the app on this laptop, reachable from a phone on the same Wi-Fi.

    PYTHONPATH=src python -m aitra.app [--host 0.0.0.0] [--port 8000]

Windows asks once whether python may accept connections: allow it on *private* networks only.
"""

from __future__ import annotations

import argparse
import socket

import uvicorn

from aitra.app.main import create_app


def lan_addresses() -> list[str]:
    try:
        _, _, addrs = socket.gethostbyname_ex(socket.gethostname())
    except OSError:
        return []
    return sorted(a for a in addrs if not a.startswith("127.") and not a.startswith("169.254."))


def main() -> None:
    ap = argparse.ArgumentParser(description="AiTra local web app")
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = reachable on the LAN; 127.0.0.1 = this laptop only")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    app = create_app()
    eng = app.state.engines
    chain = lambda es: " -> ".join(e.name for e in es)  # noqa: E731
    print(f"AiTra  reader: {chain(eng.readers)}  parser: {chain(eng.parsers)}  GPU budget {eng.models.budget_gib:g} GiB")
    print(f"  Trên laptop:     http://127.0.0.1:{args.port}")
    if args.host == "0.0.0.0":
        for a in lan_addresses():
            print(f"  Trên điện thoại: http://{a}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
