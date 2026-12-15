"""Single offline console, loopback only. Never expose project paths or network controls."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from pathlib import Path
import argparse
import json
import webbrowser
import threading
import csv
import io
import re
from .sim import Simulator, Replaced, MESH, catalog, WORK

HERE = Path(__file__).resolve().parent
THREE = HERE.parents[2] / "Tools/robodog_lab/web/node_modules/three"


def assets():
    paths = {"/": HERE / "index.html"}
    for name in ["ui.js", "world.js", "style.css", "logo.svg"]:
        paths["/" + name] = HERE / name
    for name in ("three.module.min.js", "three.core.min.js"):
        paths["/" + name] = THREE / "build" / name
    paths["/orbit.js"] = THREE / "examples/jsm/controls/OrbitControls.js"
    paths["/stl.js"] = THREE / "examples/jsm/loaders/STLLoader.js"
    for m in catalog()["meshes"].values():
        paths["/" + m["path"]] = MESH / m["path"]
    return paths


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200, mime="application/json"):
        data = (
            obj
            if isinstance(obj, bytes)
            else json.dumps(obj, allow_nan=False, ensure_ascii=False).encode()
        )
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        )
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send({}, 403)
        path = urlsplit(self.path).path
        m = re.fullmatch("/download/([0-9]{1,9})", path)
        if m:
            try:
                rows = self.server.sim.export(int(m[1]))
            except Replaced:
                return self.send({}, 409)
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header(
                "Content-Disposition",
                'attachment; filename="P30W-sim-' + m[1] + '.csv"',
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            stream = io.StringIO()
            writer = csv.writer(stream)
            try:
                for row in rows:
                    writer.writerow(row)
                    if stream.tell() > 65536:
                        self.wfile.write(stream.getvalue().encode())
                        stream.seek(0)
                        stream.truncate()
                self.wfile.write(stream.getvalue().encode())
            except (ConnectionResetError, BrokenPipeError):
                pass
            return
        if path == "/state":
            return self.send(self.server.sim.state())
        if path == "/catalog":
            return self.send(catalog())
        if path == "/ready":
            return self.send({"app": "p30w_console"})
        p = self.server.assets.get(path)
        if not p or not p.is_file():
            return self.send({}, 404)
        self.send(
            p.read_bytes(),
            200,
            {
                ".html": "text/html; charset=utf-8",
                ".svg": "image/svg+xml",
                ".css": "text/css",
                ".js": "text/javascript",
                ".STL": "application/octet-stream",
            }[p.suffix],
        )

    def do_POST(self):
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
            or self.headers.get("X-P30W") != "sim"
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send({}, 403)
        if self.path != "/command":
            return self.send({}, 404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 512:
                return self.send({}, 413)
            obj = json.loads(self.rfile.read(n))
            g = self.server.sim.command(**obj)
        except Replaced:
            return self.send({}, 409)
        except (ValueError, TypeError, KeyError):
            return self.send({}, 400)
        self.send({"generation": g})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18730)
    parser.add_argument("--open", action="store_true")
    parser.add_argument(
        "--resume-manual",
        type=Path,
        metavar="CSV",
        help="Recreate a local manual session, then pause",
    )
    parser.add_argument("--manual-site", help="Open a fresh paused manual layout")
    a = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", a.port), Handler) as server:
        server.host = "127.0.0.1:" + str(server.server_port)
        server.assets = assets()
        server.sim = Simulator(a.resume_manual, a.manual_site)
        url = "http://" + server.host + "/"
        print(url, flush=True)
        if a.open:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.sim.close()


if __name__ == "__main__":
    main()
