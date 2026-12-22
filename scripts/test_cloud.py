"""End-to-end tests for cloud-native VCF Zarr reading (HTTP Range, .zmetadata, retries,
Zarr v3 sharding, parallel workers, and AWS SigV4 via AWS_ENDPOINT_URL).
"""

import json
import os
import re
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import zarr

dylib = Path("target/release/liballel_rs.dylib")
so_src = dylib if dylib.exists() else Path("target/release/liballel_rs.so")
assert so_src.exists(), f"missing compiled extension {so_src}"


class CloudState:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.requests: list[tuple[str, str, int, dict[str, str]]] = []
        self.fail_once: set[str] = set()
        self.range_requests = 0
        self.bytes_sent = 0


def make_handler(state: CloudState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def _handle(self, is_head: bool) -> None:
            rel = self.path.lstrip("/")
            rel = rel.removeprefix("my-bucket/")
            target = (state.root / rel).resolve()
            if not str(target).startswith(str(state.root.resolve())):
                self.send_response(403)
                self.end_headers()
                return

            with state.lock:
                if rel in state.fail_once:
                    state.fail_once.remove(rel)
                    state.requests.append((self.command, rel, 503, dict(self.headers)))
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

            if not target.is_file():
                with state.lock:
                    state.requests.append((self.command, rel, 404, dict(self.headers)))
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            data = target.read_bytes()
            total = len(data)
            rng = self.headers.get("Range")
            if rng and not is_head:
                m = re.fullmatch(r"bytes=(\d+)-(\d*)", rng.strip())
                if not m:
                    self.send_response(416)
                    self.end_headers()
                    return
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else total - 1
                end = min(end, total - 1)
                if start >= total or end < start:
                    self.send_response(416)
                    self.end_headers()
                    return
                body = data[start : end + 1]
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                with state.lock:
                    state.range_requests += 1
                    state.bytes_sent += len(body)
                    state.requests.append((self.command, rel, 206, dict(self.headers)))
                return

            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
            self.end_headers()
            if not is_head:
                self.wfile.write(data)
            with state.lock:
                if not is_head:
                    state.bytes_sent += total
                state.requests.append((self.command, rel, 200, dict(self.headers)))

        def do_GET(self):
            self._handle(is_head=False)

        def do_HEAD(self):
            self._handle(is_head=True)

    return Handler


def consolidate_v2(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst)
    metadata = {}
    for p in sorted(dst.rglob("*")):
        if p.name in (".zgroup", ".zarray", ".zattrs"):
            rel = str(p.relative_to(dst))
            metadata[rel] = json.loads(p.read_text())
    (dst / ".zmetadata").write_text(
        json.dumps({"zarr_consolidated_format": 1, "metadata": metadata})
    )


def write_sharded_v3(src_v2: Path, dst_v3: Path) -> None:
    src = zarr.open_group(src_v2, mode="r")
    dst = zarr.open_group(dst_v3, mode="w", zarr_format=3)
    dst.attrs.update(dict(src.attrs))
    for name in src.array_keys():
        arr = src[name]
        data = arr[:]
        if arr.dtype == object:
            data = np.asarray(data, dtype=str)
        if name == "call_genotype":
            # Shard shape must be a multiple of inner chunk shape in Zarr v3.
            shards = tuple(
                ((s + c - 1) // c) * c
                for s, c in zip(data.shape, arr.chunks, strict=True)
            )
            dst.create_array(
                name=name,
                data=data,
                chunks=arr.chunks,
                shards=shards,
                fill_value=arr.fill_value,
            )
        else:
            dst.create_array(
                name=name,
                data=data,
                chunks=arr.chunks,
                fill_value=arr.fill_value if arr.dtype != object else "",
            )


with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    target = tmp_p / "allel_rs.so"
    shutil.copyfile(so_src, target)
    sys.path.insert(0, tmp)
    import allel_rs

    root = tmp_p / "serve"
    root.mkdir()
    shutil.copytree("tests/tiny.vcz", root / "tiny.vcz")
    consolidate_v2(Path("tests/tiny.vcz"), root / "consolidated.vcz")
    write_sharded_v3(Path("tests/tiny.vcz"), root / "sharded_v3.vcz")

    state = CloudState(root)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # Local reference
        w_ref = allel_rs.scan_windows(
            "tests/tiny.vcz", "1", 1, 100, 100, ["s0", "s1"], ["s2", "s3", "s4"]
        )
        qc_ref = allel_rs.qc_scan("tests/tiny.vcz", "1", 1, 100)
        _, dpos_ref, dmat_ref = allel_rs.load_dosages("tests/tiny.vcz", "1", 1, 100)

        # 1. Plain HTTP Zarr v2 with 4 workers + transient 503 retry
        state.fail_once.add("tiny.vcz/call_genotype/0.0.0")
        w_http = allel_rs.scan_windows(
            f"{base}/tiny.vcz",
            "1",
            1,
            100,
            100,
            ["s0", "s1"],
            ["s2", "s3", "s4"],
            workers=4,
        )
        assert w_http == w_ref, f"HTTP v2 mismatch: {w_http} vs {w_ref}"
        assert any(s == 503 for _, _, s, _ in state.requests), "expected 503 retry test"
        qc_http = allel_rs.qc_scan(f"{base}/tiny.vcz", "1", 1, 100)
        assert list(qc_http["positions"]) == list(qc_ref["positions"])
        np.testing.assert_allclose(qc_http["maf"], qc_ref["maf"], equal_nan=True)
        _, dpos_http, dmat_http = allel_rs.load_dosages(f"{base}/tiny.vcz", "1", 1, 100)
        np.testing.assert_array_equal(dpos_http, dpos_ref)
        np.testing.assert_array_equal(dmat_http, dmat_ref)
        print(
            "PASS: HTTP Zarr v2 (4 workers, scan_windows, qc_scan, load_dosages, 503 retry)"
        )

        # 2. Consolidated .zmetadata store (zero individual .zarray/.zattrs/.zgroup GETs!)
        state.requests.clear()
        w_cons = allel_rs.scan_windows(
            f"{base}/consolidated.vcz",
            "1",
            1,
            100,
            100,
            ["s0", "s1"],
            ["s2", "s3", "s4"],
        )
        assert w_cons == w_ref
        meta_gets = [
            rel
            for _, rel, _, _ in state.requests
            if rel.endswith((".zarray", ".zattrs", ".zgroup"))
        ]
        assert not meta_gets, f"expected consolidated metadata hit, saw {meta_gets}"
        assert any(rel.endswith(".zmetadata") for _, rel, _, _ in state.requests)
        print(
            "PASS: Consolidated .zmetadata loaded in 1 GET (0 individual metadata GETs)"
        )

        # 3. Real Zarr v3 SHARDED store over HTTP (must use 206 Partial Content Range requests!)
        state.requests.clear()
        state.range_requests = 0
        w_v3 = allel_rs.scan_windows(
            f"{base}/sharded_v3.vcz",
            "1",
            1,
            100,
            100,
            ["s0", "s1"],
            ["s2", "s3", "s4"],
        )
        assert w_v3 == w_ref, f"Sharded Zarr v3 mismatch: {w_v3} vs {w_ref}"
        assert state.range_requests > 0, "expected HTTP 206 Range requests for shard"
        print(
            f"PASS: Sharded Zarr v3 over HTTP ({state.range_requests} HTTP 206 Range requests)"
        )

        # 4. S3 URI + custom AWS_ENDPOINT_URL + pure-Rust AWS SigV4 headers
        state.requests.clear()
        os.environ["AWS_ENDPOINT_URL"] = base
        os.environ["AWS_REGION"] = "us-west-2"
        os.environ["AWS_ACCESS_KEY_ID"] = "AKIAEXAMPLE"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "secretEXAMPLE"
        os.environ["AWS_SESSION_TOKEN"] = "tokenEXAMPLE"
        try:
            w_s3 = allel_rs.scan_windows(
                "s3://my-bucket/consolidated.vcz",
                "1",
                1,
                100,
                100,
                ["s0", "s1"],
                ["s2", "s3", "s4"],
            )
            assert w_s3 == w_ref
            auth_headers = [
                {k.lower(): v for k, v in hdrs.items()}
                for _, _, _, hdrs in state.requests
            ]
            assert auth_headers and all(
                h.get("authorization", "").startswith(
                    "AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE/"
                )
                and "us-west-2/s3/aws4_request" in h.get("authorization", "")
                and "x-amz-security-token" in h
                and "x-amz-date" in h
                and "x-amz-content-sha256" in h
                for h in auth_headers
            ), f"unexpected SigV4 headers: {auth_headers[:2]}"
            print(
                "PASS: s3:// URI with custom AWS_ENDPOINT_URL + SigV4 signing headers"
            )
        finally:
            for k in (
                "AWS_ENDPOINT_URL",
                "AWS_REGION",
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN",
            ):
                os.environ.pop(k, None)
    finally:
        server.shutdown()
        server.server_close()
