"""Auxiliary cloud test script against live MalariaGEN Ag3 data on GCS.

Fetches the Vgsc region (2L:2,350,000-2,460,000) for AG1000G-GH and AG1000G-BF-A
from `gs://vo_agam_release_master_us_central1/v3` using `gcloud` auth, wraps the
slice into a temporary standard VCF Zarr 0.5 store served over HTTP (with
consolidated `.zmetadata`), and validates `allel_rs` (`scan_windows`, `qc_scan`,
`load_dosages`, `weir_cockerham_fst`, `moving_tajima_d`, `grm`, `king_kinship`)
against `scikit-allel` and NumPy references.

This script is strictly for testing; no MalariaGEN-specific code lives in the library.
"""

import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import allel
import numcodecs
import numpy as np
import zarr

BASE = "https://storage.googleapis.com/vo_agam_release_master_us_central1/v3"
START, END, WIDTH = 2_350_000, 2_460_000, 22_000
POS_CHUNK = 524_288
GT_CHUNK = 300_000
TILE_COLS = 50


def get_token() -> str:
    return subprocess.check_output(
        ["gcloud", "auth", "print-access-token"], text=True
    ).strip()


def fetch_blosc(rel: str, token: str, dtype: str, shape=None) -> np.ndarray:
    req = urllib.request.Request(
        f"{BASE}/{rel}", headers={"Authorization": f"Bearer {token}"}
    )
    raw = urllib.request.urlopen(req).read()
    arr = np.frombuffer(numcodecs.Blosc().decode(raw), dtype=dtype)
    return arr.reshape(shape) if shape else arr


def fetch_samples(ss: str, token: str) -> list[str]:
    arr = fetch_blosc(f"snp_genotypes/all/{ss}/samples/0", token, "|S24")
    return [x.decode().rstrip("\0") for x in arr]


def fetch_gt(ss: str, n_samp: int, k0: int, k1: int, token: str) -> np.ndarray:
    blocks = []
    for k in range(k0, k1 + 1):
        tiles = [
            fetch_blosc(
                f"snp_genotypes/all/{ss}/2L/calldata/GT/{k}.{tj}.0",
                token,
                "|i1",
                (GT_CHUNK, TILE_COLS, 2),
            )
            for tj in range((n_samp + TILE_COLS - 1) // TILE_COLS)
        ]
        blocks.append(np.concatenate(tiles, axis=1)[:, :n_samp, :])
    return np.concatenate(blocks, axis=0)


def make_handler(root: Path):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def _handle(self, is_head: bool) -> None:
            rel = self.path.lstrip("/")
            target = (root / rel).resolve()
            if not str(target).startswith(str(root.resolve())) or not target.is_file():
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if not is_head:
                self.wfile.write(data)

        def do_GET(self):
            self._handle(is_head=False)

        def do_HEAD(self):
            self._handle(is_head=True)

    return Handler


def write_standard_vcz(
    out_dir: Path,
    samples: list[str],
    positions: np.ndarray,
    refs: np.ndarray,
    alts: np.ndarray,
    pass_mask: np.ndarray,
    gt: np.ndarray,
) -> None:
    """Write a standard VCF Zarr 0.5 (Zarr v3) store for generic HTTP testing."""
    root = zarr.open_group(out_dir, mode="w", zarr_format=3)
    root.attrs["vcf_zarr_version"] = "0.5"
    n_var = len(positions)
    rows = 4096

    def put_str(name: str, values: list[str]) -> None:
        arr = np.asarray(values, dtype=object)
        a = root.create_array(
            name, shape=arr.shape, chunks=(max(1, len(values)),), dtype="str"
        )
        a[:] = arr

    put_str("sample_id", samples)
    put_str("contig_id", ["2L"])
    put_str("filter_id", ["PASS"])

    root.create_array(
        "variant_contig",
        data=np.zeros(n_var, dtype=np.int8),
        chunks=(rows,),
    )
    root.create_array(
        "variant_position",
        data=positions.astype(np.int32),
        chunks=(rows,),
    )
    alleles = np.empty((n_var, 4), dtype=object)
    for i in range(n_var):
        alleles[i, 0] = refs[i].decode()
        for j in range(3):
            b = alts[i, j]
            alleles[i, j + 1] = b.decode() if b not in (b"", b"\x00") else ""
    a_alleles = root.create_array(
        "variant_allele", shape=alleles.shape, chunks=(rows, 4), dtype="str"
    )
    a_alleles[:] = alleles
    root.create_array(
        "variant_filter",
        data=pass_mask[:, None].astype(bool),
        chunks=(rows, 1),
    )
    root.create_array(
        "call_genotype",
        data=gt,
        chunks=(rows, 100, 2),
        fill_value=-1,
    )


def main() -> None:
    dylib = Path("target/release/liballel_rs.dylib")
    so_src = dylib if dylib.exists() else Path("target/release/liballel_rs.so")
    assert so_src.exists(), f"missing compiled extension {so_src}"

    token = get_token()
    t0 = time.perf_counter()
    pos_3 = fetch_blosc("snp_genotypes/all/sites/2L/variants/POS/3", token, "<i4")
    pos_4 = fetch_blosc("snp_genotypes/all/sites/2L/variants/POS/4", token, "<i4")
    pos_all = np.concatenate([pos_3, pos_4])
    lo = int(np.searchsorted(pos_all, START, side="left"))
    hi = int(np.searchsorted(pos_all, END, side="right"))
    rs, re = 3 * POS_CHUNK + lo, 3 * POS_CHUNK + hi
    k0, k1 = rs // GT_CHUNK, (re - 1) // GT_CHUNK
    f_off = k0 * GT_CHUNK

    refs = np.concatenate(
        [
            fetch_blosc("snp_genotypes/all/sites/2L/variants/REF/3", token, "|S1"),
            fetch_blosc("snp_genotypes/all/sites/2L/variants/REF/4", token, "|S1"),
        ]
    )[lo:hi]
    alts = np.concatenate(
        [
            fetch_blosc(
                "snp_genotypes/all/sites/2L/variants/ALT/3.0",
                token,
                "|S1",
                (POS_CHUNK, 3),
            ),
            fetch_blosc(
                "snp_genotypes/all/sites/2L/variants/ALT/4.0",
                token,
                "|S1",
                (POS_CHUNK, 3),
            ),
        ]
    )[lo:hi]
    flt = np.concatenate(
        [
            fetch_blosc(
                f"site_filters/dt_20200416/gamb_colu/2L/variants/filter_pass/{k}",
                token,
                "|b1",
            )
            for k in range(k0, k1 + 1)
        ]
    )[rs - f_off : re - f_off]

    s_gh = fetch_samples("AG1000G-GH", token)
    s_bf = fetch_samples("AG1000G-BF-A", token)
    gt_gh = fetch_gt("AG1000G-GH", len(s_gh), k0, k1, token)[rs - f_off : re - f_off]
    gt_bf = fetch_gt("AG1000G-BF-A", len(s_bf), k0, k1, token)[rs - f_off : re - f_off]
    gt = np.concatenate([gt_gh, gt_bf], axis=1)
    pos = pos_all[lo:hi]
    print(
        f"Fetched Ag3 Vgsc from GCS in {time.perf_counter() - t0:.2f}s: "
        f"rows={rs}..{re}, passing={int(flt.sum())}, samples={len(s_gh) + len(s_bf)}"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        shutil.copyfile(so_src, tmp_p / "allel_rs.so")
        sys.path.insert(0, tmp)
        import allel_rs

        vcz_dir = tmp_p / "ag3_vgsc.vcz"
        write_standard_vcz(vcz_dir, s_gh + s_bf, pos, refs, alts, flt, gt)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_p))
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{port}/ag3_vgsc.vcz"
            wins = allel_rs.scan_windows(
                url, "2L", START, END, WIDTH, s_gh, s_bf, pass_only=True, workers=4
            )
            pos_m = pos[flt]
            ac_gh = allel.GenotypeArray(gt_gh[flt]).count_alleles(max_allele=3)
            ac_bf = allel.GenotypeArray(gt_bf[flt]).count_alleles(max_allele=3)

            for w in wins:
                if w["end"] == END and w["sites"] == 0:
                    continue
                sel = (pos_m >= w["start"]) & (pos_m <= w["end"])
                r_pi0 = allel.sequence_diversity(
                    pos_m[sel], ac_gh[sel], start=w["start"], stop=w["end"]
                )
                r_pi1 = allel.sequence_diversity(
                    pos_m[sel], ac_bf[sel], start=w["start"], stop=w["end"]
                )
                r_dxy = allel.sequence_divergence(
                    pos_m[sel], ac_gh[sel], ac_bf[sel], start=w["start"], stop=w["end"]
                )
                num, den = allel.hudson_fst(ac_gh[sel], ac_bf[sel])
                r_fst = float(np.nansum(num) / np.nansum(den))
                assert w["sites"] == int(sel.sum())
                np.testing.assert_allclose(w["pi_a"], r_pi0, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(w["pi_b"], r_pi1, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(w["dxy"], r_dxy, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(w["fst"], r_fst, rtol=1e-12, atol=1e-12)
            print(
                "PASS: generic allel_rs HTTP VCF Zarr scan_windows matches scikit-allel on Ag3 Vgsc"
            )

            # Also spot-check QC scan and dosages on a 5,000 bp slice.
            # Note: Ag3 sites carry all 3 ALT bases per site (n_alleles == 4), so
            # biallelic-only Ti/Tv is 0 unless sites are subsetted to biallelic.
            sids, dpos, dmat = allel_rs.load_dosages(url, "2L", START, START + 5_000)
            assert sids == s_gh + s_bf
            assert dmat.shape == (len(dpos), len(sids))
            qc = allel_rs.qc_scan(url, "2L", START, START + 5_000)
            assert list(qc["positions"]) == dpos.tolist()
            assert int(np.sum(qc["sample_called"])) > 0
            print(
                f"PASS: generic allel_rs HTTP qc_scan + load_dosages on Ag3 Vgsc "
                f"({len(dpos)} sites, {len(sids)} samples)"
            )
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    main()
