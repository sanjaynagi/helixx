"""Generate a VCF Zarr 0.5 fixture, using indexed VCF as input."""

# Spec: https://github.com/sgkit-dev/vcf-zarr-spec/blob/6261fc589dcbfd56a2d7350ce639467a651a9387/vcf_zarr_spec.md
import argparse
import random
import subprocess
import tempfile
from pathlib import Path

import pysam

parser = argparse.ArgumentParser()
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--large", action="store_true")
mode.add_argument("--alternate", action="store_true")
args = parser.parse_args()
samples = 1000 if args.large else 5
out = Path("bench-data/dense.vcz" if args.large else "tests/tiny.vcz")
if args.alternate:
    out = Path("tests/alternate.vcz")
out.parent.mkdir(exist_ok=True)
rng = random.Random(42)


def records():
    if args.large:
        for pos in range(1, 100001):
            yield "1", pos, "C", rng.choices(["0/0", "0/1", "1/1"], k=samples)
    else:
        yield "1", 1, "C", ["0/0", "0/1", "1/1", "0/0", "0/1"]
        yield "1", 4, "C,G", ["1/2", "0/.", "0/0", "2/2", "0/1"]
        yield "1", 5, "G", ["1", "0/0", "0", "1/1", "./."]
        yield "1", 10, "T", ["./.", "./.", "0/1", "0/1", "0/0"]
        yield "2", 1, "G", ["1/1"] * samples


with tempfile.TemporaryDirectory() as tmp:
    vcf = Path(tmp) / "calls.vcf"
    with vcf.open("w") as f:
        print(
            """##fileformat=VCFv4.3
##contig=<ID=1,length=100000>
##contig=<ID=2,length=100000>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">""",
            file=f,
        )
        print(
            *["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"],
            *(f"s{i}" for i in range(samples)),
            sep="\t",
            file=f,
        )
        for chrom, pos, alt, calls in records():
            print(
                chrom,
                pos,
                ".",
                "A",
                alt,
                ".",
                ("." if args.alternate and chrom == "2" else "PASS"),
                ".",
                "GT",
                *calls,
                sep="\t",
                file=f,
            )
    gz = pysam.tabix_index(str(vcf), preset="vcf")
    subprocess.run(
        [
            "vcf2zarr",
            "convert",
            "--zarr-format",
            "2",
            "-Q",
            "-l",
            "1000" if args.large else ("3" if args.alternate else "2"),
            "-w",
            "250" if args.large else ("3" if args.alternate else "2"),
            gz,
            out,
        ],
        check=True,
    )
