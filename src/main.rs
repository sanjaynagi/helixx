//! `helixx` — command-line interface for high-performance population and statistical genetics.
use helixx::{
    Callable, Region, Result, Window,
    admixture::{self, AdmixtureOptions},
    bcf::{BcfDataset, BcfOptions},
    distance::{self, GrmMethod},
    gwas,
    ibis::{self, IbdKind, IbisOptions},
    intervals,
    io::{DosageBlock, Filter, Query, RegionQuery},
    ld,
    pca::{self, Scaler},
    pgen::PgenDataset,
    plink::{PlinkDataset, PlinkOptions},
    progress::{self, Config as ProgressConfig, Mode as ProgressMode, Task},
    roh::{self, RohOptions},
    statgen,
    tskit::{StatMode, TreeSequence},
    vcf::{VcfDataset, VcfOptions},
    vcz::{self, Dataset as VczDataset},
};
use serde_json::{Value, json};
use std::{collections::HashMap, env, path::Path, process::ExitCode};

const USAGE: &str = "\
helixx — ultrafast population & statistical genetics CLI

USAGE:
  helixx <command[,command...]> <input> [options]

  Comma-separated commands run in one invocation and share a single decoded
  load across dosage-based analyses (e.g. `helixx king,grm,pca cohort.bed`).

COMMANDS:
  windows   <input>            Stream pi, Dxy, and Hudson's FST in windows
  qc        <input>            Streaming variant/sample QC summary
  grm       <input>            Genomic relationship matrix (VanRaden / Yang)
  king      <input>            KING-robust pairwise kinship coefficients
  ibis      <input>            Phase-free IBD1/IBD2 segment calling (IBIS)
  pca       <input>            Principal components analysis
  ld        <input>            Bounded-distance LD pairs or decay curve
  roh       <input>            Runs of homozygosity (find_roh) for a sample
  tskit     <input.trees>      Direct tskit branch/site statistics
  intervals <file.bed|gff|gtf> Parse, filter, and merge genomic intervals
  gwas      <input>            Linear (FWL) or logistic/Firth GWAS
  unrelated <input>            Maximal unrelated sample set (KING cutoff)
  score     <input>            Polygenic risk score (sum w_j * g_ij)
  clump     <input>            Greedy p-value-guided LD clumping
  admixture <input>            Model-based ancestry estimation (ADMIXTURE EM)

COMMON OPTIONS:
  --contig <name>              Contig/chromosome name (default: 1)
  --start <bp>                 1-based inclusive start (default: 1)
  --end <bp>                   1-based inclusive end (default: 1000000000)
  --window <bp>                Window width in bp (default: 100000)
  --bed <path>                 BED callable mask (0-based half-open)
  --gff <path>                 GFF3/GTF file (intervals or feature mask)
  --type <t1,t2,...>           GFF3/GTF feature types to keep (e.g. gene,exon)
  --pop1 <id1,id2,...>         Population 1 sample IDs
  --pop2 <id1,id2,...>         Population 2 sample IDs
  --samples <id1,id2,...>      Sample subset IDs
  --filter pass|all            Variant filter policy (default: all)
  --format tsv|json            Output format (default: tsv)
  --threads <n>                Worker threads (default: 1)
  --progress auto|always|never Progress bars/spinners on stderr (default: auto)
  --quiet, -q                  Disable progress output (alias for --progress never)
  --help, -h                   Show this help message

COMMAND OPTIONS:
  grm:       --method vanraden|yang (default: vanraden)
  king:      --min-kinship <f> (default: 0.0884)
  ibis:      --min-len <bp> (default: 2000000) --min-snps <n> (default: 256) --no-ibd2
  pca:       --components <k> (default: 10) --scaler patterson|standard|center
  ld:        --max-dist <bp> (default: 100000) --bin-size <bp> (default: 1000)
             --min-r2 <f> (default: 0.2) --mode decay|pairs --phased
  roh:       --sample <idx> (default: 0) --min-roh <bp> (default: 0)
  tskit:     --stat info|diversity|afs (default: info) --mode branch|site
             --pops <0,1;2,3> (semicolon-separated sample index sets)
  intervals: --merge
  gwas:      --pheno <file> [--covar <file>] [--logistic] [--firth]
  unrelated: --cutoff <f> (default: 0.0884)
  score:     --weights <file> [--impute-mean]
  clump:     --pvals <file> [--max-dist 250000] [--p1 5e-8] [--p2 1e-2] [--r2 0.1] [--phased]
  admixture: --k <n> (default: 2) [--max-iter 200] [--tol 1e-4] [--seed 42]
";

#[derive(Default)]
struct Args {
    positional: Vec<String>,
    flags: HashMap<String, String>,
    bools: Vec<String>,
}

impl Args {
    fn parse(raw: &[String]) -> Result<Self> {
        let mut out = Self::default();
        let mut i = 0;
        while i < raw.len() {
            let tok = &raw[i];
            if let Some(name) = tok.strip_prefix("--") {
                if let Some((k, v)) = name.split_once('=') {
                    if matches!(
                        k,
                        "help"
                            | "quiet"
                            | "merge"
                            | "no-ibd2"
                            | "phased"
                            | "logistic"
                            | "firth"
                            | "impute-mean"
                    ) {
                        match v.to_ascii_lowercase().as_str() {
                            "true" | "1" | "yes" => out.bools.push(k.to_owned()),
                            "false" | "0" | "no" => {}
                            _ => {
                                return Err(format!(
                                    "invalid boolean value for --{k}: {v} (expected true|false)"
                                )
                                .into());
                            }
                        }
                    } else {
                        out.flags.insert(k.to_owned(), v.to_owned());
                    }
                } else if matches!(
                    name,
                    "help"
                        | "quiet"
                        | "merge"
                        | "no-ibd2"
                        | "phased"
                        | "logistic"
                        | "firth"
                        | "impute-mean"
                ) {
                    out.bools.push(name.to_owned());
                } else {
                    let val = raw
                        .get(i + 1)
                        .ok_or_else(|| format!("missing value for --{name}"))?;
                    out.flags.insert(name.to_owned(), val.to_owned());
                    i += 1;
                }
            } else if tok == "-h" {
                out.bools.push("help".to_owned());
            } else if tok == "-q" {
                out.bools.push("quiet".to_owned());
            } else {
                out.positional.push(tok.to_owned());
            }
            i += 1;
        }
        Ok(out)
    }

    fn has(&self, flag: &str) -> bool {
        self.bools.iter().any(|b| b == flag)
    }

    fn get(&self, flag: &str) -> Option<&str> {
        self.flags.get(flag).map(String::as_str)
    }

    fn get_u64(&self, flag: &str, default: u64) -> Result<u64> {
        match self.get(flag) {
            Some(s) => s
                .parse::<u64>()
                .map_err(|_| format!("invalid integer for --{flag}: {s}").into()),
            None => Ok(default),
        }
    }

    fn get_usize(&self, flag: &str, default: usize) -> Result<usize> {
        match self.get(flag) {
            Some(s) => s
                .parse::<usize>()
                .map_err(|_| format!("invalid integer for --{flag}: {s}").into()),
            None => Ok(default),
        }
    }

    fn get_f64(&self, flag: &str, default: f64) -> Result<f64> {
        match self.get(flag) {
            Some(s) => s
                .parse::<f64>()
                .map_err(|_| format!("invalid float for --{flag}: {s}").into()),
            None => Ok(default),
        }
    }

    fn list(&self, flag: &str) -> Option<Vec<String>> {
        self.get(flag).map(|s| {
            s.split(',')
                .filter(|x| !x.is_empty())
                .map(str::to_owned)
                .collect()
        })
    }

    fn format(&self) -> Result<&str> {
        let f = self.get("format").unwrap_or("tsv");
        if matches!(f, "tsv" | "json") {
            Ok(f)
        } else {
            Err(format!("unsupported --format {f}; expected tsv or json").into())
        }
    }

    fn filter(&self) -> Result<Filter> {
        match self.get("filter").unwrap_or("all") {
            "all" => Ok(Filter::All),
            "pass" => Ok(Filter::Pass),
            other => Err(format!("invalid --filter {other}; expected pass or all").into()),
        }
    }

    fn region(&self) -> Result<Region> {
        let start = self.get_u64("start", 1)?;
        let end = self.get_u64("end", 1_000_000_000)?;
        let width = self.get_u64("window", 100_000)?;
        Ok(Region { start, end, width })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputFormat {
    Vcz,
    Plink,
    Pgen,
    Vcf,
    Bcf,
    Trees,
}

fn detect_format(input: &str) -> InputFormat {
    if input.starts_with("http://")
        || input.starts_with("https://")
        || input.starts_with("s3://")
        || input.starts_with("gs://")
    {
        return InputFormat::Vcz;
    }
    let lower = input.to_ascii_lowercase();
    if lower.ends_with(".trees") {
        InputFormat::Trees
    } else if lower.ends_with(".pgen") || lower.ends_with(".pvar") || lower.ends_with(".psam") {
        InputFormat::Pgen
    } else if lower.ends_with(".bed") || lower.ends_with(".bim") || lower.ends_with(".fam") {
        InputFormat::Plink
    } else if lower.ends_with(".bcf") || lower.ends_with(".bcf.gz") {
        InputFormat::Bcf
    } else if lower.ends_with(".vcf") || lower.ends_with(".vcf.gz") || lower.ends_with(".vcf.bgz") {
        InputFormat::Vcf
    } else if lower.ends_with(".vcz") || Path::new(input).is_dir() {
        InputFormat::Vcz
    } else if Path::new(&format!("{input}.pgen")).exists() {
        InputFormat::Pgen
    } else if Path::new(&format!("{input}.bed")).exists() {
        InputFormat::Plink
    } else {
        InputFormat::Vcz
    }
}

fn load_callable_ranges(args: &Args, contig: &str) -> Result<Option<Vec<(u64, u64)>>> {
    if args.get("bed").is_some() && args.get("gff").is_some() {
        return Err("specify at most one of --bed or --gff".into());
    }
    if let Some(bed_path) = args.get("bed") {
        let ivs = intervals::read_bed(bed_path)?;
        return Ok(Some(intervals::callable_for_contig(&ivs, contig)));
    }
    if let Some(gff_path) = args.get("gff") {
        let types_owned = args.list("type");
        let type_refs: Option<Vec<&str>> = types_owned
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let feats = intervals::read_gff(gff_path, type_refs.as_deref())?;
        return Ok(Some(intervals::feature_callable_for_contig(&feats, contig)));
    }
    Ok(None)
}

fn load_dosages_any(input: &str, args: &Args) -> Result<DosageBlock> {
    let contig = args.get("contig").unwrap_or("1");
    let region = args.region()?;
    let filter = args.filter()?;
    let samples_owned = args.list("samples");
    let sample_refs: Option<Vec<&str>> = samples_owned
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());
    let rq = RegionQuery {
        contig,
        region,
        samples: sample_refs.as_deref(),
        filter,
    };
    let ranges = load_callable_ranges(args, contig)?;
    let callable = ranges
        .as_deref()
        .map(Callable::Intervals)
        .unwrap_or(Callable::All);
    callable.validate()?;
    let _pb = Task::spinner(format!("load ({contig})"), "variants");

    match detect_format(input) {
        InputFormat::Plink => PlinkDataset::open(input)?.load_dosages(
            &rq,
            PlinkOptions {
                callable,
                ..Default::default()
            },
        ),
        InputFormat::Pgen => PgenDataset::open(input)?.load_dosages(&rq, callable),
        InputFormat::Vcf => VcfDataset::open(input)?.load_dosages(
            &rq,
            VcfOptions {
                callable,
                ..Default::default()
            },
        ),
        InputFormat::Bcf => BcfDataset::open(input)?.load_dosages(
            &rq,
            BcfOptions {
                callable,
                ..Default::default()
            },
        ),
        InputFormat::Trees => {
            let phased = args.has("phased");
            TreeSequence::open(input)?.load_dosages(!phased)
        }
        InputFormat::Vcz => {
            let ds = if input.contains("://") {
                VczDataset::open_uri(input)?
            } else {
                VczDataset::open(input)?
            };
            ds.load_dosages(
                &rq,
                vcz::Options {
                    workers: args.get_usize("threads", 1)?,
                    callable,
                    ..Default::default()
                },
            )
        }
    }
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.6}"),
        _ => "nan".to_owned(),
    }
}

fn fmt_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "nan".to_owned()
    }
}

fn run_windows(input: &str, args: &Args) -> Result<()> {
    let contig = args.get("contig").unwrap_or("1");
    let region = args.region()?;
    let filter = args.filter()?;
    let pop1 = args
        .list("pop1")
        .ok_or("windows requires --pop1 <id1,id2,...>")?;
    let pop2 = args
        .list("pop2")
        .ok_or("windows requires --pop2 <id1,id2,...>")?;
    let p1: Vec<&str> = pop1.iter().map(String::as_str).collect();
    let p2: Vec<&str> = pop2.iter().map(String::as_str).collect();
    let q = Query {
        contig,
        region,
        populations: [&p1, &p2],
        filter,
    };
    let ranges = load_callable_ranges(args, contig)?;
    let callable = ranges
        .as_deref()
        .map(Callable::Intervals)
        .unwrap_or(Callable::All);
    callable.validate()?;

    let mut wins: Vec<Window> = Vec::new();
    match detect_format(input) {
        InputFormat::Vcz => {
            let ds = if input.contains("://") {
                VczDataset::open_uri(input)?
            } else {
                VczDataset::open(input)?
            };
            ds.scan(
                &q,
                vcz::Options {
                    workers: args.get_usize("threads", 1)?,
                    callable,
                    ..Default::default()
                },
                |w| wins.push(w),
            )?;
        }
        InputFormat::Plink => {
            PlinkDataset::open(input)?.scan_windows(
                q.contig,
                q.region,
                q.populations,
                PlinkOptions {
                    callable,
                    ..Default::default()
                },
                |w| wins.push(w),
            )?;
        }
        InputFormat::Vcf => {
            VcfDataset::open(input)?.scan_windows(
                &q,
                VcfOptions {
                    callable,
                    ..Default::default()
                },
                |w| wins.push(w),
            )?;
        }
        InputFormat::Bcf => {
            BcfDataset::open(input)?.scan_windows(
                &q,
                BcfOptions {
                    callable,
                    ..Default::default()
                },
                |w| wins.push(w),
            )?;
        }
        InputFormat::Trees => {
            return Err("use `helixx tskit` for .trees files".into());
        }
        InputFormat::Pgen => {
            return Err("streaming windows is not yet supported for .pgen files".into());
        }
    }

    if args.format()? == "json" {
        let rows: Vec<Value> = wins
            .iter()
            .map(|w| {
                json!({
                    "start": w.start,
                    "end": w.end,
                    "accessible": w.accessible,
                    "sites": w.sites,
                    "pi_a": w.pi[0],
                    "pi_b": w.pi[1],
                    "dxy": w.dxy,
                    "fst": w.fst(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        println!("start\tend\taccessible\tsites\tpi_a\tpi_b\tdxy\tfst");
        for w in wins {
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                w.start,
                w.end,
                w.accessible,
                w.sites,
                fmt_f64(w.pi[0]),
                fmt_f64(w.pi[1]),
                fmt_f64(w.dxy),
                fmt_opt_f64(w.fst())
            );
        }
    }
    Ok(())
}

fn run_qc(input: &str, args: &Args) -> Result<()> {
    let contig = args.get("contig").unwrap_or("1");
    let region = args.region()?;
    let filter = args.filter()?;
    let samples_owned = args.list("samples");
    let sample_refs: Option<Vec<&str>> = samples_owned
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());
    let rq = RegionQuery {
        contig,
        region,
        samples: sample_refs.as_deref(),
        filter,
    };
    let ranges = load_callable_ranges(args, contig)?;
    let callable = ranges
        .as_deref()
        .map(Callable::Intervals)
        .unwrap_or(Callable::All);
    callable.validate()?;

    let qc = match detect_format(input) {
        InputFormat::Plink => PlinkDataset::open(input)?.qc_scan(
            &rq,
            PlinkOptions {
                callable,
                ..Default::default()
            },
        )?,
        InputFormat::Vcf => VcfDataset::open(input)?.qc_scan(
            &rq,
            VcfOptions {
                callable,
                ..Default::default()
            },
        )?,
        InputFormat::Bcf => BcfDataset::open(input)?.qc_scan(
            &rq,
            BcfOptions {
                callable,
                ..Default::default()
            },
        )?,
        InputFormat::Vcz => {
            let ds = if input.contains("://") {
                VczDataset::open_uri(input)?
            } else {
                VczDataset::open(input)?
            };
            ds.qc_scan(
                &rq,
                vcz::Options {
                    workers: args.get_usize("threads", 1)?,
                    callable,
                    ..Default::default()
                },
            )?
        }
        InputFormat::Trees => return Err("qc is not supported on .trees files".into()),
        InputFormat::Pgen => return Err("streaming qc is not yet supported for .pgen files".into()),
    };

    if args.format()? == "json" {
        let val = json!({
            "n_samples": qc.sample_ids.len(),
            "n_variants": qc.positions.len(),
            "transitions": qc.transitions,
            "transversions": qc.transversions,
            "ti_tv_ratio": qc.ti_tv_ratio(),
            "watterson_theta": qc.watterson_theta,
            "tajima_d": qc.tajima_d,
            "excluded": qc.excluded,
            "masked": qc.masked,
            "sfs_folded": qc.sfs_folded,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            "n_samples\tn_variants\tti\ttv\tti_tv\twatterson_theta\ttajima_d\texcluded\tmasked"
        );
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            qc.sample_ids.len(),
            qc.positions.len(),
            qc.transitions,
            qc.transversions,
            fmt_f64(qc.ti_tv_ratio()),
            fmt_f64(qc.watterson_theta),
            fmt_f64(qc.tajima_d),
            qc.excluded,
            qc.masked
        );
    }
    Ok(())
}

fn run_grm(block: &DosageBlock, args: &Args) -> Result<()> {
    let method = match args.get("method").unwrap_or("vanraden") {
        "vanraden" => GrmMethod::VanRaden,
        "yang" => GrmMethod::Yang,
        other => return Err(format!("invalid --method {other}; expected vanraden or yang").into()),
    };
    let g = distance::grm(&block.dosages, block.n_variants, block.n_samples, method)?;
    let n = block.n_samples;
    if args.format()? == "json" {
        let val = json!({
            "sample_ids": block.sample_ids,
            "n_variants": block.n_variants,
            "n_samples": n,
            "matrix": g,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!("sample_i\tsample_j\tgrm");
        for i in 0..n {
            for j in i..n {
                println!(
                    "{}\t{}\t{}",
                    block.sample_ids[i],
                    block.sample_ids[j],
                    fmt_f64(g[i * n + j])
                );
            }
        }
    }
    Ok(())
}

fn run_king(block: &DosageBlock, args: &Args) -> Result<()> {
    let min_kin = args.get_f64("min-kinship", 0.0884)?;
    let kin = distance::king_kinship(&block.dosages, block.n_variants, block.n_samples)?;
    let n = block.n_samples;
    let mut rows = Vec::new();
    let mut k = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let v = kin[k];
            k += 1;
            if v.is_finite() && v >= min_kin {
                rows.push((i, j, v));
            }
        }
    }
    if args.format()? == "json" {
        let json_rows: Vec<Value> = rows
            .iter()
            .map(|&(i, j, v)| {
                json!({
                    "sample_a": block.sample_ids[i],
                    "sample_b": block.sample_ids[j],
                    "kinship": v,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&json_rows)?);
    } else {
        println!("sample_a\tsample_b\tkinship");
        for (i, j, v) in rows {
            println!(
                "{}\t{}\t{}",
                block.sample_ids[i],
                block.sample_ids[j],
                fmt_f64(v)
            );
        }
    }
    Ok(())
}

fn run_ibis(block: &DosageBlock, args: &Args) -> Result<()> {
    let opts = IbisOptions {
        min_len_bp: args.get_u64("min-len", 2_000_000)?,
        min_snps: args.get_usize("min-snps", 256)?,
        call_ibd2: !args.has("no-ibd2"),
        ..IbisOptions::default()
    };
    let segs = ibis::find_ibd(&block.dosages, &block.positions, block.n_samples, opts)?;
    if args.format()? == "json" {
        let rows: Vec<Value> = segs
            .iter()
            .map(|s| {
                json!({
                    "sample_a": block.sample_ids[s.sample_a],
                    "sample_b": block.sample_ids[s.sample_b],
                    "kind": match s.kind { IbdKind::Ibd1 => "IBD1", IbdKind::Ibd2 => "IBD2" },
                    "start_pos": s.start_pos,
                    "end_pos": s.end_pos,
                    "n_snps": s.n_snps,
                    "n_called": s.n_called,
                    "n_errors": s.n_errors,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        println!("sample_a\tsample_b\tkind\tstart_pos\tend_pos\tn_snps\tn_called\tn_errors");
        for s in segs {
            let kind = match s.kind {
                IbdKind::Ibd1 => "IBD1",
                IbdKind::Ibd2 => "IBD2",
            };
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                block.sample_ids[s.sample_a],
                block.sample_ids[s.sample_b],
                kind,
                s.start_pos,
                s.end_pos,
                s.n_snps,
                s.n_called,
                s.n_errors
            );
        }
    }
    Ok(())
}

fn run_pca(block: &DosageBlock, args: &Args) -> Result<()> {
    let n_components = args.get_usize("components", 10)?;
    let scaler = match args.get("scaler").unwrap_or("patterson") {
        "patterson" => Scaler::Patterson { ploidy: 2.0 },
        "standard" => Scaler::Standard,
        "center" => Scaler::Center,
        other => {
            return Err(
                format!("invalid --scaler {other}; expected patterson|standard|center").into(),
            );
        }
    };
    // Mean-impute missing calls and drop monomorphic sites so PCA runs cleanly on real cohorts.
    if block.n_samples == 0 {
        return Err("PCA requires at least one sample".into());
    }
    let mut keep_vars = 0usize;
    let mut gn = Vec::with_capacity(block.n_variants * block.n_samples);
    for row in block.dosages.chunks_exact(block.n_samples) {
        let mut called = 0u64;
        let mut sum = 0i64;
        let mut min_g = i8::MAX;
        let mut max_g = i8::MIN;
        for &g in row {
            if g >= 0 {
                called += 1;
                sum += i64::from(g);
                min_g = min_g.min(g);
                max_g = max_g.max(g);
            }
        }
        if called == 0 || min_g == max_g {
            continue;
        }
        let mean = sum as f64 / called as f64;
        for &g in row {
            gn.push(if g < 0 { mean } else { g as f64 });
        }
        keep_vars += 1;
    }
    if keep_vars == 0 {
        return Err("no polymorphic variants available for PCA".into());
    }
    let res = pca::pca(&gn, keep_vars, block.n_samples, n_components, scaler)?;
    if args.format()? == "json" {
        let val = json!({
            "sample_ids": block.sample_ids,
            "n_components": res.n_components,
            "explained_variance_ratio": res.explained_variance_ratio,
            "coords": res.coords,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        let header: Vec<String> = (1..=res.n_components).map(|k| format!("PC{k}")).collect();
        println!("sample\t{}", header.join("\t"));
        for (i, sid) in block.sample_ids.iter().enumerate() {
            let vals: Vec<String> = (0..res.n_components)
                .map(|k| fmt_f64(res.coords[i * res.n_components + k]))
                .collect();
            println!("{sid}\t{}", vals.join("\t"));
        }
    }
    Ok(())
}

fn run_ld(input: &str, block: &DosageBlock, args: &Args) -> Result<()> {
    let phased = args.has("phased");
    if phased && detect_format(input) != InputFormat::Trees {
        return Err(
            "--phased is currently supported only on .trees inputs; omit --phased for dosage LD"
                .into(),
        );
    }
    let max_dist = args.get_u64("max-dist", 100_000)?;
    let bin_size = args.get_u64("bin-size", 1_000)?;
    if bin_size == 0 {
        return Err("--bin-size must be positive".into());
    }
    let min_r2 = args.get_f64("min-r2", 0.2)?;
    let mode = args.get("mode").unwrap_or("decay");
    if !matches!(mode, "decay" | "pairs") {
        return Err(format!("invalid --mode {mode}; expected decay or pairs").into());
    }
    let is_json = args.format()? == "json";

    if phased {
        if mode == "pairs" {
            let pairs = ld::phased_bounded_ld(
                &block.dosages,
                &block.positions,
                block.n_samples,
                max_dist,
                min_r2,
            )?;
            if is_json {
                let rows: Vec<Value> = pairs
                    .iter()
                    .map(|p| {
                        json!({
                            "i": p.i,
                            "j": p.j,
                            "distance": p.distance,
                            "d": p.stats.d,
                            "d_prime": p.stats.d_prime,
                            "r": p.stats.r,
                            "r2": p.stats.r2,
                            "n": p.stats.n,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                println!("i\tj\tdistance\td\td_prime\tr\tr2\tn");
                for p in pairs {
                    println!(
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        p.i,
                        p.j,
                        p.distance,
                        fmt_f64(p.stats.d),
                        fmt_f64(p.stats.d_prime),
                        fmt_f64(p.stats.r),
                        fmt_f64(p.stats.r2),
                        p.stats.n
                    );
                }
            }
        } else {
            let bins = ld::phased_ld_decay(
                &block.dosages,
                &block.positions,
                block.n_samples,
                max_dist,
                bin_size,
            )?;
            if is_json {
                let rows: Vec<Value> = bins
                    .iter()
                    .map(|b| {
                        json!({
                            "start": b.start,
                            "end": b.end,
                            "count": b.count,
                            "mean_r2": b.mean_r2,
                            "mean_abs_d_prime": b.mean_abs_d_prime,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                println!("start\tend\tcount\tmean_r2\tmean_abs_d_prime");
                for b in bins {
                    println!(
                        "{}\t{}\t{}\t{}\t{}",
                        b.start,
                        b.end,
                        b.count,
                        fmt_f64(b.mean_r2),
                        fmt_f64(b.mean_abs_d_prime)
                    );
                }
            }
        }
        return Ok(());
    }

    let effective_min_r2 = if mode == "decay" { 0.0 } else { min_r2 };
    let pairs = ld::bounded_ld(
        &block.dosages,
        &block.positions,
        block.n_samples,
        max_dist,
        effective_min_r2,
    )?;
    if mode == "decay" {
        let n_bins = (max_dist / bin_size) as usize + 1;
        let mut counts = vec![0u64; n_bins];
        let mut sums = vec![0.0f64; n_bins];
        for p in pairs {
            let b = (p.distance / bin_size) as usize;
            counts[b] += 1;
            sums[b] += p.r * p.r;
        }
        if is_json {
            let rows: Vec<Value> = (0..n_bins)
                .map(|b| {
                    let s = b as u64 * bin_size;
                    let c = counts[b];
                    json!({
                        "start": s,
                        "end": s + bin_size,
                        "count": c,
                        "mean_r2": if c > 0 { sums[b] / c as f64 } else { f64::NAN },
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows)?);
        } else {
            println!("start\tend\tcount\tmean_r2");
            for b in 0..n_bins {
                let s = b as u64 * bin_size;
                let c = counts[b];
                let mean = if c > 0 { sums[b] / c as f64 } else { f64::NAN };
                println!("{s}\t{}\t{c}\t{}", s + bin_size, fmt_f64(mean));
            }
        }
    } else if is_json {
        let rows: Vec<Value> = pairs
            .iter()
            .map(|p| json!({"i": p.i, "j": p.j, "distance": p.distance, "r": p.r, "r2": p.r * p.r}))
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        println!("i\tj\tdistance\tr\tr2");
        for p in pairs {
            println!(
                "{}\t{}\t{}\t{}\t{}",
                p.i,
                p.j,
                p.distance,
                fmt_f64(p.r),
                fmt_f64(p.r * p.r)
            );
        }
    }
    Ok(())
}

fn run_roh(block: &DosageBlock, args: &Args) -> Result<()> {
    let sample = args.get_usize("sample", 0)?;
    if sample >= block.n_samples {
        return Err(format!(
            "--sample {sample} out of range (n_samples={})",
            block.n_samples
        )
        .into());
    }
    let col: Vec<i8> = (0..block.n_variants)
        .map(|v| block.dosages[v * block.n_samples + sample])
        .collect();
    let opts = RohOptions {
        min_roh: args.get_u64("min-roh", 0)?,
        ..RohOptions::default()
    };
    let res = roh::find_roh(&col, &block.positions, opts)?;
    if args.format()? == "json" {
        let rows: Vec<Value> = res
            .segments
            .iter()
            .map(|s| json!({"start": s.start, "stop": s.stop, "length": s.length, "is_marginal": s.is_marginal}))
            .collect();
        let val = json!({
            "sample": block.sample_ids[sample],
            "froh": res.froh,
            "segments": rows,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!("sample\tstart\tstop\tlength\tis_marginal\tfroh");
        for s in res.segments {
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}",
                block.sample_ids[sample],
                s.start,
                s.stop,
                s.length,
                s.is_marginal,
                fmt_f64(res.froh)
            );
        }
    }
    Ok(())
}

fn parse_pop_sets(spec: &str) -> Result<Vec<Vec<usize>>> {
    spec.split(';')
        .filter(|g| !g.is_empty())
        .map(|g| {
            g.split(',')
                .filter(|x| !x.is_empty())
                .map(|x| {
                    x.parse::<usize>()
                        .map_err(|_| format!("invalid sample index in --pops: {x}").into())
                })
                .collect::<Result<Vec<usize>>>()
        })
        .collect()
}

fn run_tskit(input: &str, args: &Args) -> Result<()> {
    let ts = TreeSequence::open(input)?;
    let stat = args.get("stat").unwrap_or("info");
    let mode = match args.get("mode").unwrap_or("branch") {
        "branch" => StatMode::Branch,
        "site" => StatMode::Site,
        other => return Err(format!("invalid --mode {other}; expected branch or site").into()),
    };
    let is_json = args.format()? == "json";
    match stat {
        "info" => {
            if is_json {
                let val = json!({
                    "num_nodes": ts.num_nodes(),
                    "num_edges": ts.num_edges(),
                    "num_sites": ts.num_sites(),
                    "num_mutations": ts.num_mutations(),
                    "num_samples": ts.num_samples(),
                });
                println!("{}", serde_json::to_string_pretty(&val)?);
            } else {
                println!("num_nodes\tnum_edges\tnum_sites\tnum_mutations\tnum_samples");
                println!(
                    "{}\t{}\t{}\t{}\t{}",
                    ts.num_nodes(),
                    ts.num_edges(),
                    ts.num_sites(),
                    ts.num_mutations(),
                    ts.num_samples()
                );
            }
        }
        "diversity" => {
            let owned = match args.get("pops") {
                Some(spec) => parse_pop_sets(spec)?,
                None => vec![ts.samples.clone()],
            };
            let refs: Vec<&[usize]> = owned.iter().map(Vec::as_slice).collect();
            let vals = ts.diversity(&refs, mode, None, true)?;
            if is_json {
                println!("{}", serde_json::to_string_pretty(&vals)?);
            } else {
                println!("pop\tdiversity");
                for (i, &v) in vals.iter().enumerate() {
                    println!("{i}\t{}", fmt_f64(v));
                }
            }
        }
        "afs" => {
            let owned = match args.get("pops") {
                Some(spec) => parse_pop_sets(spec)?,
                None => vec![ts.samples.clone()],
            };
            if owned.is_empty() || owned[0].is_empty() {
                return Err("--pops must specify at least one sample index".into());
            }
            let vals = ts.allele_frequency_spectrum(&owned[0], mode, true, true)?;
            if is_json {
                println!("{}", serde_json::to_string_pretty(&vals)?);
            } else {
                println!("bin\tvalue");
                for (i, &v) in vals.iter().enumerate() {
                    println!("{i}\t{}", fmt_f64(v));
                }
            }
        }
        other => {
            return Err(format!("unsupported --stat {other}; expected info|diversity|afs").into());
        }
    }
    Ok(())
}

fn run_intervals(input: &str, args: &Args) -> Result<()> {
    let lower = input.to_ascii_lowercase();
    let contig_filter = args.get("contig");
    let merge = args.has("merge");
    let is_json = args.format()? == "json";

    if lower.ends_with(".gff") || lower.ends_with(".gff3") || lower.ends_with(".gtf") {
        let types_owned = args.list("type");
        let type_refs: Option<Vec<&str>> = types_owned
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let feats = intervals::read_gff(input, type_refs.as_deref())?;
        let filtered: Vec<_> = feats
            .iter()
            .filter(|f| contig_filter.is_none_or(|c| f.contig == c))
            .collect();
        if merge {
            let c = contig_filter.ok_or("--merge on GFF/GTF requires --contig")?;
            let merged = intervals::feature_callable_for_contig(&feats, c);
            if is_json {
                let rows: Vec<Value> = merged
                    .iter()
                    .map(|&(s, e)| json!({"contig": c, "start": s, "end": e}))
                    .collect();
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                println!("contig\tstart\tend");
                for (s, e) in merged {
                    println!("{c}\t{s}\t{e}");
                }
            }
            return Ok(());
        }
        if is_json {
            let rows: Vec<Value> = filtered
                .iter()
                .map(|f| {
                    json!({
                        "contig": f.contig,
                        "type": f.feature_type,
                        "start": f.start,
                        "end": f.end,
                        "strand": f.strand.as_str(),
                        "gene_id": f.gene_id(),
                        "gene_name": f.gene_name(),
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows)?);
        } else {
            println!("contig\ttype\tstart\tend\tstrand\tgene_id\tgene_name");
            for f in filtered {
                println!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    f.contig,
                    f.feature_type,
                    f.start,
                    f.end,
                    f.strand.as_str(),
                    f.gene_id().unwrap_or("."),
                    f.gene_name().unwrap_or(".")
                );
            }
        }
        return Ok(());
    }

    let ivs = intervals::read_bed(input)?;
    if merge {
        let c = contig_filter.ok_or("--merge on BED requires --contig")?;
        let merged = intervals::callable_for_contig(&ivs, c);
        if is_json {
            let rows: Vec<Value> = merged
                .iter()
                .map(|&(s, e)| json!({"contig": c, "start": s, "end": e}))
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows)?);
        } else {
            println!("contig\tstart\tend");
            for (s, e) in merged {
                println!("{c}\t{s}\t{e}");
            }
        }
        return Ok(());
    }
    let filtered: Vec<_> = ivs
        .iter()
        .filter(|iv| contig_filter.is_none_or(|c| iv.contig == c))
        .collect();
    if is_json {
        let rows: Vec<Value> = filtered
            .iter()
            .map(|iv| {
                json!({
                    "contig": iv.contig,
                    "start": iv.start,
                    "end": iv.end,
                    "name": iv.name,
                    "score": iv.score,
                    "strand": iv.strand.as_str(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        println!("contig\tstart\tend\tname\tstrand");
        for iv in filtered {
            println!(
                "{}\t{}\t{}\t{}\t{}",
                iv.contig,
                iv.start,
                iv.end,
                iv.name.as_deref().unwrap_or("."),
                iv.strand.as_str()
            );
        }
    }
    Ok(())
}

fn read_f64_table(path: &str) -> Result<(Vec<f64>, usize, usize)> {
    let text = std::fs::read_to_string(path)?;
    let mut vals = Vec::new();
    let mut n_rows = 0usize;
    let mut n_cols = 0usize;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let row: Vec<f64> = line
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<f64>()
                    .map_err(|_| format!("invalid float `{s}` in {path}").into())
            })
            .collect::<Result<Vec<_>>>()?;
        if n_rows == 0 {
            n_cols = row.len();
        } else if row.len() != n_cols {
            return Err(format!("ragged table in {path} at row {}", n_rows + 1).into());
        }
        vals.extend(row);
        n_rows += 1;
    }
    Ok((vals, n_rows, n_cols))
}

fn run_gwas(block: &DosageBlock, args: &Args) -> Result<()> {
    let pheno_path = args.get("pheno").ok_or("gwas requires --pheno <file>")?;
    let (y, yr, yc) = read_f64_table(pheno_path)?;
    if yr != block.n_samples {
        return Err(format!(
            "phenotype rows ({yr}) do not match n_samples ({})",
            block.n_samples
        )
        .into());
    }
    let cov = if let Some(cp) = args.get("covar") {
        let (c, cr, cc) = read_f64_table(cp)?;
        if cr != block.n_samples {
            return Err(format!(
                "covariate rows ({cr}) do not match n_samples ({})",
                block.n_samples
            )
            .into());
        }
        Some((c, cc))
    } else {
        None
    };
    let is_json = args.format()? == "json";
    if args.has("logistic") {
        if yc != 1 {
            return Err("logistic GWAS expects a single binary phenotype column".into());
        }
        let res = gwas::gwas_logistic(
            &block.dosages,
            block.n_variants,
            block.n_samples,
            &y,
            cov.as_ref().map(|(c, _)| c.as_slice()),
            cov.as_ref().map(|(_, k)| *k).unwrap_or(0),
            args.has("firth"),
        )?;
        if is_json {
            let rows: Vec<Value> = (0..res.n_variants)
                .map(|v| {
                    json!({
                        "pos": block.positions[v],
                        "af": res.af[v],
                        "n": res.n_called[v],
                        "beta": res.beta[v],
                        "se": res.se[v],
                        "z": res.z_stat[v],
                        "p": res.p_value[v],
                        "firth": res.firth_used[v],
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows)?);
        } else {
            println!("pos\taf\tn\tbeta\tse\tz\tp\tfirth");
            for v in 0..res.n_variants {
                println!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    block.positions[v],
                    fmt_f64(res.af[v]),
                    res.n_called[v],
                    fmt_f64(res.beta[v]),
                    fmt_f64(res.se[v]),
                    fmt_f64(res.z_stat[v]),
                    res.p_value[v],
                    res.firth_used[v]
                );
            }
        }
    } else {
        let res = gwas::gwas_linear(
            &block.dosages,
            block.n_variants,
            block.n_samples,
            &y,
            yc,
            cov.as_ref().map(|(c, _)| c.as_slice()),
            cov.as_ref().map(|(_, k)| *k).unwrap_or(0),
        )?;
        if is_json {
            let rows: Vec<Value> = (0..res.n_variants)
                .map(|v| {
                    json!({
                        "pos": block.positions[v],
                        "af": res.af[v],
                        "n": res.n_called[v],
                        "beta": &res.beta[v * yc..(v + 1) * yc],
                        "se": &res.se[v * yc..(v + 1) * yc],
                        "t": &res.t_stat[v * yc..(v + 1) * yc],
                        "p": &res.p_value[v * yc..(v + 1) * yc],
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows)?);
        } else {
            println!("pos\ttrait\taf\tn\tbeta\tse\tt\tp");
            for v in 0..res.n_variants {
                for t in 0..yc {
                    let idx = v * yc + t;
                    println!(
                        "{}\t{t}\t{}\t{}\t{}\t{}\t{}\t{}",
                        block.positions[v],
                        fmt_f64(res.af[v]),
                        res.n_called[v],
                        fmt_f64(res.beta[idx]),
                        fmt_f64(res.se[idx]),
                        fmt_f64(res.t_stat[idx]),
                        res.p_value[idx]
                    );
                }
            }
        }
    }
    Ok(())
}

fn run_unrelated(block: &DosageBlock, args: &Args) -> Result<()> {
    let cutoff = args.get_f64("cutoff", 0.0884)?;
    let kin = distance::king_kinship(&block.dosages, block.n_variants, block.n_samples)?;
    let keep = statgen::maximal_independent_set(block.n_samples, &kin, cutoff)?;
    if args.format()? == "json" {
        let ids: Vec<&str> = keep.iter().map(|&i| block.sample_ids[i].as_str()).collect();
        println!("{}", serde_json::to_string_pretty(&ids)?);
    } else {
        println!("sample");
        for i in keep {
            println!("{}", block.sample_ids[i]);
        }
    }
    Ok(())
}

fn run_score(block: &DosageBlock, args: &Args) -> Result<()> {
    let w_path = args
        .get("weights")
        .ok_or("score requires --weights <file>")?;
    let (w, wr, wc) = read_f64_table(w_path)?;
    if wc != 1 || wr != block.n_variants {
        return Err(format!(
            "weights must have {} rows x 1 column (got {wr}x{wc})",
            block.n_variants
        )
        .into());
    }
    let scores = statgen::prs_score(
        &block.dosages,
        block.n_variants,
        block.n_samples,
        &w,
        args.has("impute-mean"),
    )?;
    if args.format()? == "json" {
        let rows: Vec<Value> = block
            .sample_ids
            .iter()
            .zip(&scores)
            .map(|(s, &sc)| json!({"sample": s, "score": sc}))
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        println!("sample\tscore");
        for (s, sc) in block.sample_ids.iter().zip(scores) {
            println!("{s}\t{}", fmt_f64(sc));
        }
    }
    Ok(())
}

fn run_clump(input: &str, block: &DosageBlock, args: &Args) -> Result<()> {
    let phased = args.has("phased");
    if phased && detect_format(input) != InputFormat::Trees {
        return Err(
            "--phased is currently supported only on .trees inputs; omit --phased for dosage clumping"
                .into(),
        );
    }
    let p_path = args.get("pvals").ok_or("clump requires --pvals <file>")?;
    let (pvals, pr, pc) = read_f64_table(p_path)?;
    if pc != 1 || pr != block.n_variants {
        return Err(format!(
            "pvals must have {} rows x 1 column (got {pr}x{pc})",
            block.n_variants
        )
        .into());
    }
    let max_dist = args.get_u64("max-dist", 250_000)?;
    let p1 = args.get_f64("p1", 5e-8)?;
    let p2 = args.get_f64("p2", 1e-2)?;
    let r2 = args.get_f64("r2", 0.1)?;
    let clumps = if phased {
        let pairs = ld::phased_bounded_ld(
            &block.dosages,
            &block.positions,
            block.n_samples,
            max_dist,
            r2,
        )?;
        statgen::ld_clump_from_phased_pairs(&pvals, &pairs, p1, p2, r2)?
    } else {
        let pairs = ld::bounded_ld(
            &block.dosages,
            &block.positions,
            block.n_samples,
            max_dist,
            r2,
        )?;
        statgen::ld_clump_from_dosage_pairs(&pvals, &pairs, p1, p2, r2)?
    };
    if args.format()? == "json" {
        let rows: Vec<Value> = clumps
            .iter()
            .map(|c| {
                json!({
                    "index": c.index,
                    "pos": block.positions[c.index],
                    "p": c.p_value,
                    "members": c.members,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        println!("index\tpos\tp\tn_members\tmembers");
        for c in clumps {
            let mem: Vec<String> = c.members.iter().map(ToString::to_string).collect();
            println!(
                "{}\t{}\t{}\t{}\t{}",
                c.index,
                block.positions[c.index],
                c.p_value,
                c.members.len(),
                if mem.is_empty() {
                    ".".to_owned()
                } else {
                    mem.join(",")
                }
            );
        }
    }
    Ok(())
}

fn run_admixture(block: &DosageBlock, args: &Args) -> Result<()> {
    let opts = AdmixtureOptions {
        k: args.get_usize("k", 2)?,
        max_iter: args.get_usize("max-iter", 200)?,
        tol: args.get_f64("tol", 1e-4)?,
        seed: args.get_u64("seed", 42)?,
        accelerate: true,
    };
    let res = admixture::admixture_em(&block.dosages, block.n_variants, block.n_samples, opts)?;
    if args.format()? == "json" {
        let val = json!({
            "k": res.k,
            "n_samples": res.n_samples,
            "n_variants": res.n_variants,
            "log_likelihood": res.log_likelihood,
            "iterations": res.iterations,
            "converged": res.converged,
            "sample_ids": block.sample_ids,
            "q": res.q,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        let header: Vec<String> = (1..=res.k).map(|c| format!("Q{c}")).collect();
        println!("sample\t{}", header.join("\t"));
        for (i, sid) in block.sample_ids.iter().enumerate() {
            let vals: Vec<String> = (0..res.k).map(|c| fmt_f64(res.q[i * res.k + c])).collect();
            println!("{sid}\t{}", vals.join("\t"));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Command {
    Windows,
    Qc,
    Grm,
    King,
    Ibis,
    Pca,
    Ld,
    Roh,
    Tskit,
    Intervals,
    Gwas,
    Unrelated,
    Score,
    Clump,
    Admixture,
}

impl Command {
    fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "windows" => Self::Windows,
            "qc" => Self::Qc,
            "grm" => Self::Grm,
            "king" => Self::King,
            "ibis" => Self::Ibis,
            "pca" => Self::Pca,
            "ld" => Self::Ld,
            "roh" => Self::Roh,
            "tskit" => Self::Tskit,
            "intervals" => Self::Intervals,
            "gwas" => Self::Gwas,
            "unrelated" => Self::Unrelated,
            "score" => Self::Score,
            "clump" => Self::Clump,
            "admixture" => Self::Admixture,
            other => return Err(format!("unknown command `{other}`; run `helixx --help`").into()),
        })
    }

    fn requires_dosages(self) -> bool {
        !matches!(
            self,
            Self::Windows | Self::Qc | Self::Tskit | Self::Intervals
        )
    }

    fn run(self, input: &str, shared_block: Option<&DosageBlock>, args: &Args) -> Result<()> {
        match self {
            Self::Windows => run_windows(input, args),
            Self::Qc => run_qc(input, args),
            Self::Tskit => run_tskit(input, args),
            Self::Intervals => run_intervals(input, args),
            _ => {
                let owned;
                let block = match shared_block {
                    Some(b) => b,
                    None => {
                        owned = load_dosages_any(input, args)?;
                        &owned
                    }
                };
                match self {
                    Self::Grm => run_grm(block, args),
                    Self::King => run_king(block, args),
                    Self::Ibis => run_ibis(block, args),
                    Self::Pca => run_pca(block, args),
                    Self::Ld => run_ld(input, block, args),
                    Self::Roh => run_roh(block, args),
                    Self::Gwas => run_gwas(block, args),
                    Self::Unrelated => run_unrelated(block, args),
                    Self::Score => run_score(block, args),
                    Self::Clump => run_clump(input, block, args),
                    Self::Admixture => run_admixture(block, args),
                    Self::Windows | Self::Qc | Self::Tskit | Self::Intervals => unreachable!(),
                }
            }
        }
    }
}

fn parse_commands(raw: &str) -> Result<Vec<(&str, Command)>> {
    let mut cmds: Vec<(&str, Command)> = Vec::new();
    for part in raw.split(',') {
        let c = part.trim();
        if c.is_empty() {
            return Err(format!("empty command in `{raw}`").into());
        }
        let cmd = Command::from_name(c)?;
        if !cmds.iter().any(|(name, _)| *name == c) {
            cmds.push((c, cmd));
        }
    }
    Ok(cmds)
}

fn run() -> Result<()> {
    let argv: Vec<String> = env::args().skip(1).collect();
    if argv.is_empty() || argv[0] == "--help" || argv[0] == "-h" {
        print!("{USAGE}");
        return Ok(());
    }
    let cmds = parse_commands(argv[0].as_str())?;
    let args = Args::parse(&argv[1..])?;
    if args.has("help") {
        print!("{USAGE}");
        return Ok(());
    }
    let threads = args.get_usize("threads", 1)?;
    if threads == 0 {
        return Err("--threads must be >= 1".into());
    }
    let mut pcfg = progress::get_config();
    if args.has("quiet") {
        pcfg.mode = ProgressMode::Never;
    } else if let Some(p) = args.get("progress") {
        pcfg.mode = match p {
            "auto" => ProgressMode::Auto,
            "always" => ProgressMode::Always,
            "never" => ProgressMode::Never,
            other => {
                return Err(
                    format!("invalid --progress {other}; expected auto, always, or never").into(),
                );
            }
        };
    }
    progress::set_config(ProgressConfig { ..pcfg });
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global();
    let input = args
        .positional
        .first()
        .ok_or_else(|| format!("missing <input> for command `{}`", argv[0]))?;
    // When multiple dosage-based commands are requested, load & decompress the store once.
    let dosage_count = cmds.iter().filter(|(_, c)| c.requires_dosages()).count();
    let shared_block = if dosage_count > 1 {
        Some(load_dosages_any(input, &args)?)
    } else {
        None
    };
    let multi = cmds.len() > 1;
    let is_json = args.format()? == "json";
    for (idx, (name, cmd)) in cmds.iter().enumerate() {
        if multi && !is_json {
            if idx > 0 {
                println!();
            }
            println!("# {name}");
        }
        cmd.run(input, shared_block.as_ref(), &args)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
