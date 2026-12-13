//! Offline conditional audit, not linked to a scanner. Each input row is
//! version, ECC number (L M Q H = 0..3), mask and row-major measured bits
//! (1 is dark, ? is missing), separated by whitespace. Optionally pass "light" to trust
//! the other sign. Only the data stream can be checked, not function ink.
//! The output is a diagnostic record, never an SDK decode.
use qristal_codec::{
    block_evidence::BlockEvidence, syndrome::Distance, DecodedFormat, EcLevel, SoftGrid, Version,
};
use std::fmt::Write;
use std::io::{self, BufRead};

fn run(line: &str, trusted: u8) -> Option<String> {
    let mut p = line.split_ascii_whitespace();
    let v = Version::new(p.next()?.parse().ok()?)?;
    let ec_level = *EcLevel::ALL.get(p.next()?.parse::<usize>().ok()?)?;
    let mask = p.next()?.parse().ok()?;
    let bits = p.next()?.as_bytes();
    if p.next().is_some()
        || bits.len() != v.matrix_size().pow(2)
        || !bits.iter().all(|x| matches!(x, b'0' | b'1' | b'?'))
    {
        return None;
    }
    let llr = bits
        .iter()
        .map(|&x| match x {
            b'1' => -1.,
            b'0' => 1.,
            _ => 0.,
        })
        .collect();
    let grid = SoftGrid::new(v.matrix_size(), llr)?;
    let u = bits
        .iter()
        .map(|&x| u8::from(x != trusted))
        .collect::<Vec<_>>();
    let layout = DecodedFormat {
        ec_level,
        mask,
        hamming_errors: 0,
        score: 0.,
    };
    let ev = BlockEvidence::measure(&grid, layout, &u, || true)?;
    let mut s = String::new();
    let mut correction = Vec::new();
    let mut unique = true;
    for i in 0..ev.block_count() {
        let result = ev.audit_puncture(i, || true)?;
        let dist = match result.separation {
            Distance::Exact(x) => x.to_string(),
            Distance::ProvenLower(x) => format!(">={x}"),
            _ => return None,
        };
        if i != 0 {
            s.push(';');
        }
        write!(
            s,
            "{},{},{},{},{}",
            result.nullity,
            result.checks_left,
            dist,
            result.supports,
            u8::from(result.empty_support_matches)
        )
        .ok()?;
        unique &= result.unique_delta.is_some();
        correction.push(result.unique_delta.unwrap_or_default());
    }
    s.push('\t');
    if unique {
        for p in ev.sites() {
            let unmasked =
                (ev.block(p.block)?.0[p.symbol] ^ correction[p.block][p.symbol]) & p.mask != 0;
            let flip =
                qristal_codec::tables::mask_bit(mask, p.module / grid.size, p.module % grid.size);
            s.push(if unmasked ^ flip { '1' } else { '0' });
        }
    } else {
        s.push('-');
    }
    Some(s)
}
fn main() -> io::Result<()> {
    let trusted = match std::env::args().nth(1).as_deref() {
        None | Some("dark") => b'1',
        Some("light") => b'0',
        _ => return Err(io::ErrorKind::InvalidInput.into()),
    };
    for line in io::stdin().lock().lines() {
        println!(
            "{}",
            run(&line?, trusted).ok_or(io::ErrorKind::InvalidData)?
        );
    }
    Ok(())
}
