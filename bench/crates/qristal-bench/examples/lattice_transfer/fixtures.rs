//! Strict reader for the three-line, 8-bit P5 files emitted by this bench.
//! The control sidecar (including pose and visible area) must never be opened.
use super::Frame;
use std::{collections::HashSet, fs, io, path::Path};

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid fixture")
}

fn pgm(raw: &[u8]) -> io::Result<(usize, usize, &[u8])> {
    let mut parts = raw.splitn(4, |&b| b == b'\n');
    if parts.next() != Some(b"P5".as_slice()) {
        return Err(invalid());
    }
    let mut dims = std::str::from_utf8(parts.next().ok_or_else(invalid)?)
        .map_err(|_| invalid())?
        .split_ascii_whitespace();
    let mut dimension = || {
        dims.next()
            .and_then(|d| d.parse::<usize>().ok())
            .filter(|&d| d > 0)
            .ok_or_else(invalid)
    };
    let width = dimension()?;
    let height = dimension()?;
    if dims.next().is_some() || parts.next() != Some(b"255".as_slice()) {
        return Err(invalid());
    }
    let pixels = parts.next().ok_or_else(invalid)?;
    if width.checked_mul(height) != Some(pixels.len()) {
        return Err(invalid());
    }
    Ok((width, height, pixels))
}

fn payload(label: &str) -> io::Result<Vec<u8>> {
    let Some(hex) = label.strip_prefix("hex:") else {
        return Ok(label.as_bytes().to_vec());
    };
    if hex.len() % 2 != 0 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid());
    }
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| invalid()))
        .collect()
}

pub(super) fn read(root: &Path) -> io::Result<Vec<Frame>> {
    let dir = root.join("fixtures");
    let index = fs::read_to_string(dir.join("scenes.tsv"))?;
    let mut names = HashSet::new();
    let mut frames = Vec::new();
    for row in index.lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let name = fields[0];
        if fields.len() != 4
            || name.is_empty()
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
            || !names.insert(name)
        {
            return Err(invalid());
        }
        let raw = fs::read(dir.join(format!("{name}.pgm")))?;
        let (width, height, pixels) = pgm(&raw)?;
        frames.push(Frame {
            name: name.to_owned(),
            width,
            height,
            gray: pixels.to_vec(),
            expected: payload(fields[3])?,
        });
    }
    if frames.is_empty() {
        return Err(invalid());
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_is_exact_bytes() {
        assert_eq!(payload("a b ").unwrap(), b"a b ");
        assert_eq!(payload("hex:0009Ff80").unwrap(), [0, 9, 255, 128]);
        for x in ["hex:1", "hex:가", "hex:zz", "hex:+1"] {
            assert!(payload(x).is_err());
        }
    }

    #[test]
    fn preserve_first_pixel_and_reject_truncation() {
        let (w, h, data) = pgm(b"P5\n2 1\n255\n\n ").unwrap();
        assert_eq!((w, h, data), (2, 1, b"\n ".as_slice()));
        for raw in [
            b"P5\n2 1\n255\nX".as_slice(),
            b"P5\n0 1\n255\n",
            b"P5\n18446744073709551615 2\n255\n",
            b"P5\n1 1\n256\nX",
            b"P5\n1 1 2\n255\nX",
            b"P2\n2 1\n255\nXY",
            b"P5\n1 1\n255\nXY",
        ] {
            assert!(pgm(raw).is_err());
        }
    }
}
