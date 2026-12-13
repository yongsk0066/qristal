//! Stream training source matrices from explicit "version EC mask hex" records.
//! Only the encoder sees these raw bytes. The observer gets a PGM.
use qristal_codec::{encode_bytes, EcLevel, EncodeOptions, Version};
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for row in io::stdin().lines() {
        let row = row?;
        let mut fields = row.split_whitespace();
        let version = Version::new(fields.next().ok_or("missing version")?.parse()?);
        let ec_level = match fields.next() {
            Some("M") => EcLevel::M,
            Some("L") => EcLevel::L,
            Some("Q") => EcLevel::Q,
            Some("H") => EcLevel::H,
            _ => return Err("expected L M Q H".into()),
        };
        let mask = Some(fields.next().ok_or("missing mask")?.parse()?);
        let raw = fields.next().ok_or("missing hex")?;
        if fields.next().is_some() || !raw.is_ascii() || raw.len() % 2 != 0 {
            return Err("invalid record".into());
        }
        let data = (0..raw.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&raw[i..i + 2], 16))
            .collect::<Result<Vec<_>, _>>()?;
        let qr = encode_bytes(
            &data,
            EncodeOptions {
                version,
                ec_level,
                mask,
                emit_utf8_eci: false,
            },
        )
        .map_err(|_| "invalid source symbol")?;
        output.write_all(
            &qr.modules
                .into_iter()
                .map(|b| b'0' + b)
                .collect::<Vec<u8>>(),
        )?;
        output.write_all(b"\n")?;
    }
    output.flush()?;
    Ok(())
}
