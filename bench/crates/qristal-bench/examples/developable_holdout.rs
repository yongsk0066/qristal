//! Independent camera test for the lattice scheduler. All surfaces are ruled
//! strips. Inverse ray intersection, pixel integration and exposure are local
//! to this example. The only shared image content is the encoded binary QR.
//! Usage: developable_holdout <new-directory> [first-index] [per-family]
use qristal_codec::{decode_soft_grid, encode_bytes, EcLevel, EncodeOptions, Version};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
};
type V = [f64; 3];
fn add(a: V, b: V, t: f64) -> V {
    [0, 1, 2].map(|i| a[i] + b[i] * t)
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) >> 32) as u32
    }
    fn draw(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * (self.next() as f64 / 4294967296.)
    }
}
struct Strip {
    lo: f64,
    hi: f64,
    origin: V,
    across: V,
    along: V,
    normal: V,
}
fn surface(seed: &mut Rng, kind: usize) -> (Vec<Strip>, f64, f64) {
    let pitch = if kind == 0 {
        seed.draw(42., 67.)
    } else {
        seed.draw(-20., 21.)
    };
    let yaw = seed.draw(-18., 18.);
    let (sz, cz) = seed.draw(-38., 38.).to_radians().sin_cos();
    let (sx, cx) = pitch.to_radians().sin_cos();
    let (sy, cy) = yaw.to_radians().sin_cos();
    let rot = |[x, y, z]: V| {
        let (yy, zz) = (cx * y - sx * z, sx * y + cx * z);
        let (xx, zz) = (cy * x + sy * zz, -sy * x + cy * zz);
        [cz * xx - sz * yy, sz * xx + cz * yy, zz]
    };
    let angle = seed.draw(-90., 90.);
    let (s, c) = angle.to_radians().sin_cos();
    let intervals = match kind {
        0 => vec![(1., 0.)],
        1 => vec![
            (seed.draw(-0.32, -0.12), seed.draw(-43., -15.)),
            (seed.draw(0.04, 0.22), seed.draw(16., 47.)),
            (1., seed.draw(-40., -10.)),
        ],
        2 => {
            let a = seed.draw(28., 50.);
            (0..14)
                .map(|i| ((i + 1) as f64 / 7. - 1., a * ((i as f64 + 0.5) / 7. - 1.)))
                .collect()
        }
        _ => vec![
            (seed.draw(-0.38, -0.24), seed.draw(18., 44.)),
            (seed.draw(-0.17, -0.02), seed.draw(-48., -17.)),
            (seed.draw(0.09, 0.28), seed.draw(22., 50.)),
            (1., seed.draw(-39., -15.)),
        ],
    };
    let mut lo = -1.;
    let mut pt = [0.; 3];
    let mut center = [0.; 3];
    let mut strips = Vec::new();
    for (hi, angle) in intervals {
        let (a, b) = angle.to_radians().sin_cos();
        let across = rot([c * b, s * b, a]);
        let along = rot([-s, c, 0.]);
        let normal = cross(across, along);
        if lo <= 0. && hi > 0. {
            center = add(pt, across, -lo);
        }
        strips.push(Strip {
            lo,
            hi,
            origin: pt,
            across,
            along,
            normal,
        });
        pt = add(pt, across, hi - lo);
        lo = hi;
    }
    for f in &mut strips {
        f.origin = add(f.origin, center, -1.);
    }
    (strips, s, c)
}
/// The scorer alone sees simulator coordinates. Only gray is passed to
/// an ordinary engine. The sharp control uses the same noise and response.
struct Capture {
    gray: Vec<u8>,
    sharp: Vec<u8>,
    centers: Vec<[f64; 2]>,
    exposure_px: f64,
}

fn render(seed: &mut Rng, kind: usize, side: usize, n: usize, modules: &[u8]) -> Capture {
    let (strips, s, c) = surface(seed, kind);
    let fill = if kind == 0 {
        seed.draw(0.52, 0.69)
    } else {
        seed.draw(0.38, 0.71)
    };
    let depth = seed.draw(1.65, 3.1);
    let focal = depth * side as f64 * fill;
    let shift = seed.draw(-0.03, 0.03);
    let gamma = seed.draw(0.79, 1.24);
    let width = 0.5 + 3. / n as f64;
    // Forward material coordinates -> camera. This uses the inverse of the
    // rotation applied to (u, v) below. The -0.5 reports pixel-center indices.
    let centers = (0..n * n)
        .map(|i| {
            let r = ((i / n) as f64 + 0.5) / n as f64 - 0.5;
            let k = ((i % n) as f64 + 0.5) / n as f64 - 0.5;
            let (u, v) = (s * r + c * k, c * r - s * k);
            let a = strips.iter().find(|a| a.lo <= u && u < a.hi).unwrap();
            let [x, y, z] = add(add(a.origin, a.across, u - a.lo), a.along, v);
            [
                side as f64 * (0.5 + shift) + focal * x / (z + depth) - 0.5,
                side as f64 * (0.5 - shift) + focal * y / (z + depth) - 0.5,
            ]
        })
        .collect();
    let mut raw = vec![0.; side * side];
    for y in 0..side {
        for x in 0..side {
            let mut shade = 0.;
            for (px, py) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                let dx = (x as f64 + px - side as f64 * (0.5 + shift)) / focal;
                let dy = (y as f64 + py - side as f64 * (0.5 - shift)) / focal;
                let ray = [dx, dy, 1.];
                let mut z = f64::INFINITY;
                let mut color = 0.53 + 0.23 * dx - 0.09 * dy;
                for a in &strips {
                    let p = add(a.origin, [0., 0., 1.], depth);
                    let den = dot(a.normal, ray);
                    if den.abs() < 1e-7 {
                        continue;
                    }
                    let t = dot(a.normal, p) / den;
                    if t <= 0. || t >= z {
                        continue;
                    }
                    let loc = [t * dx - p[0], t * dy - p[1], t - p[2]];
                    let u = dot(a.across, loc) + a.lo;
                    if u < a.lo || u >= a.hi {
                        continue;
                    }
                    let v = dot(a.along, loc);
                    let (r, k) = (s * u + c * v, c * u - s * v);
                    if r.abs() > width || k.abs() > width {
                        continue;
                    }
                    let cell = |a: f64| (((a + 0.5) * n as f64) as usize).min(n - 1);
                    let dark =
                        r.abs() < 0.5 && k.abs() < 0.5 && modules[cell(r) * n + cell(k)] != 0;
                    color = (if dark { 0.072 } else { 0.965 })
                        * (0.55 + 0.44 * a.normal[2].abs() - 0.1 * a.normal[0] + 0.14 * k);
                    z = t;
                }
                shade += color;
            }
            raw[y * side + x] = shade * 0.25;
        }
    }
    // Pixel-domain exposure after visibility. Sensor noise follows integration.
    let length = if kind == 0 {
        seed.draw(3.5, 13.5)
    } else {
        seed.draw(0.4, 2.6)
    };
    let (sine, cosine) = seed.draw(-55., 55.).to_radians().sin_cos();
    let taps = (length * 1.5).ceil() as usize | 1;
    let mut out = vec![0; side * side];
    let mut sharp = vec![0; side * side];
    for (i, b) in out.iter_mut().enumerate() {
        let mut value = 0.;
        for j in 0..taps {
            let d = length * ((j as f64 + 0.5) / taps as f64 - 0.5);
            let x = ((i % side) as f64 + cosine * d).clamp(0., (side - 1) as f64 - 1e-6);
            let y = ((i / side) as f64 + sine * d).clamp(0., (side - 1) as f64 - 1e-6);
            let p = y as usize * side + x as usize;
            let (xx, yy) = (x.fract(), y.fract());
            value += (1. - yy) * ((1. - xx) * raw[p] + xx * raw[p + 1])
                + yy * ((1. - xx) * raw[p + side] + xx * raw[p + side + 1]);
        }
        let noise = seed.draw(-7., 7.) + seed.draw(-4., 4.);
        sharp[i] = (raw[i].max(0.).powf(gamma) * 255. + noise)
            .round()
            .clamp(0., 255.) as u8;
        *b = ((value / taps as f64).max(0.).powf(gamma) * 255. + noise)
            .round()
            .clamp(0., 255.) as u8;
    }
    Capture {
        gray: out,
        sharp,
        centers,
        exposure_px: length,
    }
}

fn oracle(gray: &[u8], side: usize, n: usize, centers: &[[f64; 2]], payload: &str) -> bool {
    let samples =
        qristal_vision::chart_atlas::sample_adaptive_soft_grid(gray, side, side, centers, n, None);
    decode_soft_grid(&samples, true).is_some_and(|p| p.raw_bytes == payload.as_bytes())
}

fn main() -> std::io::Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let base = args.get(1).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Usage: developable_holdout <new-directory> [first-index] [per-family]",
        )
    })?;
    let dir = PathBuf::from(base).join("fixtures");
    let start = args.get(2).map_or(0, |v| v.parse::<usize>().unwrap());
    let count = args.get(3).map_or(96, |v| v.parse::<usize>().unwrap());
    fs::create_dir_all(&dir)?;
    let mut controls = BufWriter::new(File::create_new(PathBuf::from(base).join("controls.tsv"))?);
    writeln!(
        controls,
        "case\tn\twidth\tmask\tec\texposure_px\toutside\ttrue_centers\ttrue_centers_sharp"
    )?;
    let mut index = BufWriter::new(File::create_new(dir.join("scenes.tsv"))?);
    for (i, family) in ["tilt", "crease", "bend", "accordion"].iter().enumerate() {
        for j in start..start + count {
            let seed = 0x1780f84dab1828f3
                ^ (j as u64).wrapping_mul(0xaef7939817685b79)
                ^ ((i as u64) << 59);
            let mut rnd = Rng(seed);
            let version = 2 + (j / 8 % 6) as u8;
            let mask = (j % 8) as u8;
            let level =
                [EcLevel::L, EcLevel::M, EcLevel::Q, EcLevel::H][(j / 8 + j % 8 + j / 48) % 4];
            let payload = format!("X{:08X}{:04X}", rnd.next(), rnd.next() & 0xffff);
            let qr = encode_bytes(
                payload.as_bytes(),
                EncodeOptions {
                    version: Version::new(version),
                    ec_level: level,
                    mask: Some(mask),
                    emit_utf8_eci: false,
                },
            )
            .unwrap();
            let side = [448, 576, 704][rnd.next() as usize % 3];
            let name = format!("ablation-dev-{family}-{j:04}");
            let mut file = File::create_new(dir.join(format!("{name}.pgm")))?;
            write!(file, "P5\n{side} {side}\n255\n")?;
            let capture = render(&mut rnd, i, side, qr.size, &qr.modules);
            file.write_all(&capture.gray)?;
            let outside = capture
                .centers
                .iter()
                .filter(|p| p.iter().any(|&x| x < 0. || x > (side - 1) as f64))
                .count();
            let measured = oracle(&capture.gray, side, qr.size, &capture.centers, &payload);
            let sharp = oracle(&capture.sharp, side, qr.size, &capture.centers, &payload);
            writeln!(
                controls,
                "{name}\t{}\t{side}\t{mask}\t{level:?}\t{:.5}\t{outside}\t{measured}\t{sharp}",
                qr.size, capture.exposure_px
            )?;
            writeln!(index, "{name}\t{family}\t{seed}\t{payload}")?;
        }
    }
    index.flush()?;
    controls.flush()
}
