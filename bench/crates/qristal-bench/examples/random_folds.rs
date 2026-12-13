//! Fixed, balanced multi-fold challenge with no Axis 22 pose templates.
//! Usage: random_folds <new-directory> [first-replicate] [replicate-count]
//! Only scenes.tsv and PGM are required to time a decoder. controls.tsv is
//! written separately, solely to diagnose failures at known module centers.
use qristal_codec::{decode_soft_grid, encode_bytes, EcLevel, EncodeOptions, Version};
use qristal_sim::{render_scene_with_probes, CreaseFold, SceneReq};
use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::PathBuf,
};

// One stream per scene. A change to the byte distribution must not move any
// hinge or advance the simulator's photometric noise sequence.
struct Draw(u64);
impl Draw {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) >> 32) as u32
    }
    fn between(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * (f64::from(self.next()) / 4294967296.)
    }
}

fn sample_scene(
    seed: u64,
    version: u8,
    mask: u8,
    level: EcLevel,
    many: bool,
) -> (SceneReq, [u8; 12]) {
    let mut content = Draw(seed ^ 0x6b8264714c31a489);
    let data = core::array::from_fn(|_| content.next() as u8);
    let qr = encode_bytes(
        &data,
        EncodeOptions {
            version: Version::new(version),
            mask: Some(mask),
            ec_level: level,
            emit_utf8_eci: false,
        },
    )
    .unwrap();
    let mut rng = Draw(seed);
    let noise_seed = rng.next();
    let side = [480, 576, 704][rng.next() as usize % 3];
    let count = if many { 3 + rng.next() % 2 } else { 2 };
    let sign = if rng.next() & 1 == 0 { 1. } else { -1. };
    let creases = (0..count)
        .map(|j| CreaseFold {
            hinge: rng.between(0.26, 0.74),
            angle_deg: rng.between(0., 360.),
            fold_deg: if j % 2 == 0 { sign } else { -sign } * rng.between(16., 44.),
        })
        .collect();
    let req = SceneReq {
        width: side,
        height: side,
        seed: noise_seed,
        matrix: qr.modules,
        matrix_n: qr.size,
        fill_ratio: rng.between(0.52, 0.72),
        pitch_deg: rng.between(-23., 23.),
        yaw_deg: rng.between(-23., 23.),
        roll_deg: rng.between(-45., 45.),
        extra_creases: creases,
        lambertian_strength: rng.between(0.2, 0.7),
        blur_sigma: rng.between(0.2, 1.05),
        noise_sigma: rng.between(1., 4.),
        background: if rng.next() & 1 == 0 { 5 } else { 237 },
        ..SceneReq::default()
    };
    (req, data)
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let root = PathBuf::from(args.get(1).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "pass a new output directory")
    })?);
    let start = args.get(2).map_or(0, |x| x.parse::<u32>().unwrap());
    let count = args.get(3).map_or(2, |x| x.parse::<u32>().unwrap());
    let dir = root.join("fixtures");
    fs::create_dir_all(&dir)?;
    let mut scenes = BufWriter::new(File::create_new(dir.join("scenes.tsv"))?);
    let mut controls = BufWriter::new(File::create_new(root.join("controls.tsv"))?);
    writeln!(
        controls,
        "case\tn\twidth\tmask\tec\tfolds\toutside\ttrue_centers\tseed"
    )?;
    for rep in start..start + count {
        for v in [2, 3, 4, 5, 6, 7, 9, 12] {
            for mask in 0..8 {
                for (ix, level) in [EcLevel::L, EcLevel::M, EcLevel::Q, EcLevel::H]
                    .into_iter()
                    .enumerate()
                {
                    let id = (u64::from(rep) << 16)
                        | (u64::from(v) << 8)
                        | (u64::from(mask) << 2)
                        | ix as u64;
                    let seed = 0xe23a0e328891bdebu64 ^ id.wrapping_mul(0xa12077f276e98a83);
                    let (scene, raw) = sample_scene(seed, v, mask, level, rep % 2 == 1);
                    let n = scene.matrix_n;
                    let side = scene.width;
                    let uv: Vec<_> = (0..n * n)
                        .map(|i| {
                            (
                                ((i % n) as f64 + 0.5) / n as f64,
                                ((i / n) as f64 + 0.5) / n as f64,
                            )
                        })
                        .collect();
                    let (image, points) = render_scene_with_probes(&scene, &uv);
                    assert_eq!(points.len(), n * n);
                    // The renderer casts rays through (x + 0.5, y + 0.5).
                    // The decoder takes zero-based pixel-center indices.
                    let xy: Vec<_> = points.iter().map(|p| [p.x - 0.5, p.y - 0.5]).collect();
                    let outside = xy
                        .iter()
                        .filter(|p| p.iter().any(|&x| !(0.0..=(side - 1) as f64).contains(&x)))
                        .count();
                    let grid = qristal_vision::chart_atlas::sample_adaptive_soft_grid(
                        &image.gray,
                        side,
                        side,
                        &xy,
                        n,
                        None,
                    );
                    let ok = decode_soft_grid(&grid, true).is_some_and(|d| d.raw_bytes == raw);
                    let folds = scene.extra_creases.len();
                    let name = format!("ablation-draw-{folds}-v{v:02}-{level:?}-m{mask}-r{rep}");
                    let mut fp = File::create_new(dir.join(format!("{name}.pgm")))?;
                    write!(fp, "P5\n{side} {side}\n255\n")?;
                    fp.write_all(&image.gray)?;
                    write!(scenes, "{name}\t{folds}\t{seed}\thex:")?;
                    for b in raw {
                        write!(scenes, "{b:02x}")?;
                    }
                    writeln!(scenes)?;
                    writeln!(
                        controls,
                        "{name}\t{n}\t{side}\t{mask}\t{level:?}\t{folds}\t{outside}\t{ok}\t{}",
                        scene.seed
                    )?;
                }
            }
        }
    }
    scenes.flush()?;
    controls.flush()
}
