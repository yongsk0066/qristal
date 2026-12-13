//! Export the original ablation inputs and their expected text for monitor/camera testing.
use std::{env, fs, io::Write, path::PathBuf};

fn main() -> std::io::Result<()> {
    let dir = PathBuf::from(env::args_os().nth(1).expect("expected output directory"));
    fs::create_dir_all(&dir)?;
    let mut manifest = fs::File::create(dir.join("scenes.tsv"))?;
    for scene in qristal_sim::build_theoretical_ablation_suite() {
        let mut image = fs::File::create(dir.join(format!("{}.pgm", scene.id)))?;
        write!(image, "P5\n{} {}\n255\n", scene.width, scene.height)?;
        let gray: Vec<_> = scene.rgba.chunks_exact(4).map(|px| px[0]).collect();
        image.write_all(&gray)?;
        writeln!(
            manifest,
            "{}\t{}\t{}\t{}",
            scene.id, scene.axis, scene.level, scene.expected_payload
        )?;
    }
    Ok(())
}
