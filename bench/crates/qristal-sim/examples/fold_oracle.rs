//! Output exact simulator module centers and labels, separately from the decoder's inputs.
use qristal_sim::{axis22_multifold_cases, render_scene_with_probes};
use std::{
    env,
    io::{self, Write},
};

fn main() -> io::Result<()> {
    let level: usize = env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("Axis 22 level 1..7");
    let (req, _) = axis22_multifold_cases()
        .into_iter()
        .nth(level.checked_sub(1).expect("level >= 1"))
        .expect("level <= 7");
    let n = req.matrix_n;
    let mut uv = vec![(0., 0.), (1., 0.), (1., 1.), (0., 1.)];
    for r in 0..n {
        for c in 0..n {
            uv.push(((c as f64 + 0.5) / n as f64, (r as f64 + 0.5) / n as f64));
        }
    }
    let (_, points) = render_scene_with_probes(&req, &uv);
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "u,v,x_edge,y_edge,dark")?;
    for (i, (&(u, v), p)) in uv.iter().zip(points).enumerate() {
        let bit = i.checked_sub(4).map_or(-1, |cell| req.matrix[cell] as i32);
        writeln!(out, "{u:.10},{v:.10},{:.10},{:.10},{bit}", p.x, p.y)?;
    }
    Ok(())
}
