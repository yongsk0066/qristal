use qristal_ffi::{qristal_decode_planar_wire, qristal_engine_create, qristal_engine_destroy};

#[test]
fn noise_frames_with_tight_final_rows_return_valid_empty_results() {
    let engine = qristal_engine_create();
    assert!(!engine.is_null());
    let mut state = 0xbf639a71_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut wire = [0u8; 256];
    for case in 0..128 {
        let width = 1 + next() as usize % 96;
        let height = 1 + next() as usize % 64;
        let pixel = 1 + case % 4;
        let span = (width - 1) * pixel + 1;
        let row = span + next() as usize % 17;
        let offset = case % 9;
        let mut buf = vec![0xa5; offset + row * (height - 1) + span];
        for y in 0..height {
            for x in 0..width {
                buf[offset + y * row + x * pixel] = next() as u8;
            }
        }
        // The slice contains exactly the accessible image extent, including row padding
        // between rows and no padding beyond the last pixel.
        let n = unsafe {
            qristal_decode_planar_wire(
                engine,
                buf[offset..].as_ptr(),
                width,
                height,
                row,
                pixel,
                0,
                42,
                1,
                0,
                wire.as_mut_ptr(),
                wire.len(),
            )
        };
        assert!((72..=wire.len()).contains(&n));
        assert_eq!(&wire[..4], b"QRS1");
        assert_eq!(u32::from_le_bytes(wire[4..8].try_into().unwrap()), 0);
    }
    unsafe { qristal_engine_destroy(engine) };
}
