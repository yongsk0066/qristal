//! Deterministic frame fuzz regression, including malformed public ImageView literals.
use qristal_vision::{DecodeConfig, ImageView, PixelFormat, VisionEngine};

#[test]
fn strided_frames_reject_truncation_and_survive_random_pixels() {
    let mut engine = VisionEngine::new();
    let mut state = 0x3141_5926_5358_9793u64;
    let mut gen = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    #[cfg(feature = "std")]
    let clock = qristal_vision::StdClock::new();
    #[cfg(not(feature = "std"))]
    let clock = qristal_vision::FixedClock(0);
    let config = DecodeConfig::realtime_42ms();
    for i in 0..320 {
        let width = 1 + gen() % 81;
        let height = 1 + gen() % 77;
        let format = [PixelFormat::Gray8, PixelFormat::Rgba8, PixelFormat::Bgra8][i % 3];
        let stride = width * format.bytes_per_pixel() + gen() % 16;
        let len = stride * (height - 1) + width * format.bytes_per_pixel();
        let bytes: Vec<_> = (0..len).map(|_| gen() as u8).collect();
        for (w, h, s, k) in [
            (width, height, stride, len - 1),
            (width, height, 0, len),
            (usize::MAX, usize::MAX, stride, len),
            (width, height, stride, len),
        ] {
            let view = ImageView {
                width: w,
                height: h,
                data: &bytes[..k],
                row_stride: s,
                format,
            };
            let out = engine.decode(view, &config, &clock);
            assert!(out.symbols.is_empty(), "unexpected symbol at input {i}");
        }
    }
}

#[test]
fn elapsed_setup_time_is_shared_with_the_frame_limit_and_scheduler_intervals() {
    use qristal_hal::{MonotonicClock, SequentialPool};
    use qristal_trace::{SearchStatus, WinningTraceSink};
    use std::sync::atomic::{AtomicBool, Ordering};

    // The caller can be descheduled immediately after opening the frame.
    // A second time origin would hide the entire pause from child work.
    struct Pause {
        started: AtomicBool,
        delay: u64,
    }
    impl MonotonicClock for Pause {
        fn now_us(&self) -> u64 {
            1_000_000
                + if self.started.swap(true, Ordering::Relaxed) {
                    self.delay
                } else {
                    0
                }
        }
    }
    let raw = (0..192 * 192)
        .map(|i| {
            if (i / 6 + i / (192 * 6)) % 2 == 0 {
                0
            } else {
                255
            }
        })
        .collect::<Vec<_>>();
    let image = ImageView::gray8(&raw, 192, 192).unwrap();
    for delay in [35, 42_000] {
        let mut trace = WinningTraceSink::default();
        trace.0.include_admissions = true;
        let result = VisionEngine::new().decode_with_pool_and_trace(
            image,
            &DecodeConfig::realtime_42ms(),
            &Pause {
                started: AtomicBool::new(false),
                delay,
            },
            &SequentialPool,
            &mut trace,
        );
        assert_eq!(result.timings.total_us, delay);
        if delay == 35 {
            assert!(!trace.0.admissions.is_empty());
            assert!(!trace.0.intervals.is_empty());
            assert!(trace.0.admissions.iter().all(|a| a.start_us == delay));
            assert!(trace.0.intervals.iter().all(|a| a.start_us == delay));
        } else {
            assert_eq!(result.status, SearchStatus::DeadlineReached);
            assert!(trace.0.admissions.iter().all(|a| a.reason != "admit"));
            assert!(trace.0.intervals.is_empty());
        }
    }
}
