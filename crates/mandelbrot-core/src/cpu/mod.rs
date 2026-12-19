pub mod mariani_silver;
pub mod scalar;
pub mod simd;

/// Internal per-row telemetry accumulator (merged across rows with zero atomics).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RowCounters {
    pub total_iterations: u64,
    pub interior_pixels: u64,
    pub cardioid_skipped: u64,
    pub periodicity_skipped: u64,
    pub mariani_silver_skipped: u64,
}

impl RowCounters {
    #[inline]
    pub(crate) fn merge(self, other: Self) -> Self {
        Self {
            total_iterations: self.total_iterations + other.total_iterations,
            interior_pixels: self.interior_pixels + other.interior_pixels,
            cardioid_skipped: self.cardioid_skipped + other.cardioid_skipped,
            periodicity_skipped: self.periodicity_skipped + other.periodicity_skipped,
            mariani_silver_skipped: self.mariani_silver_skipped + other.mariani_silver_skipped,
        }
    }
}
