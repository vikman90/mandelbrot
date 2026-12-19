use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Per-stage wall-clock timing breakdown for a single rendered frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameTimings {
    /// Time spent evaluating the escape-time recurrence (CPU compute or GPU render submit/wait).
    pub compute_ms: f64,
    /// Time spent mapping smooth iterations through the color palette into RGBA.
    pub color_ms: f64,
    /// Time spent uploading texture data to GPU or reading back from GPU.
    pub upload_ms: f64,
    /// End-to-end frame time.
    pub total_ms: f64,
}

/// Detailed telemetry reported for every rendered image.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RenderStats {
    pub backend_name: String,
    pub precision_label: String,
    pub width: u32,
    pub height: u32,
    pub effective_max_iter: u32,
    pub total_iterations: u64,
    pub avg_iterations: f64,
    pub interior_pixels: u64,
    pub cardioid_skipped: u64,
    pub periodicity_skipped: u64,
    #[serde(default)]
    pub mariani_silver_skipped: u64,
    pub timings: FrameTimings,
}

impl RenderStats {
    #[inline]
    pub fn pixels(&self) -> u64 {
        (self.width as u64).saturating_mul(self.height as u64)
    }

    #[inline]
    pub fn megapixels_per_sec(&self) -> f64 {
        if self.timings.total_ms <= 0.0 {
            return 0.0;
        }
        (self.pixels() as f64 / 1_000_000.0) / (self.timings.total_ms / 1000.0)
    }

    #[inline]
    pub fn giga_iters_per_sec(&self) -> f64 {
        if self.timings.compute_ms <= 0.0 || self.total_iterations == 0 {
            return 0.0;
        }
        (self.total_iterations as f64 / 1_000_000_000.0) / (self.timings.compute_ms / 1000.0)
    }

    #[inline]
    pub fn cardioid_skip_pct(&self) -> f64 {
        let px = self.pixels();
        if px == 0 {
            return 0.0;
        }
        100.0 * self.cardioid_skipped as f64 / px as f64
    }

    #[inline]
    pub fn periodicity_skip_pct(&self) -> f64 {
        let px = self.pixels();
        if px == 0 {
            return 0.0;
        }
        100.0 * self.periodicity_skipped as f64 / px as f64
    }

    #[inline]
    pub fn mariani_silver_skip_pct(&self) -> f64 {
        let px = self.pixels();
        if px == 0 {
            return 0.0;
        }
        100.0 * self.mariani_silver_skipped as f64 / px as f64
    }

    #[inline]
    pub fn has_cpu_counters(&self) -> bool {
        self.total_iterations > 0
            || self.cardioid_skipped > 0
            || self.periodicity_skipped > 0
            || self.mariani_silver_skipped > 0
    }

    #[inline]
    pub fn fps(&self) -> f64 {
        if self.timings.total_ms <= 0.0 {
            return 0.0;
        }
        1000.0 / self.timings.total_ms
    }
}

/// Summary statistics over a rolling window of rendered frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HistorySummary {
    pub count: usize,
    pub min_ms: f64,
    pub avg_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

/// Fixed-capacity ring buffer of recent frame timings for real-time latency charts.
#[derive(Debug, Clone)]
pub struct FrameHistory {
    capacity: usize,
    samples: VecDeque<FrameTimings>,
}

impl Default for FrameHistory {
    fn default() -> Self {
        Self::new(120)
    }
}

impl FrameHistory {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            samples: VecDeque::with_capacity(cap),
        }
    }

    pub fn push(&mut self, timing: FrameTimings) {
        if self.samples.len() == self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(timing);
    }

    pub fn clear(&mut self) {
        self.samples.clear();
    }

    pub fn samples(&self) -> &VecDeque<FrameTimings> {
        &self.samples
    }

    pub fn summary(&self) -> HistorySummary {
        if self.samples.is_empty() {
            return HistorySummary::default();
        }
        let mut totals: Vec<f64> = self.samples.iter().map(|s| s.total_ms).collect();
        totals.sort_by(|a, b| a.total_cmp(b));
        let count = totals.len();
        let sum: f64 = totals.iter().sum();
        let p95_idx = ((count - 1) as f64 * 0.95).round() as usize;
        HistorySummary {
            count,
            min_ms: totals[0],
            avg_ms: sum / count as f64,
            p95_ms: totals[p95_idx.min(count - 1)],
            max_ms: totals[count - 1],
        }
    }
}

/// A single row in a multi-backend comparison benchmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRow {
    pub backend: String,
    pub precision: String,
    pub total_ms: f64,
    pub compute_ms: f64,
    pub color_ms: f64,
    pub megapixels_per_sec: f64,
    pub giga_iters_per_sec: f64,
    pub speedup: f64,
}

/// Serializes benchmark rows to RFC-4180 CSV.
pub fn export_csv(rows: &[BenchmarkRow]) -> String {
    let mut out = String::from(
        "backend,precision,total_ms,compute_ms,color_ms,megapixels_per_sec,giga_iters_per_sec,speedup\n",
    );
    for r in rows {
        out.push_str(&format!(
            "\"{}\",\"{}\",{:.3},{:.3},{:.3},{:.2},{:.3},{:.2}\n",
            r.backend.replace('"', "\"\""),
            r.precision.replace('"', "\"\""),
            r.total_ms,
            r.compute_ms,
            r.color_ms,
            r.megapixels_per_sec,
            r.giga_iters_per_sec,
            r.speedup
        ));
    }
    out
}

/// Serializes benchmark rows to pretty-printed JSON.
pub fn export_json(rows: &[BenchmarkRow]) -> String {
    serde_json::to_string_pretty(rows).unwrap_or_else(|_| "[]".to_string())
}

/// Formats benchmark rows as a GitHub-flavored Markdown table.
pub fn format_markdown_table(rows: &[BenchmarkRow]) -> String {
    let mut out = String::from(
        "| Backend | Precision | Total (ms) | Compute (ms) | Color (ms) | MP/s | Giter/s | Speedup |\n\
         | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for r in rows {
        let giter = if r.giga_iters_per_sec > 0.0 {
            format!("{:.2}", r.giga_iters_per_sec)
        } else {
            "—".to_string()
        };
        out.push_str(&format!(
            "| {} | {} | {:.2} | {:.2} | {:.2} | {:.1} | {} | {:.1}x |\n",
            r.backend,
            r.precision,
            r.total_ms,
            r.compute_ms,
            r.color_ms,
            r.megapixels_per_sec,
            giter,
            r.speedup
        ));
    }
    out
}
