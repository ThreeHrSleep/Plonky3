// Larger DFT example for better profiling signal
// This creates more substantial workload to get clearer profiler results

use p3_baby_bear::BabyBear;
use p3_dft::{Radix2DFTSmallBatch, TwoAdicSubgroupDft};
use p3_matrix::dense::RowMajorMatrix;
use std::hint::black_box;

fn main() {
    // Larger sizes for better profiling
    const LOG_HEIGHT: usize = 20;  // 1M rows
    const HEIGHT: usize = 1 << LOG_HEIGHT;
    const WIDTH: usize = 32;  // wider matrix
    const ITERATIONS: usize = 10;

    println!("DFT Profiling - {}x{} matrix ({}MB)", HEIGHT, WIDTH,
             (HEIGHT * WIDTH * 4) / (1024 * 1024));

    let dft = Radix2DFTSmallBatch::<BabyBear>::new(HEIGHT);

    // Warmup
    {
        let input = vec![BabyBear::new(1); HEIGHT * WIDTH];
        let mat = RowMajorMatrix::new(input, WIDTH);
        black_box(dft.dft_batch(mat));
    }

    // Main profiling loop
    for i in 0..ITERATIONS {
        let input = vec![BabyBear::new((i % 255) as u32 + 1); HEIGHT * WIDTH];
        let mat = RowMajorMatrix::new(input, WIDTH);
        let output = dft.dft_batch(mat);
        black_box(output);
    }

    println!("Completed {} iterations", ITERATIONS);
}
