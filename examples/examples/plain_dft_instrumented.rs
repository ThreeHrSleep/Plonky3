// This example adds manual instrumentation to understand DFT performance

use p3_baby_bear::BabyBear;
use p3_dft::{Radix2DFTSmallBatch, TwoAdicSubgroupDft};
use p3_matrix::dense::RowMajorMatrix;
use std::hint::black_box;
use std::time::Instant;

#[inline(never)]
fn benchmark_setup(size: usize) -> Vec<BabyBear> {
    vec![BabyBear::new(1); size]
}

#[inline(never)]
fn benchmark_dft(dft: &Radix2DFTSmallBatch<BabyBear>, mat: RowMajorMatrix<BabyBear>) -> RowMajorMatrix<BabyBear> {
    dft.dft_batch(mat)
}

fn main() {
    const LOG_HEIGHT: usize = 16;
    const HEIGHT: usize = 1 << LOG_HEIGHT;
    const WIDTH: usize = 16;

    println!("Initializing DFT with {}x{} matrix (log_height={})", HEIGHT, WIDTH, LOG_HEIGHT);

    let init_start = Instant::now();
    let dft = Radix2DFTSmallBatch::<BabyBear>::new(HEIGHT);
    println!("DFT initialization: {:?}\n", init_start.elapsed());

    // Warmup runs
    println!("Warmup (3 iterations):");
    for i in 0..3 {
        let warmup_start = Instant::now();
        let input_data = benchmark_setup(HEIGHT * WIDTH);
        let input_matrix = RowMajorMatrix::new(input_data, WIDTH);
        let output = benchmark_dft(&dft, input_matrix);
        black_box(output);
        println!("  Warmup {}: {:?}", i, warmup_start.elapsed());
    }

    // Timed runs with breakdown
    println!("\n=== Timed runs (with breakdown) ===");
    for i in 0..5 {
        let iter_start = Instant::now();

        let setup_start = Instant::now();
        let input_data = benchmark_setup(HEIGHT * WIDTH);
        let setup_time = setup_start.elapsed();

        let matrix_start = Instant::now();
        let input_matrix = RowMajorMatrix::new(input_data, WIDTH);
        let matrix_time = matrix_start.elapsed();

        let dft_start = Instant::now();
        let output = benchmark_dft(&dft, input_matrix);
        let dft_time = dft_start.elapsed();

        let total_time = iter_start.elapsed();

        println!("Iteration {}: setup={:?}, matrix_create={:?}, dft={:?}, total={:?}",
                 i, setup_time, matrix_time, dft_time, total_time);
        black_box(output);
    }

    // Long run for external profiler
    println!("\n=== Running 100 iterations for profiling ===");
    let profile_start = Instant::now();
    for i in 0..100 {
        let input_data = benchmark_setup(HEIGHT * WIDTH);
        let input_matrix = RowMajorMatrix::new(input_data, WIDTH);
        let output = benchmark_dft(&dft, input_matrix);
        black_box(output);
    }
    let profile_total = profile_start.elapsed();
    println!("100 iterations completed: {:?}", profile_total);
    println!("Average per iteration: {:?}", profile_total / 100);
}
