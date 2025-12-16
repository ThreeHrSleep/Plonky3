use p3_baby_bear::BabyBear;
use p3_dft::{Radix2DFTSmallBatch, TwoAdicSubgroupDft};
use p3_matrix::dense::RowMajorMatrix;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    const LOG_HEIGHT: usize = 16;
    const HEIGHT: usize = 1 << LOG_HEIGHT;
    const WIDTH: usize = 16;
    const ITERATIONS: usize = 100;

    let dft = Radix2DFTSmallBatch::<BabyBear>::new(HEIGHT);

    println!("Running {} iterations of DFT with {}x{} matrix", ITERATIONS, HEIGHT, WIDTH);

    let start = Instant::now();

    // Run multiple iterations for better profiling
    for i in 0..ITERATIONS {
        let iter_start = Instant::now();

        let input_data = vec![BabyBear::new((i % 255) as u32 + 1); HEIGHT * WIDTH];
        let input_matrix = RowMajorMatrix::new(input_data, WIDTH);

        let output = dft.dft_batch(input_matrix);

        // Prevent the optimizer from removing the computation
        black_box(output);

        if i < 3 || i == ITERATIONS - 1 {
            println!("Iteration {}: {:?}", i, iter_start.elapsed());
        }
    }

    let total = start.elapsed();
    println!("\nTotal time: {:?}", total);
    println!("Average per iteration: {:?}", total / ITERATIONS as u32);
}
