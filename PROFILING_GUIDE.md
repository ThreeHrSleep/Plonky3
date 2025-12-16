# DFT Profiling Guide

## Problem
When profiling `dft_batch()` from `radix_2_small_batch.rs`, the flame graph shows most functions inlined into `dft_batch`, making it hard to see which phase is taking time.

## Solution
I've added `#[inline(never)]` annotations to key internal functions so they appear as separate entries in flame graphs and profilers like samply.

## Modified Functions in `dft/src/radix_2_small_batch.rs`

The following functions now have `#[inline(never)]`:

1. **`dft_layer_par`** - Parallel layer processing with twiddle factors
2. **`par_remaining_layers`** - Final parallel layers on small chunks
3. **`remaining_layers`** - Single-threaded DIT layers on a chunk
4. **`dft_layer`** - Single-core butterfly layer
5. **`dft_layer_par_triple`** - Three layers at once (main parallel phase)
6. **`dft_layer_par_extra_layers`** - Extra layers when total isn't divisible by 3

## DFT Phases (as seen in `dft_batch`)

Understanding the execution flow:

```rust
fn dft_batch(&self, mut mat: RowMajorMatrix<F>) -> Self::Evaluations {
    // 1. Setup & twiddle update
    self.update_twiddles(h);

    // 2. Large block layers (parallel across blocks)
    //    Uses dft_layer_par_triple - processes 3 layers at a time
    for (dit_0, dit_1, dit_2) in root_table[log_num_par_rows..].iter().rev().tuples() {
        dft_layer_par_triple(&mut mat, ...);
    }

    // 3. Extra layers (if log_h - log_num_par_rows % 3 != 0)
    //    Uses dft_layer_par_extra_layers
    dft_layer_par_extra_layers(&mut mat, ...);

    // 4. Small block layers (parallel chunks, single-threaded within)
    //    Uses par_remaining_layers -> remaining_layers -> dft_layer
    par_remaining_layers(&mut mat.values, ...);

    // 5. Bit reversal
    reverse_matrix_index_bits(&mut mat);

    mat
}
```

## Usage

### With samply:
```bash
cargo build --example plain_dft --release
samply record target/release/examples/plain_dft
```

You should now see in the flame graph:
- `dft_batch` as the parent
- `dft_layer_par_triple` - usually the hottest (large parallel layers)
- `par_remaining_layers` - small chunk processing
- `remaining_layers` - actual per-chunk computation
- `dft_layer` - individual layer butterflies
- `reverse_matrix_index_bits` - bit reversal at the end

### With perf (Linux):
```bash
cargo build --example plain_dft --release
perf record -g target/release/examples/plain_dft
perf report
```

### Manual timing:
```bash
cargo run --example plain_dft --release
# See console output with timing
```

## Reverting Changes

When done profiling, revert the library changes:
```bash
git checkout dft/src/radix_2_small_batch.rs
```

Or keep them if you want permanent visibility in profiles (small performance impact from preventing inlining).

## Expected Hotspots

Based on the algorithm:
- **`dft_layer_par_triple`** - Most time (processes layers in groups of 3 in parallel)
- **`par_remaining_layers`** - Significant time (final layers on L1-sized chunks)
- **`reverse_matrix_index_bits`** - Some time (bit reversal is inherently cache-unfriendly)
- **`update_twiddles`** - Only on first call or size increase
- **`dft_layer`** - Called from `remaining_layers`, actual butterfly work

## Tips for Deeper Analysis

1. **Look at CPU utilization**: `dft_layer_par_triple` should show high parallelism
2. **Check cache behavior**: `remaining_layers` is optimized for L1 cache
3. **Butterfly operations**: Most computation is in the `Butterfly::apply_to_rows` calls
4. **Memory patterns**: Phase 4 (par_remaining_layers) minimizes thread data transfer

## Field-Specific Optimizations

The performance will vary by field type:
- `BabyBear` (MontyField31) - Fast modular arithmetic
- Fields with SIMD packing will be faster
- Try different matrix sizes (HEIGHT/WIDTH) to see effects
