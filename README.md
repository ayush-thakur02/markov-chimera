# markov-chimera

Hidden Markov models implemented from scratch in Rust: discrete and diagonal-Gaussian
emissions, log-space forward-backward, Viterbi decoding, posterior decoding, and
Baum-Welch training. No machine-learning or numerical crates are used.

## Why this exists

Sequence models are usually introduced through a library. This project keeps the
recursions explicit and testable:

- log-sum-exp forward and backward passes;
- a scaled forward implementation for cross-checking the log-space likelihood;
- Viterbi with deterministic tie-breaking;
- posterior marginals and expected transition counts;
- expectation-maximization with smoothing and variance floors;
- a versioned, human-readable model format.

## Design overview

```text
Observation (discrete symbol | Gaussian vector)
        |
        v
Model (DiscreteHmm | GaussianHmm)
        |
        +--> forward / backward / posterior / Viterbi
        |
        +--> expected_transitions --> Baum-Welch update
```

All probability rows (initial, transition, emission) are validated to sum to one within
`1e-6` and to contain no negative or non-finite entries. Gaussian variances must be
strictly positive. Sequences whose probability under a model is zero produce an explicit
error instead of `NaN`.

## Build

Requirements: Rust 1.75 or newer. No external crates.

```bash
cargo build --release
```

`cargo build` generates `Cargo.lock` on first use; commit it for pinned builds.

## Usage

```bash
# Fit a discrete HMM on synthetic data and save it
cargo run --release -- train-discrete --states 3 --symbols 4 \
  --samples 8 --length 40 --iterations 25 --seed 42 --out hmm.model

# Fit a Gaussian HMM
cargo run --release -- train-gaussian --states 2 --dims 2 \
  --samples 6 --length 30 --iterations 25 --out gaussian.model

# Score and decode a discrete sequence
cargo run --release -- score --model hmm.model --sequence "0 1 2 3 1"
cargo run --release -- decode --model hmm.model --sequence "0 1 2 3 1"

# Score and decode Gaussian observations: semicolon-separated vectors
cargo run --release -- decode --model gaussian.model --sequence "0.1,0.2;0.3,0.1;0.0,0.2"

# Sample from a saved model
cargo run --release -- sample --model hmm.model --length 12 --seed 3
```

Run `cargo run --release -- help` for all options.

### Example output

**Illustrative only** — not produced by executing the code in this environment.

```text
$ cargo run --release -- train-discrete --states 3 --symbols 4 --seed 42
command=train-discrete states=3 symbols=4 samples=8 length=40
initial_loglik=-350.114
first_iteration_loglik=-318.772
final_loglik=-301.455
iterations_completed=14
saved=hmm.model
```

```text
$ cargo run --release -- decode --model hmm.model --sequence "0 1 2 3"
path=[0, 1, 2, 3]
log_probability=-7.125
```

```text
$ cargo run --release -- sample --model hmm.model --length 8 --seed 3
states=[0, 0, 1, 1, 2, 2, 2, 0]
observations=1 0 3 2 1 2 0 1
```

## Model format

The model is a versioned text file. Example discrete model:

```text
markov-chimera model v1
kind discrete
states 2
symbols 2
initial 6.00000000000000000e-1 4.00000000000000000e-1
transition 2
 8.00000000000000044e-1 1.99999999999999989e-1
 3.00000000000000044e-1 6.99999999999999956e-1
emission 2
 9.00000000000000022e-1 9.99999999999999955e-2
 1.99999999999999989e-1 8.00000000000000044e-1
end
```

Gaussian models replace `symbols` with `dims` and add `means` and `variances` matrices.
The loader checks the header, key order, matrix dimensions, and probability validity.

## Tests

```bash
cargo test
```

Coverage includes:

- forward likelihood against exhaustive path enumeration;
- scaled forward against log-space forward;
- posterior rows summing to one;
- Viterbi against brute-force best paths;
- Baum-Welch likelihood improvement and determinism;
- supervised parameter estimation and range validation;
- Gaussian and discrete model round-trips;
- malformed files, empty sequences, wrong observation types, and out-of-range symbols.

Tests were authored but not executed in the authoring environment; no pass claim is made.

## Benchmarks

```bash
cargo run --release --bin bench
```

The harness warms up, repeats each measurement, and prints median and p95 wall-clock
times as CSV:

```text
benchmark,length,states,median_ms,p95_ms
forward,200,4,...
viterbi,800,8,...
baum_welch_steps,80,2,...
```

Results depend on hardware and compiler flags and are not checked in.

## Limitations

- Single-threaded, `f64`, CPU-only.
- Diagonal Gaussian covariances; no full-covariance or mixture emissions.
- Training is batch Baum-Welch, not online or stochastic EM.
- No scaling beyond log-space; very long sequences still accumulate rounding error.
- No label bias correction, discriminative training, or structured prediction.
- The model format is project-specific and not a standard interchange format.

## Future work

- Full-covariance Gaussian emissions.
- Online/streaming forward updates.
- Semi-supervised training with partial labels.
- Parallel sequence processing with preserved determinism.
- Comparison against reference implementations on standard toy corpora.

## Project status

Initial implementation. Source, tests, benchmarks, and documentation were authored without
building or executing the project. CI compiles, lints, and tests on push. All example
numbers are illustrative.

## License

MIT. See [LICENSE](LICENSE).
