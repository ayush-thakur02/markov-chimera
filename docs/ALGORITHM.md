# markov-chimera algorithm notes

## 1. Definitions

A hidden Markov model has:

- `S` hidden states with initial distribution `pi`;
- a row-stochastic transition matrix `A[i][j] = P(s_t = j | s_{t-1} = i)`;
- an emission model `B(s, o)`.

The discrete model stores `B[s][k] = P(o = k | s)`. The Gaussian model stores per-state
means and diagonal variances:

```text
log B(s, x) = -0.5 * sum_d [ log(2*pi*var[s][d]) + (x[d] - mean[s][d])^2 / var[s][d] ]
```

## 2. Forward recursion

In log space:

```text
alpha[0][i] = log pi[i] + log B(i, o_0)
alpha[t][j] = logsumexp_i( alpha[t-1][i] + log A[i][j] ) + log B(j, o_t)
log P(o)    = logsumexp_i alpha[T-1][i]
```

`logsumexp` subtracts the maximum before exponentiating, so it is stable for very small
probabilities. A sequence with probability zero is rejected with an error.

## 3. Backward recursion

```text
beta[T-1][i] = 0
beta[t][i]   = logsumexp_j( log A[i][j] + log B(j, o_{t+1}) + beta[t+1][j] )
```

Posterior marginals:

```text
gamma[t][i] = exp(alpha[t][i] + beta[t][i] - log P(o))
```

Rows are renormalized to absorb floating-point drift. Expected transition counts:

```text
xi[t][i][j] = exp(alpha[t][i] + log A[i][j] + log B(j, o_{t+1})
                  + beta[t+1][j] - log P(o))
```

Each `xi[t]` is normalized over `(i, j)`.

## 4. Viterbi

```text
delta[0][i] = log pi[i] + log B(i, o_0)
delta[t][j] = max_i( delta[t-1][i] + log A[i][j] ) + log B(j, o_t)
psi[t][j]   = argmax_i( delta[t-1][i] + log A[i][j] )
```

The backpointer is followed from the best final state. Ties choose the lower state index,
which makes the result deterministic. If no path has finite probability, decoding fails
rather than returning an arbitrary path.

## 5. Scaled forward cross-check

The scaled recursion multiplies probabilities directly and divides each row by its sum
`c_t`. The total likelihood is `prod_t c_t`. This is only used for validation on short
sequences; the main implementation stays in log space.

## 6. Baum-Welch

Each iteration accumulates:

```text
initial_count[i]      += gamma[0][i]
transition_count[i][j] += sum_t xi[t][i][j]
emission_count[s][k]   += sum_{t: o_t = k} gamma[t][s]
```

Discrete updates add smoothing, then normalize each row. Gaussian updates use
state-occupancy weights:

```text
mean[s][d]     = sum_t gamma[t][s] * x_t[d] / sum_t gamma[t][s]
variance[s][d] = sum_t gamma[t][s] * (x_t[d] - mean)^2 / sum_t gamma[t][s]
```

Variances are clamped to `variance_floor`. Initial and transition counts also receive
smoothing to avoid zero rows. The training loop records the total log-likelihood after
each update and stops when the improvement is at most `tolerance`.

Baum-Welch is a local optimizer: different initializations can reach different local
maxima. The CLI starts from a seeded random model and reports the observed likelihood
history rather than claiming global optimality.

## 7. Supervised estimation

`DiscreteHmm::supervised` counts initial states, transitions, and emissions from labeled
sequences, adds smoothing, and normalizes. `GaussianHmm::supervised` estimates means and
diagonal variances from labeled observations. Both validate state, symbol, and dimension
ranges before constructing a model.

## 8. Complexity

For `T` observations and `S` states:

- forward/backward: `O(T * S^2)` time, `O(T * S)` storage;
- Viterbi: `O(T * S^2)` time, `O(T * S)` storage;
- one Baum-Welch iteration over `N` sequences: `O(N * T * S^2)` time.

## 9. Numerical assumptions

- Probabilities are finite and row-stochastic within `1e-6`.
- Gaussian observations must be finite and match the model dimension.
- Zero-probability sequences are errors, not silent `-inf` results.
- The implementation does not rescale alpha/beta beyond log-space.

## 10. Limitations

- Diagonal Gaussian emissions only.
- No full covariance, mixtures, or neural emissions.
- No beam search or constrained decoding.
- The model file is project-specific and versioned rather than a standard format.
