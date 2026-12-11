# Seismic FWI Bench

A CPU-scale comparison of acoustic waveform inversion and a learned ridge-regression baseline. Both estimate the same five Gaussian velocity coefficients from synthetic shot gathers. The benchmark generates training models and two held-out models from a seeded generator.

## Run the benchmark

Install dependencies in a Python environment, then run the benchmark.

```sh
python -m pip install -r requirements.txt
python benchmark.py --output results
```

The run writes `metrics.json` with velocity RMSE, high-band relative data residual, and wall-clock timing. `comparison.png` shows each held-out velocity beside the learned, multiscale, and high-band-only estimates. The reference starts from the same smooth depth gradient. Learned inference time excludes synthetic acquisition, and training time is reported separately from estimation.

The physics baseline uses a second-order finite-difference acoustic solver, a damping sponge, the exact discrete transpose of the time update, and bounded L-BFGS with 8 Hz and 16 Hz sequential stages. A high-band-only run with the same per-stage iteration cap shows sensitivity to dropping the lower band. The learned baseline fits regularized coefficients from downsampled multi-shot data. This is a deliberately low-dimensional in-distribution synthetic benchmark. The shared model generator and forward operator constrain generalization.

See [LICENSE](LICENSE) for usage terms.
