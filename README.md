# Wireless sensor anomaly detection via Mahalanobis-kernel SVDD

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

This is the repository to go with the paper "Anomaly detection in wireless sensor networks via support vector data description with Mahalanobis kernels and discriminative adjustment" In 2017 4th NAFOSTED Conference on Information and Computer Science, pp. 7-12. IEEE, 2017. It contains all the code to replicate the results. Please cite our paper below if it is useful for you: https://ieeexplore.ieee.org/abstract/document/8108030

## Results dashboard

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository. The report runs in a local browser without a server.

![Running results dashboard](docs/images/interface.webp)

The Python implementation uses a Gaussian kernel after shrinkage-covariance whitening. For the constant-diagonal Gaussian kernel, the normalized one-class SVM dual provides the SVDD weights; the feature-space squared distance is calculated explicitly. Calibration uses a separate 20% within-sensor block with a finite-sample quantile. The bandwidth is a normal-data distance heuristic; this is a modern implementation, not a byte-for-byte reconstruction of the original MATLAB discriminative adjustment.

```bash
python -m pip install -r python/requirements.txt
python python/detector.py --output python/results
cd python && python -m unittest -v test_detector
```

[Python results](python/results/summary.json) · [ROC and precision–recall](python/results/benchmark.png) · [MATLAB archive inspection](docs/images/saved-model-inspection.png)

The fresh run uses 3,000 fit rows, 16,438 calibration rows and 13,955 labelled test rows. The last archive is unusually separable; overlap between the historical data collections has not been independently audited. These sample-level results are not a prospective WSN performance estimate. The original MATLAB files and model are unchanged. The archive inspection shows stored vectors and labels, not a reconstructed MATLAB decision boundary.

