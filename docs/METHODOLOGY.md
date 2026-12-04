# Methodology

## Data

Each prototype group contains a random binary prototype and variants made by flipping a configured exact number of features. Pair indices identify the prototype/variant comparison. Train, validation, and test indices are produced by partitioning group IDs first and then expanding those groups to sample indices.

MNIST support is optional. Its loader returns normalized flattened 28 by 28 images and does not download unless the caller opts in.

## Models

The dense baseline maps input to a ReLU latent vector and decodes through a sigmoid. The sparse model uses a learned projection, ReLU, k-WTA, and a reconstruction decoder. BCE is used for binary or normalized values; MSE can be selected.

## Analysis

For held-out related pairs, report input cosine, encoded cosine, and their difference. The sparse model also reports active-value ratio and pairwise Jaccard overlap of active-neuron sets. Reconstruction MSE is computed on held-out inputs. Group metadata supports separate related and unrelated comparisons. The default sweep varies hidden width, target sparsity, stored memory load, and representation noise.

## Associative memory

Representations are thresholded per feature using thresholds fit from stored patterns. Constant dimensions are omitted. Bipolar codes are stored with the normalized Hebbian outer-product rule and zero diagonal. A cue flips a fixed rounded fraction of its bits, then asynchronous sign updates continue until stable or the iteration limit. Nearest-neighbor Hamming retrieval is the baseline.

## Reproducibility

Python, NumPy, and PyTorch seeds are fixed for data generation, split assignment, model initialization, minibatch order, and corruption. Each experiment records configuration, UTC timestamp, seed, split sizes, metrics, and model checkpoints.
