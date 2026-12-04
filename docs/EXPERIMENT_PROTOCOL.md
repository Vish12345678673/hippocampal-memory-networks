# Experiment protocol

1. Load configs/default.yaml; the default uses a fixed seed and CPU training.
2. Generate grouped synthetic patterns at each configured exact Hamming-distance level.
3. Split prototype groups into train, validation, and test. Related pairs remain within one partition.
4. Train a dense autoencoder and the configured hidden-width/sparsity sweep using BCE.
5. Evaluate cosine similarity and reconstruction on held-out related pairs and inputs.
6. Threshold held-out sparse codes across stored patterns, drop constant dimensions, and store bipolar patterns in Hopfield memory.
7. Repeat over configured memory loads; corrupt each stored code at each noise fraction and measure Hopfield and nearest-neighbor retrieval.
8. Save CSV, JSON, checkpoint, and PNG artifacts. Metrics are calculated from model outputs.

The default small sweep is suitable for a CPU smoke run. Research comparisons should use multiple seeds, broader sweeps, uncertainty estimates, and pre-registered analysis choices.
