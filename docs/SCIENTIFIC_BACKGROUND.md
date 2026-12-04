# Scientific background and scope

The hippocampal formation is involved in episodic memory. Computational accounts often distinguish representing similar experiences with less overlapping codes (pattern separation) from recovering a stored representation from incomplete cues (pattern completion). These are interacting processes, and their expression depends on the task and measurement.

The dentate gyrus (DG) is often associated with sparse activity and mechanisms that can reduce representational overlap. This project represents that idea with a dense learned projection followed by top-k competition. The analogy does not reproduce DG cells, mossy fibers, inhibition, plasticity, or biological activity statistics.

CA3 has recurrent connectivity and is commonly modeled as an autoassociative system. This project uses a classical Hopfield-style Hebbian weight matrix as a simple recall baseline. This is a mathematical toy model, not a complete CA3 circuit. A noisy cue is iteratively updated; convergence toward a stored code is called retrieval here.

Pattern separation and completion are distinct evaluation targets. This work measures separation by the change in input and encoded related-pair cosine similarity. Completion is measured with retrieval accuracy after controlled corruption of stored bipolar codes. Neither metric establishes a biological mechanism.

## Model limitations

- Synthetic patterns are binary vectors rather than sensory episodes or neural recordings.
- The encoder is a small feedforward autoencoder trained with reconstruction loss.
- k-WTA uses a hard top-k mask. Gradients pass through selected values; selection indices are nondifferentiable.
- The Hopfield network uses a simple Hebbian rule and asynchronous updates; it can fail or settle into spurious states.
- The experiment grid is small, seed-dependent, and intended for computational research training.
- Results are not experimental neuroscience evidence.
