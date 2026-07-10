# Binary Iris Classification with a Neural Network

A fully connected feedforward neural network implemented from scratch in NumPy - forward propagation, backpropagation, and stochastic gradient descent included - benchmarked against scikit-learn's `MLPClassifier` on a binary classification task ([`neural_network.py`](neural_network.py)).

The goal of this project is to connect the mathematical definitions behind a small multilayer perceptron (weighted sums, activation functions, the chain rule, gradient descent) with a working implementation, and to see how that implementation stacks up against a production-grade library across a few different network sizes.

## Project Structure

```
.
├── neural_network.py   # Custom MLP, sklearn comparison, and the demo entry point
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate   # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Usage

```bash
python neural_network.py
```

This trains the custom network and an equivalent scikit-learn model across three hidden-layer configurations, prints a train/test accuracy summary and confusion matrices for each, and plots the training loss curve for the largest architecture.

The module's core building blocks - `BinaryMLP`, `load_binary_iris_split`, `evaluate_sklearn_mlp`, `confusion_matrix_binary`, etc. - are also importable for reuse in other scripts or notebooks:

```python
from neural_network import BinaryMLP, load_binary_iris_split

X_train, X_test, y_train, y_test = load_binary_iris_split()
model = BinaryMLP(input_dim=X_train.shape[1], hidden_layer_sizes=[10, 10])
loss_history = model.fit(X_train, y_train, epochs=100)
predictions = model.predict(X_test)
```

## Problem Setup

The task is binary classification on the Iris dataset, using its four numeric features (sepal length/width, petal length/width). Only the last 100 samples are kept, which removes *Iris setosa* and leaves the harder two-class problem:

* *Iris versicolor*
* *Iris virginica*

The original class labels `1`/`2` are remapped to `-1`/`+1` so the network's sigmoid output can be compared against a symmetric target, and the data is split 80/20 into training/test sets with `train_test_split(..., test_size=0.2, random_state=1)`. No feature standardization is applied - the raw feature scales are fed directly into the network.

## Custom Neural Network

`BinaryMLP` supports an arbitrary sequence of fully connected hidden layers. Three configurations are compared in the demo:

* `(5, 5)`
* `(10, 10)`
* `(30, 10)`

For example, `(30, 10)` describes the architecture:

```text
4 input features
       ↓
30-neuron hidden layer (ReLU)
       ↓
10-neuron hidden layer (ReLU)
       ↓
1-neuron output (sigmoid)
```

A bias term is folded into every layer by prepending a constant `1` to the input/activation vector (`BinaryMLP._add_bias`), so the bias weight lives directly inside each weight matrix rather than being tracked separately.

### Activations and loss

Hidden layers use ReLU:

$$
\operatorname{ReLU}(s) = \max(0, s)
$$

The output layer uses a sigmoid, interpreted as the probability of the positive class and thresholded at `0.5` to produce a `{-1, +1}` prediction:

$$
\sigma(s) = \frac{1}{1 + e^{-s}}
$$

Training minimizes binary cross-entropy (log loss) on the `{-1, +1}`-encoded target:

$$
L(\hat{y}, y) = \begin{cases} -\log(\hat{y}), & y = +1 \\ -\log(1 - \hat{y}), & y = -1 \end{cases}
$$

### Forward and backward passes

`BinaryMLP._forward` pushes a single sample through the network, caching both the pre-activation values ($s$) and the post-activation values ($x$) at every layer, since both are needed for backpropagation.

`BinaryMLP._backward` applies the chain rule layer by layer to compute the loss gradient with respect to each weight matrix:

$$
\frac{\partial L}{\partial W_l} = \frac{\partial L}{\partial s_l}\cdot\frac{\partial s_l}{\partial W_l}
$$

Each layer's delta term is propagated backward from the output using the next layer's weights (excluding its bias row) and the local activation derivative, then combined with that layer's input activation via an outer product to produce the weight gradient.

### Training loop

`BinaryMLP.fit` trains with online (batch-size-1) stochastic gradient descent:

$$
W_l \leftarrow W_l - \alpha \nabla_{W_l} L
$$

* Learning rate: `0.01`
* Epochs: `100`
* Training samples are reshuffled at the start of every epoch, and weights are updated after each individual example
* Weight matrices are initialized from $\mathcal{N}(0, 0.1^2)$

The average loss for each epoch is returned so it can be plotted with `plot_loss_curve`.

### Evaluation

`confusion_matrix_binary` builds a confusion matrix of the form:

$$
\begin{bmatrix} \text{True Negatives} & \text{False Positives} \\ \text{False Negatives} & \text{True Positives} \end{bmatrix}
$$

## Scikit-learn Baseline

`evaluate_sklearn_mlp` trains a comparably configured `MLPClassifier`:

```python
MLPClassifier(
    solver="adam",
    alpha=0.00001,
    hidden_layer_sizes=(...),
    max_iter=1000,
    random_state=1,
)
```

The hidden-layer sizes are swapped between `(5, 5)`, `(10, 10)`, and `(30, 10)` while everything else stays fixed. Unlike the custom network, this model is optimized with Adam rather than sample-by-sample SGD.

## Results

| Hidden layers | Custom train acc. | Custom test acc. | scikit-learn train acc. | scikit-learn test acc. |
| ------------- | -----------------: | ----------------: | -----------------------: | -----------------------: |
| `(5, 5)`      |                0.99 |               0.95 |                     0.53 |                     0.40 |
| `(10, 10)`    |                0.86 |               0.95 |                     0.97 |                     0.95 |
| `(30, 10)`    |                0.97 |               0.95 |                     0.97 |                     0.95 |

The custom network reaches **95% test accuracy at every hidden-layer size tested** (19/20 correct on the 20-sample test set). scikit-learn's model struggles with the smallest `(5, 5)` architecture but matches the custom network's 95% test accuracy once the hidden layers grow to `(10, 10)` or `(30, 10)`.

### Interpretation

Increasing hidden-layer size clearly helps the scikit-learn model between `(5, 5)` and `(10, 10)`, with no further gain at `(30, 10)`. The custom model doesn't show the same monotonic trend: its test accuracy is flat at 95% across all three sizes, and its training accuracy is actually lowest for the middle `(10, 10)` configuration. A reasonable reading is that all three custom architectures already have enough capacity for this fairly simple decision boundary, and the remaining variation comes down to weight initialization and stochastic optimization noise rather than genuine differences in capacity. With only 20 test samples, each additional correct/incorrect prediction shifts the reported accuracy by five percentage points, so these numbers should be read as a coarse signal rather than a precise measurement.

## Implementation Notes

A few details worth knowing if you're reading or extending the code:

* **Fixed random seed.** `run_demo` reseeds NumPy's global RNG (`random_state=1`) before training each architecture, so weight initialization and per-epoch shuffling are reproducible and comparable across the three hidden-layer sizes.
* **No feature standardization.** The raw Iris feature scales are used as-is; adding standardization would be a reasonable next step but would also break comparability with the results above.
* **Different optimizers.** The custom network uses plain per-sample SGD with a fixed learning rate, while scikit-learn's model uses Adam with mini-batches - part of why their accuracy curves don't track each other exactly as hidden-layer size grows.
* **Loop-based by design.** The custom implementation favors clarity over speed (e.g. processing one sample at a time rather than batching), since the point is to make the underlying math traceable rather than to be fast.
* **No regularization, validation set, or cross-validation** in the custom implementation, and only a single train/test split is evaluated - see the limitations below.

## Limitations

* Only one train/test split and one random seed are evaluated, so this doesn't measure how reliably each architecture performs across different initializations or data splits.
* No feature standardization, validation set, cross-validation, or repeated trials.
* No regularization in the custom implementation.
* The two models use different optimizers (plain SGD vs. Adam), so the comparison isn't fully apples-to-apples.
* The 20-sample test set is small enough that single-prediction changes move accuracy by five percentage points.

## Datasets and Credits

This project uses the classic **Iris flower dataset**, originally collected and published by Ronald A. Fisher, *"The use of multiple measurements in taxonomic problems,"* Annual Eugenics, 7, Part II, 179-188 (1936), and donated to the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris) by Michael Marshall. It's loaded here via `sklearn.datasets.load_iris`, which bundles the dataset with scikit-learn.

The dataset is used strictly for evaluation/benchmarking purposes; all credit for its collection and curation belongs to the original author and to scikit-learn for distributing it.

## Summary

This project demonstrates:

* Manual implementation of forward propagation and backpropagation for a multilayer perceptron
* Binary cross-entropy loss and its gradient, derived for a `{-1, +1}` target encoding
* ReLU and sigmoid activations, along with their derivatives
* Online stochastic gradient descent with per-epoch sample shuffling
* Bias handling through activation augmentation
* Manual confusion-matrix construction and accuracy evaluation
* Benchmarking a from-scratch implementation against scikit-learn's `MLPClassifier` across multiple hidden-layer sizes
