# Neural Lab

An interactive, browser-based neural network laboratory for learning and experimenting with real machine learning mechanics.

## What works

- Multilayer perceptron (MLP) implemented directly in JavaScript.
- Real forward propagation, softmax output, cross-entropy loss, backpropagation and gradient updates.
- Adam and SGD with momentum optimizers.
- XOR, concentric circles, interleaving spirals and Gaussian-cluster classification datasets.
- Configurable hidden-layer architecture, learning rate, epochs, batch size and train/validation split.
- Live training and validation metrics, loss chart, decision-surface visualization and inference playground.
- Export model parameters as JSON.
- Drawing Studio with a pointer-based artboard, brush sizing, eraser and clear controls.
- A separate 100 → 40 → 6 MLP trained from random initialization on procedurally generated shape examples (circle, square, triangle, line, star and heart).
- Live forward-pass activation visualization and per-class prediction probabilities.
- All training runs locally in the browser. No account, API key, backend or paid service is required.

## Run locally

Requirements: Node.js 18 or newer.

    cd frontend
    npm install
    npm run dev

## Build

    npm run build
    npm run preview

## Mathematics

For a layer, the forward pass computes z = Wa + b, followed by a nonlinear activation. The output layer uses softmax. Classification loss is categorical cross-entropy. Backpropagation applies the chain rule to compute parameter gradients. Adam or momentum SGD updates the weights and biases.

## Scope and limitations

The original experiment is a real, educational MLP for two-dimensional classification. The Drawing Studio adds a separate small MLP for six procedurally generated shape classes. It is a learning prototype, not arbitrary-object recognition, handwriting recognition, or a general-purpose image model; synthetic training examples may not generalize well to user drawings. A future milestone should use a real labeled image dataset and a CNN. Neither experiment claims transformer, GPU, or large-scale research training.

The synthetic datasets are generated in the browser. The validation split is held out from gradient updates, but on the tiny XOR dataset it is necessarily very small.

## Deployment

The frontend is a Vite application. Deploy the frontend directory as the Vercel root directory.
