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

This is a real, educational MLP for two-dimensional classification. It is not a pre-trained AI model, image recognizer, handwriting recognizer, or language model. It does not claim to provide CNN, transformer, GPU, or large-scale research training. Those are distinct architectures and future research milestones.

The synthetic datasets are generated in the browser. The validation split is held out from gradient updates, but on the tiny XOR dataset it is necessarily very small.

## Deployment

The frontend is a Vite application. Deploy the frontend directory as the Vercel root directory.
