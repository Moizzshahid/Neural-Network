# Neural Lab — User-Trained Vision Playground

A browser-based, from-scratch educational neural network. You create the labels, draw the examples, save the dataset, and explicitly train the model.

## What this rebuild changes

- Removes the previous synthetic-dataset experiment and the old auto-trained shape demo.
- Starts with an untrained model and an empty dataset.
- No pretrained weights, generated training images, random initialization, random shuffling, external AI API, or hidden dataset.
- Deterministic weight initialization and fixed example order make the same dataset and settings reproducible.
- You can add your own classes, draw and label examples, delete examples, export/import the dataset, and start/stop training yourself.
- Training uses a JavaScript multilayer perceptron (784 input pixels → configurable hidden layer → one output per class).
- Includes image centering/cropping, 28×28 grayscale preprocessing, forward propagation, softmax, cross-entropy, backpropagation, gradient descent, loss history, and a live network inspector.

## Train it

1. Open the Drawing Lab.
2. Choose a class (or create your own).
3. Draw one example and press **Save example**.
4. Repeat until every class has at least two saved examples. Use varied drawings.
5. Set epochs, learning rate, and hidden neurons.
6. Press **Train model**. Nothing trains before this action.
7. Draw in the test board and press **Run prediction**.

The model trains on the examples currently saved in the browser. Changing the dataset invalidates the trained model; train again after changing it.

## Run locally

Requirements: Node.js 18 or newer.

```bash
cd frontend
npm install
npm run dev
```

Build:

```bash
npm run build
npm run preview
```

Deploy the `frontend` directory as the Vercel root directory.

## Technical scope and honesty

This is a small educational MLP classifier, not a production-grade vision model or general-purpose object recognizer. It learns only from the drawings you provide. A tiny personal dataset can overfit and may not recognize new drawing styles. It does not use a CNN, pretrained model, synthetic examples, external API, or hidden data. The network visualization samples visible neurons for display, while the underlying forward and backward passes use the full parameter matrices.

Dataset export is JSON. Dataset import validates the expected format and pixel-vector dimensions. The current dataset and trained model are kept in page memory; export your dataset if you want to keep a copy.
