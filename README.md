# NeuralNote

A small, real neural network you can train in your browser — with a short lesson explaining what happens at each step.

## Try it

Open the deployed app or run the frontend locally:

```bash
cd frontend
npm install
npm run dev
```

No backend, API key, account, or dataset download is required for the first experiment.

## What the experiment does

NeuralNote trains a fully connected **2–4–1 neural network** from randomly initialized weights and biases. It learns the XOR task from four examples:

| Input A | Input B | Expected output |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The browser implementation calculates the forward pass, tanh/sigmoid activations, binary cross-entropy loss, gradients, backpropagation, and gradient-descent weight updates directly in JavaScript. It does not use a pre-trained model or a machine-learning library.

After training, change the two input bits and see the network's prediction from its learned parameters. The loss curve shows how its error changes during training.

## Learn the core ideas

1. **Forward pass** — inputs move through weighted connections and neuron biases.
2. **Loss** — the prediction is compared with the expected answer.
3. **Backpropagation** — gradients show how to adjust weights to reduce the loss.

## Project structure

- `frontend/` — minimal interactive lesson and from-scratch browser trainer.
- `backend/` — optional Python/NumPy implementation and FastAPI endpoints for further study.

## Important scope

This is a small educational neural network, not a general AI assistant. It learns one tiny logical task (XOR). It does not recognize arbitrary images, handwriting, or understand natural language.

## Principles

- Show the real calculations; don't fake results.
- Explain each idea in plain language.
- Keep the first experiment small enough to understand.
