"""
A tiny neural network, from scratch, in pure Python (no libraries).

GOAL: learn the XOR function.
    input -> output
    (0,0) -> 0
    (0,1) -> 1
    (1,0) -> 1
    (1,1) -> 0

Why XOR? Because it CANNOT be solved by a single straight line / single neuron.
You need a "hidden layer" in between. So XOR is the classic proof that
stacking neurons + learning actually buys you something. If this trains,
you've witnessed the exact mechanism behind every modern AI, just tiny.

Run it:   python3 tiny_neural_net.py

Everything below is commented so the code IS the explanation.
"""

import math
import random

random.seed(42)  # so you get the same result every run (reproducible)


# ---------------------------------------------------------------------------
# 1. THE NEURON'S "SQUASH" FUNCTION (activation)
# ---------------------------------------------------------------------------
# A neuron computes a weighted sum of its inputs, then squashes the result
# into the range (0, 1) using the sigmoid curve. The squash is what makes the
# network nonlinear -- without it, stacking layers would collapse back into a
# single line and XOR would stay impossible.
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


# During learning we need the SLOPE of the sigmoid at a point. There's a neat
# identity: if s = sigmoid(x), then its derivative is just s * (1 - s).
# The slope tells us "which way and how hard to nudge" each weight.
def sigmoid_derivative(s):
    return s * (1.0 - s)


# ---------------------------------------------------------------------------
# 2. THE NETWORK'S "BRAIN": its weights
# ---------------------------------------------------------------------------
# Architecture: 2 inputs -> 2 hidden neurons -> 1 output neuron.
# A network's entire "knowledge" lives in these weight numbers. Learning =
# slowly adjusting them. We start them RANDOM (the network knows nothing).
#
# We also give each neuron a "bias" -- a tunable offset, like the +b in y=mx+b.

# weights from the 2 inputs into each of the 2 hidden neurons
w_input_hidden = [[random.uniform(-1, 1) for _ in range(2)] for _ in range(2)]
bias_hidden    = [random.uniform(-1, 1) for _ in range(2)]

# weights from the 2 hidden neurons into the 1 output neuron
w_hidden_output = [random.uniform(-1, 1) for _ in range(2)]
bias_output     = random.uniform(-1, 1)


# ---------------------------------------------------------------------------
# 3. FORWARD PASS: turn an input into a prediction
# ---------------------------------------------------------------------------
# This is "thinking": data flows forward through the layers.
def forward(inputs):
    # --- hidden layer ---
    hidden_outputs = []
    for h in range(2):                      # for each hidden neuron
        total = bias_hidden[h]
        for i in range(2):                  # sum each input * its weight
            total += inputs[i] * w_input_hidden[h][i]
        hidden_outputs.append(sigmoid(total))  # squash

    # --- output layer ---
    total = bias_output
    for h in range(2):
        total += hidden_outputs[h] * w_hidden_output[h]
    output = sigmoid(total)

    # we return the hidden values too, because training needs them
    return hidden_outputs, output


# ---------------------------------------------------------------------------
# 4. THE TRAINING DATA
# ---------------------------------------------------------------------------
training_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]


# ---------------------------------------------------------------------------
# 5. THE LEARNING LOOP (backpropagation + gradient descent)
# ---------------------------------------------------------------------------
# The big idea:
#   1. Make a prediction (forward pass).
#   2. Measure how wrong it is (the "error").
#   3. Figure out how each weight contributed to that error (backprop = the
#      chain rule from calculus, applied layer by layer, output -> input).
#   4. Nudge every weight a little bit in the direction that reduces error.
#   5. Repeat thousands of times. The errors shrink. That shrinking IS learning.
learning_rate = 0.5   # how big each nudge is (too big = unstable, too small = slow)
epochs = 10000        # how many full passes over the data

print("Training the network on XOR...\n")

for epoch in range(epochs):
    total_error = 0.0

    for inputs, target in training_data:
        # --- forward pass: predict ---
        hidden_outputs, output = forward(inputs)

        # --- measure error ---
        error = target - output
        total_error += error ** 2  # squared so positive/negative don't cancel

        # --- backprop: how much should the OUTPUT change? ---
        # delta = error * slope-of-sigmoid-here. This is the chain rule.
        delta_output = error * sigmoid_derivative(output)

        # --- backprop: push that blame back to the HIDDEN neurons ---
        delta_hidden = []
        for h in range(2):
            # each hidden neuron is responsible in proportion to its weight
            # into the output, scaled by its own sigmoid slope.
            error_h = delta_output * w_hidden_output[h]
            delta_hidden.append(error_h * sigmoid_derivative(hidden_outputs[h]))

        # --- gradient descent: nudge the weights ---
        # output-layer weights & bias
        for h in range(2):
            w_hidden_output[h] += learning_rate * delta_output * hidden_outputs[h]
        bias_output += learning_rate * delta_output

        # hidden-layer weights & biases
        for h in range(2):
            for i in range(2):
                w_input_hidden[h][i] += learning_rate * delta_hidden[h] * inputs[i]
            bias_hidden[h] += learning_rate * delta_hidden[h]

    # print progress occasionally so you can WATCH the error fall
    if epoch % 1000 == 0:
        print(f"epoch {epoch:5d}   total error = {total_error:.4f}")


# ---------------------------------------------------------------------------
# 6. TEST: did it actually learn?
# ---------------------------------------------------------------------------
print("\nDone. Final predictions (target in parentheses):\n")
for inputs, target in training_data:
    _, output = forward(inputs)
    print(f"  {inputs} -> {output:.3f}   (should be {target})")

print(
    "\nIf the outputs are close to their targets, the network LEARNED XOR\n"
    "purely by nudging random numbers toward less error. That's all AI is,\n"
    "scaled up: more neurons, more layers, more data, faster math."
)
