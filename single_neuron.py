"""
A single neuron, from scratch, in pure Python.

GOAL: learn the OR function.
    input -> output
    (0,0) -> 0
    (0,1) -> 1
    (1,0) -> 1
    (1,1) -> 1

Why OR? Because one neuron CAN learn it. OR is linearly separable: you can draw
one straight line that separates the 0 case from the 1 cases.

This is the simplest useful neural-network example:

    2 inputs -> 1 neuron -> 1 output

Run it:   python3 single_neuron.py
"""

import math
import random

random.seed(42)


# ---------------------------------------------------------------------------
# 1. THE NEURON'S "SQUASH" FUNCTION
# ---------------------------------------------------------------------------
# The neuron first computes a plain weighted sum:
#
#     total = bias + input_0 * weight_0 + input_1 * weight_1
#
# Then sigmoid squashes that total into the range (0, 1).
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


# During learning, we need to know how sensitive sigmoid is at the current
# output. If the output changes easily, we can make a stronger update. If it is
# almost flat, the update becomes smaller.
def sigmoid_derivative(s):
    return s * (1.0 - s)


# ---------------------------------------------------------------------------
# 2. THE NEURON'S KNOWLEDGE: weights and bias
# ---------------------------------------------------------------------------
# The entire "memory" of this model is just two weights and one bias.
# We start random, so at first the neuron knows nothing useful.
weights = [random.uniform(-1, 1) for _ in range(2)]
bias = random.uniform(-1, 1)


# ---------------------------------------------------------------------------
# 3. FORWARD PASS: make a prediction
# ---------------------------------------------------------------------------
def forward(inputs):
    total = bias
    for i in range(2):
        total += inputs[i] * weights[i]
    return sigmoid(total)


# ---------------------------------------------------------------------------
# 4. TRAINING DATA
# ---------------------------------------------------------------------------
training_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 1),
]


# ---------------------------------------------------------------------------
# 5. LEARNING LOOP
# ---------------------------------------------------------------------------
# The loop is:
#
#   1. Make a prediction.
#   2. Measure the error.
#   3. Use the derivative to decide how strongly to update.
#   4. Nudge weights and bias.
#
# There is no hidden layer here, so there is no "push blame backward through
# layers" step. This is the smallest version of gradient descent.
learning_rate = 0.5
epochs = 5000

print("Training one neuron on OR...\n")

for epoch in range(epochs):
    total_error = 0.0

    for inputs, target in training_data:
        output = forward(inputs)

        error = target - output
        total_error += error ** 2

        # "delta" is the correction signal for this neuron.
        delta = error * sigmoid_derivative(output)

        # Each weight changes in proportion to its input.
        # If input[i] is 0, that input did not contribute, so its weight does
        # not change for this training example.
        for i in range(2):
            weights[i] += learning_rate * delta * inputs[i]

        # The bias is always active, so it changes every example.
        bias += learning_rate * delta

    if epoch % 500 == 0:
        print(f"epoch {epoch:5d}   total error = {total_error:.4f}")


# ---------------------------------------------------------------------------
# 6. TEST
# ---------------------------------------------------------------------------
print("\nDone. Final predictions for OR (target in parentheses):\n")
for inputs, target in training_data:
    output = forward(inputs)
    print(f"  {inputs} -> {output:.3f}   (should be {target})")

print("\nLearned numbers:")
print(f"  weights = [{weights[0]:.3f}, {weights[1]:.3f}]")
print(f"  bias    = {bias:.3f}")

print(
    "\nA single neuron is useful, but limited. It can learn OR or AND because\n"
    "one straight-line boundary is enough. It cannot learn XOR well; XOR needs\n"
    "a hidden layer like the one in tiny_neural_net.py."
)
