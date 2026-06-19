# Single Neuron Learning Loop

This note explains the main training loop from `single_neuron.py`.

The loop is the whole "learning" part:

```python
for inputs, target in training_data:
    output = forward(inputs)

    error = target - output
    total_error += error ** 2

    delta = error * sigmoid_derivative(output)

    for i in range(2):
        weights[i] += learning_rate * delta * inputs[i]

    bias += learning_rate * delta
```

At a high level, for each training example it does:

```text
1. Make a prediction.
2. Compare prediction to the correct answer.
3. Calculate a correction amount.
4. Change the weights and bias slightly.
```

## The Training Example

```python
for inputs, target in training_data:
```

`training_data` contains examples like:

```python
([0, 0], 0)
([0, 1], 1)
([1, 0], 1)
([1, 1], 1)
```

So during one loop, you might have:

```python
inputs = [0, 1]
target = 1
```

This means:

```text
For these inputs, the correct answer should be 1.
```

## Make A Prediction

```python
output = forward(inputs)
```

The neuron makes a prediction.

Internally, `forward(inputs)` does this:

```python
total = bias + inputs[0] * weights[0] + inputs[1] * weights[1]
output = sigmoid(total)
```

So maybe the correct answer is `1`, but the neuron predicts:

```text
output = 0.63
```

That is not perfect, but it is in the right direction.

## Measure The Error

```python
error = target - output
```

This asks:

```text
How wrong was the prediction?
```

Example:

```text
target = 1
output = 0.63

error = 1 - 0.63 = 0.37
```

Positive error means:

```text
The output was too low. Push it up.
```

Negative error means:

```text
The output was too high. Push it down.
```

Example:

```text
target = 0
output = 0.72

error = 0 - 0.72 = -0.72
```

## Track Total Error

```python
total_error += error ** 2
```

This is only for tracking progress. It does not directly train the neuron.

We square the error because:

```text
negative errors become positive
bigger mistakes count more
```

Examples:

```text
error = 0.1   -> squared error = 0.01
error = 0.8   -> squared error = 0.64
error = -0.8  -> squared error = 0.64
```

At the end of one epoch, `total_error` tells us how badly the neuron did across
all examples.

It is not a percentage. It is the sum of squared mistakes.

## Calculate Delta

```python
delta = error * sigmoid_derivative(output)
```

This is the most important line.

`error` says:

```text
which direction should we move?
```

`sigmoid_derivative(output)` says:

```text
how sensitive is the neuron right now?
```

Together:

```text
delta = how much we should try to change the neuron's raw behavior
```

Why use the derivative?

Because the neuron's final output is passed through sigmoid. Sigmoid is curved,
not straight. Changing a weight by a little bit does not always change the
output by the same amount.

The derivative tells us the local slope of sigmoid.

If sigmoid is steep here:

```text
small weight change -> meaningful output change
```

If sigmoid is flat here:

```text
small weight change -> tiny output change
```

So this line means:

```text
Correction = mistake * sensitivity
```

## Update The Weights

```python
for i in range(2):
    weights[i] += learning_rate * delta * inputs[i]
```

This updates each weight.

The formula is:

```text
new weight = old weight + learning_rate * delta * input
```

Each part has a job.

`learning_rate` controls how big the step is.

In `single_neuron.py`, it is:

```python
learning_rate = 0.5
```

A larger learning rate is faster, but may overshoot.

A smaller learning rate is slower, but steadier.

`delta` says the direction and strength of the correction.

Positive delta:

```text
increase weights
```

Negative delta:

```text
decrease weights
```

`inputs[i]` says whether that input contributed.

Suppose the example is:

```python
inputs = [0, 1]
```

Then:

```python
weights[0] += learning_rate * delta * 0
weights[1] += learning_rate * delta * 1
```

So `weights[0]` does not change, because input `0` was off.

Only `weights[1]` changes.

That makes sense: if an input was `0`, it had no effect on this prediction, so
we do not blame its weight for the mistake.

## Update The Bias

```python
bias += learning_rate * delta
```

The bias is updated too.

The bias is like an always-on input with value `1`.

You can imagine the neuron as secretly having this extra input:

```text
inputs = [real_input_0, real_input_1, 1]
```

That final `1` is the bias input.

So the bias update is like:

```python
bias += learning_rate * delta * 1
```

The bias changes every time because it always contributes to the neuron's
prediction.

## Concrete Example

Suppose:

```python
inputs = [0, 1]
target = 1
output = 0.60
learning_rate = 0.5
```

Then:

```python
error = target - output
error = 1 - 0.60
error = 0.40
```

The output is too low, so we need to increase it.

Sigmoid derivative:

```python
sigmoid_derivative(0.60) = 0.60 * (1 - 0.60)
                         = 0.24
```

Delta:

```python
delta = error * derivative
delta = 0.40 * 0.24
delta = 0.096
```

Weight updates:

```python
weights[0] += 0.5 * 0.096 * 0
weights[1] += 0.5 * 0.096 * 1
```

So:

```python
weights[0] += 0
weights[1] += 0.048
```

Bias:

```python
bias += 0.5 * 0.096
bias += 0.048
```

The neuron predicted too low, so the active weight and bias increase.

Next time it sees `[0, 1]`, the output should be a little higher.

That is learning.

## Short Mental Model

```text
If the answer is too low:
    increase the weights that were active

If the answer is too high:
    decrease the weights that were active

Use the derivative because sigmoid is curved.

Use the learning rate so changes happen gradually.
```
