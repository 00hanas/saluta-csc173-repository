# Lecture 01 Activity: Notes
Name: **Juhanara M. Saluta** · Student ID: **2023-0167**

## Summary of Exercises (Section 6)

1. **Perceptron ($\hat{y} = 0.5$):**
   - Setting $z = 1 + 3x_1 - 2x_2 = 0$ with $X = [1.0, 2.0]$ gives $z = 0$ and $\hat{y} = \sigma(0) = 0.5$ exactly.

2. **Activations (`"sigmoid"` vs. `"relu"`):**
   - ReLU avoids sigmoid's flat saturation regions for positive pre-activations ($\text{ReLU}'(z) = 1$ for $z > 0$), allowing gradients to flow without vanishing and converging faster than `"sigmoid"` on hidden layers.

3. **Batch Size (`1`, `16`, `150`):**
   - `batch_size = 1` (SGD) updates weights every sample, giving noisy loss curves and much slower wall-clock time per epoch due to Python/CPU overhead.
   - `batch_size = 16` (mini-batch) balances smooth gradient estimates and fast vectorized updates.
   - `batch_size = 150` (full-batch) takes the fewest steps per epoch (fastest per epoch) with a very smooth curve, though it makes fewer parameter updates per epoch.

4. **Network Size (`1`, `3`, `32` hidden units):**
   - `1` hidden unit acts like a single linear boundary and underfits non-linear regions.
   - `3` hidden units fits the boundary cleanly with high train and test accuracy.
   - `32` hidden units increases model capacity substantially, fitting the training set very closely while widening the gap if noise is present (higher overfitting risk).

5. **Loss (`"mse"` vs. `"binary_crossentropy"`):**
   - With a sigmoid output, `"mse"` suffers from smaller gradients when the model is confidently wrong (because $\sigma'(z)$ is tiny near 0 or 1), whereas `"binary_crossentropy"` cancels out the $\sigma'(z)$ factor and penalizes confident errors strongly, producing steeper early convergence.

6. **Backprop by hand ($\partial E / \partial w_6$):**
   - Using $h_1 = 0.594476$, $o_2 = 0.767718$, and target $t_2 = 0.99$:
     $$\frac{\partial E}{\partial w_6} = (o_2 - t_2) \cdot o_2(1 - o_2) \cdot h_1 = (-0.222282)(0.178327)(0.594476) = -0.023564$$
   - Matches `tape.gradient(E, w6)` to 6 decimal places.

## AI and outside help
- Generative AI assisted in formatting the controlled experiment helper function and verifying the Exercise 6 partial-derivative arithmetic.
