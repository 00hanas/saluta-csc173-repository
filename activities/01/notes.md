# Lecture 01 Activity: Notes
Name: **Juhanara M. Saluta** · Student ID: **2023-0167**

## Executed Results & Analysis (Section 6 Exercises, `seed = 42`, 150 epochs)

1. **Perceptron ($\hat{y} = 0.5$):**
   - Setting $1 + 3x_1 - 2x_2 = 0$ with $X = [1.0, 2.0]$ produced $z = 0.0000$ and $\hat{y} = 0.5000$ exactly.

2. **Activations (`"sigmoid"` vs. `"relu"`):**
   - `sigmoid` (baseline): `11.86s`, `train_acc = 0.927`, `test_acc = 0.840`.
   - `relu`: `11.62s`, `train_acc = 0.927`, `test_acc = 0.880`.
   - ReLU was slightly faster in wall-clock time and improved test accuracy by `+0.040` because it avoids sigmoid saturation for positive activations.

3. **Batch Size (`1`, `16`, `150`):**
   - `batch_size = 1`: `48.78s`, `train_acc = 0.927`, `test_acc = 0.820` (4× slower due to per-sample gradient updates and noisy SGD steps).
   - `batch_size = 16`: `11.61s`, `train_acc = 0.927`, `test_acc = 0.840`.
   - `batch_size = 150`: `8.60s`, `train_acc = 0.933`, `test_acc = 0.860` (fastest per 150 epochs because all 150 training samples run in one vectorized step per epoch).

4. **Network Size (`1`, `3`, `32` hidden units):**
   - `1` unit: `11.96s`, `train_acc = 0.940`, `test_acc = 0.880` (since the *Will I pass this class?* dataset is nearly linearly separable, 1 sigmoid unit already generalizes well).
   - `3` units: `12.43s`, `train_acc = 0.927`, `test_acc = 0.840`.
   - `32` units: `11.95s`, `train_acc = 0.933`, `test_acc = 0.860` (higher capacity slightly raises training accuracy over 3 units without improving over 1 unit on this small 50-sample test set).

5. **Loss (`"binary_crossentropy"` vs. `"mse"`):**
   - `binary_crossentropy`: `11.99s`, `train_acc = 0.927`, `test_acc = 0.840`.
   - `mse`: `11.95s`, `train_acc = 0.927`, `test_acc = 0.860`.
   - Both reached identical training accuracy (`0.927`) after 150 Adam epochs on this dataset, with `mse` edging test accuracy by 1 sample (`+0.020`) on the 50-sample test split.

6. **Backprop by hand ($\partial E / \partial w_6$):**
   - Hand calculation: $\frac{\partial E}{\partial w_6} = (o_2 - t_2) \cdot o_2(1 - o_2) \cdot h_1 = (-0.222282)(0.178327)(0.594476) = -0.023564$.
   - `tf.GradientTape` output: `dE/dw6 = -0.023564` (exact match).

## AI and outside help
- Generative AI assisted in structuring the controlled experiment helper function in Section 7 and formatting these notes from the executed Colab outputs.
