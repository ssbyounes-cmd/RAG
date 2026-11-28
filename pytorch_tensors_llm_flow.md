# PyTorch Tensors & How Vectors Flow Through an LLM

## 1. What is a Tensor?
Tensors are multidimensional arrays-like objects of the PyTorch library that are optimized for the LLM generation process.

While structurally similar to nested Python lists, tensors enforce strict rules that make them fast and reliable for deep learning:
* **Uniform Grid:** Every row, column, and layer must have the exact same length (no jagged lists).
* **Contiguous Memory:** All numbers are stored in one continuous block of RAM/VRAM, allowing GPUs to read thousands of values simultaneously.
* **Single Data Type:** Every value inside a tensor shares the exact same type (e.g., `float32`, `int64`), removing type-checking overhead.
* **Vectorized Math:** Supports instant element-wise operations (`+`, `-`, `*`, `/`) and matrix multiplications (`@`) without slow Python `for` loops.

---

## 2. How Vectors Are Processed Inside a Tensor

### Step 1: Tokenization (Creating the Initial Tensor)
When you encode a prompt, the tokenizer converts words into integer token IDs inside a **2D tensor** shaped `(batch_size, sequence_length)`.
* `tensor[0]` accesses the first prompt in the batch.
* Inside `tensor[0]`, you see a 1D list of integer IDs:
  ```python
  # Shape: (1, 3) -> 1 prompt, 3 tokens
  tensor = [[101, 2054, 102]]
  tensor[0] # -> [101, 2054, 102]
  ```

### Step 2: The Embedding Layer (Replacing IDs with Vectors)
**Yes—conceptually, every single token ID is replaced with a list (vector) of numbers.** 
* Instead of holding a single integer ID, each token slot expands into a vector of size `d_model` (e.g., 768 or 4096 floats).
* Adding this new list inside each token position increases the tensor from **2D to 3D**: `(batch_size, sequence_length, embedding_dim)`.
  ```python
  # Before Embedding — Shape: (1, 3)
  [[101, 2054, 102]]

  # After Embedding — Shape: (1, 3, 4) (assuming 4 numbers per vector)
  [[
    [0.12, -0.45, 0.88, 0.03],  # Vector for token 101
    [0.91,  0.22, -0.10, 0.54], # Vector for token 2054
    [-0.33, 0.67, 0.19, -0.72]  # Vector for token 102
  ]]
  ```
* *Note:* Under the hood, PyTorch creates a brand-new 3D float tensor by looking up each ID's row in a giant embedding table, rather than mutating the original integer tensor in place.

### Step 3: How Vectors Mutate Inside the Tensor (Transformer Layers)
Once the tensor is in its 3D shape `(batch, sequence, embedding_dim)`, **its shape stays constant** as it passes through dozens of transformer blocks. Inside each block, the vectors continuously update ("mutate") through two main steps:

1. **Self-Attention (Mixing Across Tokens):**
   * Vectors look at the other vectors in the same sequence (`sequence_length` axis) to gather context.
   * *Example:* The vector for `"bank"` updates its numbers depending on whether `"river"` or `"money"` is nearby.
   * **Residual Addition (`tensor + attention_output`):** The newly calculated context vector is added element-by-element (`+`) back onto the original token vector, enriching its meaning without erasing what the word originally was.

2. **Feed-Forward Network / MLP (Refining Each Vector):**
   * Each token's vector is multiplied (`@`) by learned weight matrices and passed through activation functions.
   * This transforms the numbers inside each vector independently to extract deeper patterns, followed by another element-wise residual addition (`tensor + mlp_output`).

### Summary of the Lifecycle
1. **Prompt Text:** 
 `["Hello world"]`
2. **Tokenizer:** 
 2D Tensor of IDs: `(1, 2)`
3. **Embedding Layer:** 
 Replaces each ID with a vect:or 
 3D Tensor: `(1, 2, 4096)`
4. **Transformer Blocks:** 
 Vectors update via matrix multiplication (`@`) and element-wise addition (`+`), keeping shape `(1, 2, 4096)`
5. **Output Head:** 
 The final token's updated vector is projected back to vocabulary probabilities to pick the next token ID.
