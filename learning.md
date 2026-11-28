# Qwen 0.6B: Architecture, Training, and Generation Summary

## 1. Pre and Post Training Mechanics
*   **The Goal:** Train the model to predict the next word accurately based on massive datasets.
*   **Ground Truth:** During training, the model is fed input text and told exactly what the "correct" next word is (the ground truth).
*   **Loss Function:** A mathematical equation that compares the model's predicted next word against the actual ground truth. If the prediction is wrong, the loss is high. If it is right, the loss is low.
*   **Backpropagation & Optimizer:** When the loss is high, an optimizer (like gradient descent) uses backpropagation to calculate how much each internal parameter contributed to the error. It then adjusts the model's weights to bring future predictions closer to the ground truth.
*   **Post-Training (Inference):** When you use the model casually, this learning loop is turned off (`model.eval()`). There is no ground truth, no loss function, and weights are frozen. The model relies entirely on its pre-trained weights to generate text.

## 2. Generation Strategies
Once the model calculates the probabilities for what the next word should be, it needs a strategy to pick one:
*   **Greedy Decoding (Temperature = 0):** The model always picks the #1 most probable word. This is deterministic (same prompt = same output every time). 
    *   *Warning for Qwen:* The Qwen documentation explicitly warns against using greedy decoding, as it often causes the model to get stuck in infinite, repetitive loops.
*   **Sampling (Temperature > 0):** The model treats the probabilities like a weighted die. It usually picks a highly probable word, but occasionally picks a slightly less probable one. This introduces healthy variation and prevents repetitive loops. Qwen defaults to sampling (`do_sample=True`).

## 3. The Prediction Pipeline (How Tensors Flow)
When you submit a prompt, libraries like PyTorch handle the underlying math using Tensors (multi-dimensional matrices optimized for GPU processing). Here is the sequence of how data moves:

1.  **Tokenization:** The text string is broken into chunks (tokens) and mapped to integer IDs based on the model's vocabulary (e.g., `[45, 1204, 89]`).
2.  **Embedding (IDs → Vectors):** These integer IDs are immediately converted into dense numerical vectors (Tensors). At this exact moment, they are just isolated definitions of words. These embedding vectors *are* stored as Tensors in your GPU/RAM memory.
3.  **The Hidden Layers (Building Context):** These initial embedding vectors are passed sequentially through the Transformer's hidden layers (Self-Attention and Feed-Forward networks). 
    *   *Mutation:* The vectors do not stay static. As they pass through each layer, the Self-Attention mechanism allows every token's vector to look at every other token's vector. The math literally mutates the numbers inside the vectors to blend their meanings together.
    *   *Example:* The vector for "bank" will mutate differently if the surrounding tokens are "river" versus "money". 
4.  **The Output (Logits):** After passing through all hidden layers, the final, highly-contextualized vectors are projected back against the entire vocabulary to calculate a score (logit) for every possible next word.
5.  **Selection:** The generation strategy (Greedy or Sampling) picks the winning word ID based on those scores.
6.  **Loop:** That new word ID is appended to your input, and the entire process repeats to generate the next word.
7. **Final Output:** The generation loop ends either when the model predicts a special "end of sequence" token or when it reaches a maximum length. It's also worth knowing that the ChatML can help the model ends a thought <|im_end|>. Or start a new one <|im_start|>persona. The start token especially help when managing multiple personas in a single conversation (Ex: system, user, assistant).