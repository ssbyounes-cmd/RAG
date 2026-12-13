"""Answer generation with a small local causal language model."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LLMModel:
    """Wrapper around a causal LM that answers from retrieved context."""

    def __init__(self, model_name: str):
        """Load the tokenizer and the model.

        Args:
            model_name: Name of the Hugging Face model (e.g. Qwen3-0.6B).
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        # Inference mode: disables dropout and similar training behaviors
        self.model.eval()

    def generate(self, query: str, chunks: list[str]) -> str:
        """Answer a question using only the given context chunks.

        Args:
            query: The question to answer.
            chunks: Retrieved text chunks used as context.

        Returns:
            The generated answer, without any "thinking" part.
        """
        if not query.strip():
            return "Query is empty. Please provide a valid question."
        chunks_joined = "\n".join(chunk for chunk in chunks)
        messages = [
            {"role": "system",
             "content": "You are a helpful assistant. Answer the question using only the provided context. If the answer is not contained within the context, say 'I don't know'."},
            {"role": "user",
             "content": f"Context:\n{chunks_joined}\n\nQuestion: {query}"},
        ]

        msgs_ml = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )

        msgs_tokens = self.tokenizer(msgs_ml, return_tensors="pt")

        with torch.no_grad():
            # do_sample=False: greedy decoding
            output = self.model.generate(
                **msgs_tokens, max_new_tokens=2000, do_sample=False
            )

        len_prompt = msgs_tokens["input_ids"].shape[1]
        result = output[0][len_prompt:]

        # Skip special tokens (padding, end-of-sequence...) for a clean text
        generated_text = self.tokenizer.decode(result, skip_special_tokens=True)

        if "</think>" in generated_text:
            generated_text = generated_text.split("</think>")[-1]

        return generated_text.strip()
