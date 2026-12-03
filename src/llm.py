from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class LLM_Model:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name) # this is for tokenizing the input text into tokens that the model can understand
        self.model = AutoModelForCausalLM.from_pretrained(model_name) # this is for loading the pre-trained model weights and architecture from the specified model name
        self.model.eval() # this is for setting the model to evaluation mode, which disables certain training-specific behaviors like dropout and batch normalization, making it suitable for inference
        

    def generate(self, query: str, chunks: list[str]):
        chunks_joined = "\n".join(chunk for chunk in chunks)
        messages = [
            {"role": "system",
             "content": "You are a helpful assistant. Answer the question using only the provided context. If the answer is not contained within the context, say 'I don't know'."},
            {"role" : "user",
             "content": f"Context:\n{chunks_joined}\n\nQuestion: {query}"}
        ]

        msgs_ml = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

        msgs_tokens = self.tokenizer(msgs_ml, return_tensors="pt") # we chose pytorch

        with torch.no_grad():
            output = self.model.generate(**msgs_tokens, max_new_tokens=2000, do_sample=False) # do_sample=False means the model will choose greedy decoding instead of sampling.

        len_prompt = msgs_tokens["input_ids"].shape[1]
        result = output[0][len_prompt:]


        generated_text = self.tokenizer.decode(result, skip_special_tokens=True) # special tokens are tokens that have a specific meaning in the model's vocabulary, such as padding tokens or end-of-sequence tokens. By skipping them, we get a cleaner output that only contains the generated text.

        if "</think>" in generated_text:
            generated_text = generated_text.split("</think>")[-1]
    
        return generated_text.strip()


# model = LLM_Model("Qwen/Qwen3-0.6B")

# print(
# model.generate("What's on dinner tonight?", ["ergege ergqer", "egeg53435 24254wfw w54", "5w43w 3w4f3 3we 3w43w5e4 "])
# )

