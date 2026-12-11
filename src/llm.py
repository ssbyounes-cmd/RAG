from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, util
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


class Mini_Model():
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def encoder(self, chunks: list[str], show_bar: bool=False):
        return self.model.encode(
            chunks, convert_to_tensor=True, show_progress_bar=show_bar, batch_size=32,
            normalize_embeddings=True, device="cpu"
        )
        # This returns a tensor of shape (num_chunks, embedding_dim) where each row corresponds to the embedding of a chunk.

    def retrieve(self, query: str, k: int, embeddings: torch.Tensor):
        encoded_query = self.encoder([query])
        scores = util.cos_sim(encoded_query, embeddings) # Compute the cosine similarity between the query and each embedding. The result is a tensor of shape (1, num_chunks) where each element represents the similarity score between the query and a chunk.
        topk = torch.topk(scores[0], k, sorted=True).indices
        return topk


# model = Mini_Model("sentence-transformers/all-MiniLM-L6-v2")



# embeddings = model.encoder(["This is the first chunk.", "baaaa3 no picks", "We ate pizza for dinner.", "This is the fourth piece of meat."], True)

# retrieved_indices = model.retrieve("What's on dinner tonight?", embeddings=embeddings)

# print(retrieved_indices)

























# def encoder(self, chunks: list[str], save_path: str = "data/processed/minimodel_embeddings.pt"):
#     msgs_tokens = self.tokenizer(chunks, return_tensors="pt", padding=True, truncation=True)
#     with torch.no_grad():
#         output = self.model(**msgs_tokens)

#     # multiply the output by the attention mask to ignore padding tokens
#     attention_mask = msgs_tokens["attention_mask"].unsqueeze(-1).expand(output.last_hidden_state.shape).float()
#     masked_embeddings = output.last_hidden_state * attention_mask
#     masked_output = masked_embeddings.sum(dim=1) / attention_mask.sum(dim=1)  # mean pooling to get a single vector representation for each chunk
#     final_output = torch.nn.functional.normalize(masked_output, p=2, dim=1)
#     torch.save(final_output, save_path)