from transformers import AutoTokenizer, AutoModelForCausalLM


class LLM_Model:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name) # this is for tokenizing the input text into tokens that the model can understand
        self.model = AutoModelForCausalLM.from_pretrained(model_name) # this is for loading the pre-trained model weights and architecture from the specified model name
        self.model.eval() # this is for setting the model to evaluation mode, which disables certain training-specific behaviors like dropout and batch normalization, making it suitable for inference
        
        

    def generate(self, query: str, chunks: list[str]):
        message = "\n".join(chunk for chunk in chunks)
        self.tokenizer()
