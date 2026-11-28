from transformers import Autotokenizer, AutoModelForCasualLLM


class LLM_Model:
    def __init__(self, model_name: str):
        self.tokenizer = Autotokenizer.from_pretrained(model_name) # this is for tokenizing the input text into tokens that the model can understand
        self.model = AutoModelForCasualLLM.from_pretrained(model_name) # this is for loading the pre-trained model weights and architecture from the specified model name
        self.model.eval() # this is for setting the model to evaluation mode, which disables certain training-specific behaviors like dropout and batch normalization, making it suitable for inference
        
        
    