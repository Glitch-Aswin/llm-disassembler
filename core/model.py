from transformers import AutoModelForCausalLM,AutoTokenizer

# def load_model(model_name : str):
#     model = AutoModelForCausalLM.from_pretrained(model_name)
#     return model

# def load_tokenizer(model_name : str):
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     return tokenizer

def init_model(model_name : str):
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name)
        print("Model imported...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model.eval()
        return model,tokenizer
    except Exception as e:
        print("Enter valid model name...")
        print("Error: ",e)
        

def prepare_input(text : str, tokenizer ):
    print("Text to be tokenized: ",text)
    encoded_input = tokenizer(text, truncation=True, return_tensors="pt")
    print("Encoded input: ",encoded_input)
    return encoded_input

