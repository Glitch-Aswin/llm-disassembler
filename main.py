from core import init_model,prepare_input,inspect_parameters,analyse_output

def main():
    model_name = input("Enter the model name:")
    model,tokenizer = init_model(model_name)
    text = input("Enter your input text:")
    encoded_input = prepare_input(text,tokenizer)
    named_params,param_count,hidden_layers = inspect_parameters(model)
    print("\n Total parameters:",param_count)
    print("\n Total hidden layer:",hidden_layers)
    analyse_output(model,encoded_input,tokenizer)



if __name__ == "__main__":
    main()
