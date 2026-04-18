import torch

from core import init_model,prepare_input,inspect_parameters,analyse_output

def main():
    model_name = input("Enter the model name:")
    model,tokenizer = init_model(model_name)
    text = input("Enter your input text:")
    encoded_input = prepare_input(text,tokenizer)
    input_ids = encoded_input["input_ids"]

    steps = int(input("Number of steps"))

    for step in range(10):

        with torch.no_grad():
            outputs = model(input_ids=input_ids, output_hidden_states=True)

        print(f"\n      STEP {step}       ")
        analyse_output(model, outputs, tokenizer)

        logits = outputs.logits
        next_token_logits = logits[:, -1, :]
        next_token_id = torch.argmax(next_token_logits, dim=-1)

        input_ids = torch.cat([input_ids, next_token_id.unsqueeze(0)], dim=1)

        token = tokenizer.decode(next_token_id[0])
        print(f"\nGenerated token: {token}\n")



if __name__ == "__main__":
    main()
