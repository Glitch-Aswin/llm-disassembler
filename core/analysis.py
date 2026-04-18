import torch

def inspect_parameters(model):

    named_params=model.named_parameters()
    param_count = 0
    layer_index_curr =0
    hidden_layers = 1


    for name,param in named_params:

        if name.startswith("transformer.h."):
            layer_index = int(name.split(".")[2])
            if layer_index != layer_index_curr:
                hidden_layers+=1
                layer_index_curr = layer_index                    
                print("Current hidden layer:",layer_index_curr)

        print("Name:",name)
        print("Shape of the parameter:",param.shape)
        # values = param.detach().numpy()

        # print(values.shape)

        # size = 1

        # for i in range (len(values.shape)):
        #     size *= values.shape[i]
        size = param.numel()
        param_count+=size

    return named_params,param_count,hidden_layers

def analyse_cos_sim(cos_sim):
    if cos_sim is not None:
            if cos_sim > 0.98:
                change = "very small change"
            elif cos_sim > 0.9:
                change = "moderate refinement"
            else:
                change = "significant transformation"
    else:
        change = "embedding layer"
    return change

def analyse_logit(vector,model,tokenizer):
    vector = model.transformer.ln_f(vector)
    logits = model.lm_head(vector)
    pred_id = torch.argmax(logits).item()
    pred_token = tokenizer.decode([pred_id])
    return pred_token


def analyse_output(model, outputs, tokenizer):
    hidden = outputs.hidden_states
    prev_vector = None

    for i in range(len(hidden)):
        vector = hidden[i][0, -1, :]

        l2_norm = torch.norm(vector).item()
        mean = torch.mean(vector).item()
        std = torch.std(vector).item()

        if prev_vector is not None:
            cos_sim = torch.nn.functional.cosine_similarity(
                vector, prev_vector, dim=0
            ).item()
        else:
            cos_sim = None

        print(f"Layer {i} → norm={l2_norm:.3f}, mean={mean:.3f}, std={std:.3f}, cos_sim={cos_sim}")

        change = analyse_cos_sim(cos_sim)
        print(f"Layer {i}: {change}")

        pred_token = analyse_logit(vector, model, tokenizer)

        print(f"Layer {i}: predicts → {pred_token}\n")

        prev_vector = vector

