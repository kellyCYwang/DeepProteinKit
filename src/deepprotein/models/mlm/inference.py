import os
import sys

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModelForMaskedLM, AutoTokenizer


@hydra.main(version_base=None, config_path="../../../../configs", config_name="mlm")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Model
    print(f"Loading model: {cfg.model.name}")
    model = AutoModelForMaskedLM.from_pretrained(cfg.model.name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    model.to(device)
    model.eval()

    # Input Sequence
    sequence = cfg.input.sequence
    if not sequence:
        print("Please provide input sequence via input.sequence=...")
        return

    # Masking
    # If sequence has [MASK], use it. Else mask random token?
    # Simple interactive mode: expects [MASK] in input or masks indices provided

    if "[MASK]" not in sequence and hasattr(cfg.input, "mask_idx"):
        # Manual masking
        tokens = list(sequence)
        tokens[cfg.input.mask_idx] = tokenizer.mask_token
        sequence = "".join(
            tokens
        )  # This might break spacing if not careful, better to use tokenizer

    inputs = tokenizer(sequence, return_tensors="pt")
    mask_token_index = torch.where(inputs.input_ids == tokenizer.mask_token_id)[1]

    inputs = inputs.to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    mask_token_logits = logits[0, mask_token_index, :]
    top_k_tokens = (
        torch.topk(mask_token_logits, cfg.generation.top_k, dim=1).indices[0].tolist()
    )

    print(f"Original: {sequence}")
    for token in top_k_tokens:
        print(
            f"Predicted: {sequence.replace(tokenizer.mask_token, tokenizer.decode([token]))}"
        )


if __name__ == "__main__":
    main()
