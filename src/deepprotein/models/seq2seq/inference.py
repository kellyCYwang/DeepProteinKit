import os
import sys

import hydra
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from peft import PeftConfig, PeftModel
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, T5Tokenizer

from deepprotein.models.seq2seq.utils import calc_pident, preprocess


@hydra.main(version_base=None, config_path="../../../../configs", config_name="seq2seq")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Base Model
    # Access model.name for base model (unified from seq2seq.yaml)
    base_model_name = cfg.model.get("base_model", cfg.model.get("name"))
    print(f"Loading base model: {base_model_name}")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        base_model_name, low_cpu_mem_usage=True
    )
    tokenizer = T5Tokenizer.from_pretrained(base_model_name, do_lower_case=False)

    # Load LoRA Adapter if specified
    if cfg.model.peft_model_path:
        print(f"Loading LoRA adapter from: {cfg.model.peft_model_path}")
        model = PeftModel.from_pretrained(model, cfg.model.peft_model_path)

    model.to(device)
    model.eval()

    # Load Data
    # Can be a single sequence (CLI override), a fasta file, or a CSV
    sequences = []
    if cfg.inference.sequence:
        sequences.append({"id": "cli_input", "seq": cfg.inference.sequence})
    elif cfg.inference.file:
        if cfg.inference.file.endswith(".fasta") or cfg.inference.file.endswith(".fa"):
            from Bio import SeqIO

            with open(cfg.inference.file, "r") as f:
                for record in SeqIO.parse(f, "fasta"):
                    sequences.append({"id": str(record.id), "seq": str(record.seq)})
        elif cfg.inference.file.endswith(".csv"):
            df = pd.read_csv(cfg.inference.file)
            col = cfg.inference.col_name if cfg.inference.col_name else df.columns[0]
            for idx, row in df.iterrows():
                sequences.append({"id": f"seq_{idx}", "seq": row[col]})

    print(f"Loaded {len(sequences)} sequences for inference.")

    results = []

    for item in tqdm(sequences):
        seq = preprocess(item["seq"])
        inputs = tokenizer(
            seq,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=cfg.inference.generation.max_len,
        )
        input_ids = inputs.input_ids.to(device)
        attention_mask = inputs.attention_mask.to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=cfg.inference.generation.max_len,
                num_return_sequences=cfg.inference.generation.num_samples,
                do_sample=cfg.inference.generation.do_sample,
                temperature=cfg.inference.generation.temperature,
            )

        decoded_outputs = []
        for i, out_seq in enumerate(outputs):
            decoded = tokenizer.decode(out_seq, skip_special_tokens=True).replace(
                " ", ""
            )
            decoded_outputs.append(decoded)

            results.append(
                {
                    "id": item["id"],
                    "input_seq": item["seq"],
                    "generated_seq": decoded,
                    "sample_idx": i,
                }
            )

    # Save results
    if cfg.inference.outputf:
        df_res = pd.DataFrame(results)
        df_res.to_csv(cfg.inference.outputf, index=False)
        print(f"Results saved to {cfg.inference.outputf}")
    else:
        for res in results:
            print(f"> {res['id']} sample {res['sample_idx']}")
            print(f"In:  {res['input_seq']}")
            print(f"Out: {res['generated_seq']}")


if __name__ == "__main__":
    main()
