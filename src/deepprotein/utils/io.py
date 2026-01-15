from typing import Dict, List

import pandas as pd
from Bio import SeqIO


def load_fasta_sequences(file_path: str, max_length: int = None) -> List[str]:
    # return as list of strings
    sequences = []
    with open(file_path) as f:
        for record in SeqIO.parse(f, "fasta"):
            if max_length and len(str(record.seq)) > max_length:
                continue
            sequences.append(str(record.seq))
    return sequences


def load_fasta_as_dict(file_path: str, max_length: int = None) -> Dict[str, str]:
    """
    Load protein sequences from a FASTA file.

    Args:
        file_path: Path to the FASTA file.
        max_length: Optional maximum length for sequences. Sequences longer than this will be skipped.

    Returns:
        Dictionary mapping sequence IDs to sequences.
    """
    data = {}
    with open(file_path) as f:
        for record in SeqIO.parse(f, "fasta"):
            if max_length and len(str(record.seq)) > max_length:
                continue
            try:
                # Try to extract UniProt ID if present in the header
                uniprot_id = record.description.strip().split("|")[1]
            except:
                # Fallback to the whole description or ID
                uniprot_id = record.id
            data[uniprot_id] = str(record.seq)
    return data


def load_csv(
    file_path: str, id_col: str = "sequence_id", seq_col: str = "sequence"
) -> Dict[str, str]:
    """
    Load protein sequences from a CSV file.

    Args:
        file_path: Path to the CSV file.
        id_col: Name of the column containing sequence IDs.
        seq_col: Name of the column containing sequences.

    Returns:
        Dictionary mapping sequence IDs to sequences.
    """
    data = {}
    df = pd.read_csv(file_path)
    for _, row in df.iterrows():
        data[row[id_col]] = row[seq_col]
    return data


def load_sequences(file_path: str, max_length: int = None) -> Dict[str, str]:
    """
    Load protein sequences from a file (FASTA or CSV).

    Args:
        file_path: Path to the file.
        max_length: Optional maximum length for sequences.

    Returns:
        Dictionary mapping sequence IDs to sequences.
    """
    if file_path.endswith(".fasta") or file_path.endswith(".fa"):
        return load_fasta_as_dict(file_path, max_length)
    elif file_path.endswith(".csv"):
        return load_csv(file_path)
    else:
        raise ValueError(
            f"Unsupported file format: {file_path}. Please use .fasta or .csv"
        )
