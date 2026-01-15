import re

from Bio import pairwise2


def preprocess(sequence):
    """
    Preprocess protein sequence:
    1. Replace rare/ambiguous amino acids (U, Z, O, B) with X.
    2. Add spaces between residues (for ProtT5 tokenizer).
    """
    sequence = re.sub(r"[UZOB]", "X", sequence)
    sequence = " ".join(list(sequence))
    return sequence


def calc_pident(query_fasta, subject_fasta):
    """
    Calculate percent identity between two sequences.
    """
    alignments = pairwise2.align.globalxx(query_fasta, subject_fasta)
    if not alignments:
        return 0.0
    return alignments[0].score / len(query_fasta)
