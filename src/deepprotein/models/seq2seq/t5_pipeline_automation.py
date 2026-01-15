import os
import subprocess

import pandas as pd
from Bio import SeqIO
from ttk.io import topology_parser
from ttk.io.visualize import align_n_view_seqs
from ttk.utils.calc_aligned_rmsd import get_pocket

NUM_ITER = 2  # number of iterations to run
NUM_BEAM = 5  # top n designs to pick from seq2seq inference
THERM_DB = "/export/kellywang/dataset/IMG/fasta/thermophilic/filtered_combined_thermophilic.fasta"
HYPER_DB = "/export/kellywang/dataset/IMG/fasta/hyperthermophilic/filtered_hyperthermophilic_sp_tr.fasta"
seq2seq_dir = os.path.dirname(os.path.abspath(__file__))
peft_model_id = os.path.join(seq2seq_dir, "v2/prot_t5_xl_uniref50_LORA_SEQ_2_SEQ_LM_v3")
seq2seq_script_path = os.path.join(seq2seq_dir, "inference.py")
starting_fasta = "/export/kellywang/cases/nontherm2therm/D‑p‑hydroxyphenylglycine/generated_fasta/41.fasta"

# process input pdb to get pocket residues
PDBF = "/export/kellywang/cases/nontherm2therm/D‑p‑hydroxyphenylglycine/1erz1_cphpg.pdb"
original_top = topology_parser.topology_from_pdb(PDBF)
pocket_res = get_pocket(original_top, 6)
print(
    "Residues around pocket:", pocket_res
)  # return the res_seq (the original index in pdb)


wt = "MTRQMILAVGQQGPIARAETREQVVVRLLDMLTKAASRGANFIVFPELALTTFFPRWHFTDEAELDSFYETEMPGPVVRPLFEKAAELGIGFNLGYAELVVEGGVKRRFNTSILVDKSGKIVGKYRKIHLPGHKEYEAYRPFQHLEKRYFEPGDLGFPVYDVDAAKMGMFICNDRRWPEAWRVMGLRGAEIICGGYNTPTHNPPVPQHDHLTSFHHLLSMQAGSYQNGAWSAAAGKVGMEENCMLLGHSCIVAPTGEIVALTTTLEDEVITAAVDLDRCRELREHIFNFKQHRQPQHYGLICEL"
print("wt length: ", len(wt))


def get_invalid_design(aln):
    for idx, each_aln in enumerate(aln):
        if each_aln.id.isalpha():
            wt_idx = idx

    invalid = set()
    pid_with_wt = {}
    wt_offset = 0
    for i in range(len(aln)):
        if aln[i].id == "wt":
            continue
        ct = 0
        for aln_idx, (orig, mut) in enumerate(
            zip(aln[wt_idx], aln[i])
        ):  # aln_idx starts from 0
            if orig == "-":
                print("- encounterd in here", aln[i].id)
                wt_offset += 1
            elif orig == mut:
                ct += 1
            else:
                if aln_idx + 1 - wt_offset in pocket_res:
                    print("pocket residue changed in design {}!".format(aln[i].id))
                    invalid.add(int(aln[i].id))
                    print("id: ", aln[i].id, "res idx:", aln_idx + 1 - wt_offset)
                    print("orig: ", orig, "mut: ", mut)

        pid_with_wt[aln[i].id] = ct / len(aln[-1])

    print("Designs changed pocket residues: ", invalid)
    return invalid, pid_with_wt


def run(i, fasta):
    # run seq2seq inference
    print("Starting fasta: {}".format(fasta))
    outputf = "gen_iter_{}.fasta".format(i)
    if os.path.exists(outputf):
        print("output fasta file {} already exists, skipping".format(outputf))
    else:
        print("running seq2seq inference on {}".format(starting_fasta))
        # Updated command for Hydra-based inference.py
        command = " ".join(
            [
                "python3",
                seq2seq_script_path,
                f"model.peft_model_path={peft_model_id}",
                f"input.file={starting_fasta}",
                f"output.file={outputf}",
                "generation.num_samples=10",
            ]
        )
        print(command)
        subprocess.run(command, shell=True, check=True)

    # run blastp with thermophilic protein
    blast_template = 'blastp -query {} -subject {} -max_target_seqs 5 -evalue 1e-8 \
        -outfmt "10 qseqid sseqid bitscore score evalue pident positive qlen slen mismatch gapopen" -out {}'
    print("Running blastp with thermophilic protein.....")
    blast_therm_out = "iter{}_therm_blastp.csv".format(i)
    command = blast_template.format(
        "gen_iter_{}.fasta".format(i), THERM_DB, blast_therm_out
    )
    print(command)
    subprocess.run(command, shell=True, check=True)

    # run blastp with hyperthermophilic protein
    print("Running blastp with hyperthermophilic protein.....")
    blast_hypertherm_out = "iter{}_hypertherm_blastp.csv".format(i)
    command = blast_template.format(
        "gen_iter_{}.fasta".format(i), HYPER_DB, blast_hypertherm_out
    )
    print(command)
    subprocess.run(command, shell=True, check=True)

    # check residues around pocket in the alignment
    seqs_dict = {}
    with open("gen_iter_{}.fasta".format(i), "r") as f:
        for record in SeqIO.parse(f, "fasta"):
            if len(str(record.seq)) <= len(wt) and str(record.seq) != wt:
                seqs_dict[str(record.id)] = str(record.seq)
    filtered_design_idx = [int(x) for x in seqs_dict.keys()]
    seqs_dict["wt"] = wt
    print("Number of sequences(including wt): {}".format(len(seqs_dict)))

    # align sequences
    _, aln = align_n_view_seqs(seqs_dict, plot_width=1000)
    invalid, pid_with_wt = get_invalid_design(aln)
    pid_df = pd.DataFrame.from_dict(pid_with_wt, orient="index", columns=["pid"])
    # import pdb; pdb.set_trace()
    pid_df.to_csv("iter{}_seq_pid_with_wt.csv".format(i))

    # load blast result and pick top 1
    df = pd.read_csv(blast_therm_out)
    df.columns = [
        "qseqid",
        "sseqid",
        "bitscore",
        "score",
        "evalue",
        "pident",
        "positive",
        "qlen",
        "slen",
        "mismatch",
        "gapopen",
    ]
    # print(df.shape)
    df = df[(~df["qseqid"].isin(invalid)) & (df["qseqid"].isin(filtered_design_idx))]
    print("Remaining valid designs:", len(df["qseqid"].unique()))
    df.sort_values(by=["bitscore"], ascending=False, inplace=True)
    print("Sorting by blast bitscore")
    print(df.head())
    df.to_csv("iter{}_therm_blastp_sorted.csv".format(i), index=False)

    # pick top 1  TODO change to num beam
    selected_ids = list(df["qseqid"].unique()[:NUM_BEAM])  # pick top 1
    print("Selected ids: ", selected_ids)
    for each in selected_ids:
        print(
            "Selected id: {}, blast bitscore: {}".format(
                each, df[df["qseqid"] == each]["bitscore"].values[0]
            )
        )

        ofasta = os.path.join("gen_iter_{}_seq_{}.fasta".format(i, each))
        with open(ofasta, "w+") as fout:
            fout.write(">{}\n{}\n".format(each, seqs_dict[str(each)]))

    queue = [
        (i + "_" + str(j), "gen_iter_{}_seq_{}.fasta".format(i, selected_ids[j]))
        for j in range(NUM_BEAM)
    ]
    return queue


# CWD = os.getcwd()
queue = [("0", starting_fasta)]
while queue:
    i, starting_fasta = queue.pop(0)
    # if len(i.split("_")) > NUM_ITER:
    #     continue
    print("iter: {}".format(i))

    # print("Changing directory to {}".format(os.path.join(CWD, "iter{}".format(i))))
    # os.chdir(os.path.join(CWD, "iter{}".format(i)))
    tmp = run(i, starting_fasta)
    if len(tmp[0][0].split("_")) > NUM_ITER:
        continue
    queue.extend(tmp)
    print("queue: ", queue)
