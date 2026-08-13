import sys

import numpy as np
import pandas as pd

from utils import read_lines


def calculate_pcc_matrix(path, gene_expression_matrix):
    """Calculate the gene-by-gene Pearson correlation matrix."""
    gene_names = read_lines(f'{path}/gene-names.txt')
    gene_expression_matrix = gene_expression_matrix.T

    centered_data = (
        gene_expression_matrix
        - np.mean(gene_expression_matrix, axis=1, keepdims=True)
    )
    std_dev = np.std(centered_data, axis=1, keepdims=True)
    std_dev[std_dev == 0] = 1
    normalized_data = centered_data / std_dev

    pcc_matrix = (
        np.dot(normalized_data, normalized_data.T)
        / gene_expression_matrix.shape[1]
    )
    return pd.DataFrame(pcc_matrix, columns=gene_names, index=gene_names)


if __name__ == "__main__":
    base_path = sys.argv[1]
    gene_data = pd.read_csv(
        f'{base_path}/cnts.tsv', sep='\t', header=0, index_col=0
    )
    gene_names = read_lines(f'{base_path}/gene-names.txt')
    gene_data_reorder = gene_data[gene_names].to_numpy()
    pcc_matrix = calculate_pcc_matrix(base_path, gene_data_reorder)
    pcc_matrix.to_csv(
        f'{base_path}/pcc_ori_reorder.tsv', sep='\t', index=True
    )
    print("write done")
