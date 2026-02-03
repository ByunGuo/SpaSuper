import sys
import numpy as np
import pandas as pd

from utils import read_lines, save_pickle



def calculate_pcc_matrix(path, gene_expression_matrix):
    """
    :param gene_expression_matrix: (cells, genes)
    :return: PCC matrix(genes, genes)
    """
    gene_names = read_lines(f'{path}/gene-names.txt')
    gene_expression_matrix = gene_expression_matrix.T
    
    centered_data = gene_expression_matrix - np.mean(gene_expression_matrix, axis=1, keepdims=True)
    std_dev = np.std(centered_data, axis=1, keepdims=True)
    std_dev[std_dev == 0] = 1
    normalized_data = centered_data / std_dev

    # compute pcc matrix
    pcc_matrix = np.dot(normalized_data, normalized_data.T) / gene_expression_matrix.shape[1]
    pcc_matrix = pd.DataFrame(pcc_matrix, columns=gene_names, index=gene_names)

    return pcc_matrix

if __name__ == "__main__":

    base_path = sys.argv[1]

    gene_data = pd.read_csv(f'{base_path}/cnts.tsv', sep='\t', header=0, index_col=0)
    order = gene_data.var().to_numpy().argsort()[::-1]
    #training genes
    gene_names = read_lines(f'{base_path}/gene-names.txt')

    gene_data_test = gene_data.iloc[:, order]
    #reorder gene expression by selected genes
    test = gene_data[gene_names]
    print(gene_data_test.columns.equals(test.columns))

    gene_data_reorder = test.to_numpy()#.drop(['Gene_Block'], axis=1)
    c_ori_matrix = calculate_pcc_matrix(base_path, gene_data_reorder)
    c_ori_matrix.to_csv(f'{base_path}/pcc_ori_reorder.tsv', sep='\t', index=True)
    print("write done\n")