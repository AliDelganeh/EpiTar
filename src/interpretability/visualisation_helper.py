import numpy as np
import pandas as pd


def build_aligned(ig_mrna, ig_mirna, df, mirna_ids , transcript_ids):
    
    ig_mrna_np = ig_mrna.detach().cpu().numpy()
    ig_mirna_np = ig_mirna.detach().cpu().numpy()

    df_indexed = df.set_index(["miRNA ID", "mRNA Accession Number"])

    expanded_ig_mrna = []
    expanded_ig_mirna = []
    expanded_dists = []
    expanded_m6a_pos = []
    expanded_seed_start = []
    expanded_seed_end = []
    expanded_mrna_seq = []
    expanded_mirna_seq = []

    for i in range(ig_mrna_np.shape[0]):
        m_id = mirna_ids[i]
        t_id = transcript_ids[i]

        #find row in dataset
        row = df_indexed.loc[(m_id, t_id)]
        
        epivec = row[epivec]
        mirna_seq = row["mirna 5' to 3'"] [::-1]
        mrna_seq = row["target site"]
        seed_region = row["seed_region"]
        s_start, s_end = seed_region

        # if isinstance(row, pd.DataFrame):
        #     row = row.iloc[0]

        m6a_positions = np.where(epivec == 1)[0]

        for m_pos in m6a_positions:
            m_pos = int(m_pos)
            if s_start <= m_pos < s_end:
                dist = 0
            elif m_pos < s_start:
                dist = int(s_start - m_pos)       

                dist = int((s_end - 1) - m_pos)   

        expanded_ig_mrna.append(ig_mrna_np[i])
        expanded_ig_mirna.append(ig_mirna_np[i])
        expanded_dists.append(dist)
        expanded_m6a_pos.append(m6a_positions)   
        expanded_mrna_seq.append(mrna_seq)
        expanded_mirna_seq.append(mirna_seq)
        expanded_seed_start.append(int(s_start))
        expanded_seed_end.append(int(s_end))
    
    expanded_ig_mrna = np.array(expanded_ig_mrna, dtype=np.float32)
    expanded_ig_mirna = np.array(expanded_ig_mirna, dtype=np.float32)
    expanded_dists = np.array(expanded_dists, dtype=np.int32)
    expanded_m6a_pos = np.array(expanded_m6a_pos, dtype=np.int32)
    expanded_seed_start = np.array(expanded_seed_start, dtype=np.int32)
    expanded_seed_end = np.array(expanded_seed_end, dtype=np.int32)
    
    
    sort_idx = np.argsort(expanded_dists)
    sorted_distance = expanded_dists[sort_idx]
    sorted_ig_mrna = expanded_ig_mrna[sort_idx]
    sorted_ig_mirna = expanded_ig_mirna[sort_idx]
    sorted_m6a_pos = expanded_m6a_pos[sort_idx]
    sorted_mrna_seqs = [expanded_mrna_seq[idx] for idx in sort_idx]
    sorted_mirna_seqs = [expanded_mirna_seq[idx] for idx in sort_idx]
    sorted_seed_start = expanded_seed_start[sort_idx]
    sorted_mirna_ids = mirna_ids[sort_idx]
    sorted_mirna_ids = transcript_ids[sort_idx]

    return sorted_ig_mrna, sorted_mrna_seqs, sorted_m6a_pos, sorted_seed_start,\
            sorted_distance, sorted_ig_mirna, sorted_mirna_ids, sorted_mirna_seqs 


def build_aligned_seed_heatmap(ig_mrna, ig_mirna, df, mirna_id , trasnscript_id):
    sorted_ig_mrna, sorted_mrna_seqs,\
        sorted_m6a_pos, sorted_seed_start,\
        sorted_ig_mirna, _, sorted_mirna_seqs = build_aligned(
        ig_mrna, ig_mirna, df, mirna_id , trasnscript_id
        )

    seq_len = sorted_mrna_seqs.shape[1]
    max_left = int(np.max(sorted_seed_start))
    max_right = int(np.max(seq_len - sorted_seed_start))

    total_width =  max_left + max_right
    aligned_matrix = np.full((len(sorted_ig_mrna), total_width), np.nan, dtype=np.float32)
    aligned_m6a_cols = np.zeros(len(sorted_ig_mrna), dtype=np.int32)
 
    for row_idx in range(sorted_ig_mrna.shape[0]):
        start_col = max_left - sorted_seed_start[row_idx]
        aligned_matrix[row_idx, start_col : start_col + seq_len] = sorted_ig_mrna[row_idx]
        aligned_m6a_cols[row_idx] = start_col + sorted_m6a_pos[row_idx]

    #miRNA
    aligned_mirna_matrix = np.full_like(sorted_ig_mirna, np.nan, dtype=np.float32)
    for i in range(len(sorted_ig_mirna)):
        len_mir = min(len(sorted_mirna_seqs[i]), sorted_ig_mirna.shape[1])
        aligned_mirna_matrix[i, :len_mir] = sorted_ig_mirna[i, :len_mir]
    
    return aligned_matrix, aligned_m6a_cols, aligned_mirna_matrix

def build_m6a_origin(ig_mrna, ig_mirna, df, mirna_id , trasnscript_id):
    sorted_ig_mrna, sorted_mrna_seqs, sorted_m6a_pos, sorted_seed_start, sorted_seed_end, sorted_distance, *_ = build_aligned(
        ig_mrna, ig_mirna, df, mirna_id , trasnscript_id
        )

    max_left_size = np.max(sorted_distance)
    max_right_size = np.abs(np.min(sorted_distance))
    
    origin_col = max_left_size
    total_width = max_left_size + max_right_size
    
    aligned_matrix = np.full((sorted_ig_mrna.shpae[0], total_width), np.nan, dtyp=np.float32)

    for row_idx in range(len(sorted_ig_mrna)):
        start_col = max_left_size - sorted_seed_start[row_idx] 
        dist = sorted_distance[row_idx]
        m_pos = int(sorted_m6a_pos[i])
        s_start = int(sorted_seed_start[i])
        s_end = int(sorted_seed_end[i])
        
        if dist > 0:
            selected = sorted_ig_mrna[row_idx, m_pos : s_start]
            aligned_matrix[row_idx, origin_col - d : origin_col] = selected
            aligned_matrix[i, origin_col] = sorted_ig_mrna[i, s_start]
        
        elif dist < 0:
            d = abs(d)
            selected = sorted_ig_mrna[row_idx, s_end : m_pos + 1]
            aligned_matrix[row_idx, origin_col + 1: origin_col + 1 + d] = selected

        else:
            aligned_matrix[row_idx, origin_col] = sorted_ig_mrna[row_idx, m_pos]

        return aligned_matrix, origin_col
    
    #mirna
    aligned_mirna_matrix = torch.zeros_like(ig_mirna)

    for i in range(ig_mirna):
        len_mir = len(mirna_seq[i])
        aligned_mirna_matrix[i] = ig_mirna[i, 0:len_mir]

    return {
        "aligned_matrix": aligned_matrix,
        "aligned_mirna_matrix" : aligned_mirna_matrix,     
        "seed_origin_col": seed ,      
        "m6a_cols": aligned_m6a_cols,         
        "distances": sorted_dists,            # فواصل مرتب‌شده
        "y_labels": sorted_labels,            # برچسب محور عمودی (miRNA | Transcript)
        "sequences": sorted_seqs              # توالی‌های مرتب‌شده
    }








