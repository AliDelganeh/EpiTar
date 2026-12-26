import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import penguin
from scipy.stats import wilcoxon

def plot_heatmap(ax, type, input_matrix, cmap, max_val, min_val, title, x_label,
                    y_label, seed_origin=None, m6a_position=None, cbar_label=""):
    """
    plot heatmap for attribution score of miRNA and mRNA, with m6A site and without m6A site and Delta heatmap 
    for difference between with m6A and without m6A

    Args:
        ax: matplotlib axis object
        type: str, "mrna" or "mirna"
        input_matrix: 2D numpy array, attribution score matrix
        cmap: str, colormap name "viridis" or "RdBu_r"
        max_val: float, maximum value for color scale
        min_val: float, minimum value for color scale
        title: str, title of the heatmap
        x_label: str, label for x-axis
        y_label: str, label for y-axis
        seed_origin: int, position of seed start (only for mRNA)
        m6a_position: np.array, positions of m6A sites (optional)
        cbar_label: str, label for colorbar
    """
    sns.heatmap(
        input_matrix, cmap=cmap, vmin=min_val, vmax=max_val, ax=ax,
        cbar_kws={"label":cbar_label, "shrink":0.8}
            )

    n_row, n_col = input_matrix.shape

    if y_label is not None:
        step = max(1, n_row // 10)
        tick_idx = np.arange(0, n_row, step)
        ax.set_yticks(tick_idx + 0.5)
        ax.set_ylabels([y_label[i] for i in tick_idx], fontsize=9, rotation=0)
    
    if type == "mrna" and seed_origin is not None:
        ax.axvline(x=seed_origin + 0.5, color="cyan", linestyle="--", linewidth=1.3, label="Seed Start (0)")
        cols = np.arange(0, n_col, 5)
        ax.set_xticks(cols + 0.5)
        ax.set_xticklabels([str(c- seed_origin) for c in cols], fontsize=9, rotation=0)
    else:
        cols = np.arange(0, n_col, 3)
        ax.set_xticks(cols + 0.5)
        ax.set_xticklabels([str(c + 1)for c in cols], fontsize=9, rotation=False)
        ax.vspan(1, )
    if m6a_position is not None:
        dot_color = "red" if cmap == "viridis" else "black"
        ax.scatter(m6a_position + 0.5, np.arange(n_row + 0.5), color = dot_color, s=4, alpha=0.75, label="m6A site")


    ax.set_title(title, fontsize=13, fontweight="bold")
    # ax.set_xlabel("x_label", fontsize=11)
    # ax.set_ylabel("y_label", fontsize=11)


def plot_fig1(ig_mrna_with, ig_mrna_without, ig_mirna_with, ig_mirna_without,
              seed_origin_col, m6a_sites, y_label, save_path
              ):

    """
    """

    delta_mrna = ig_mrna_with - ig_mrna_without
    delta_mirna = ig_mirna_with - ig_mirna_without

    vmax_mrna = float(np.nanpercentile(ig_mrna_with, 98))
    vmax_mirna = float(np.nanpercentile(ig_mirna_with, 98))
    v_max = max(vmax_mrna, vmax_mirna)

    vmin_mrna = float(np.nanpercentile(ig_mrna_with, 2))
    vmin_mirna = float(np.nanpercentile(ig_mirna_with, 2))
    v_min = min(vmin_mirna, vmin_mrna)

    max_diff_mrna = float(np.nanpercentile(np.abs(delta_mrna), 98))
    max_diff_mirna = float(np.nanpercentile(np.abs(delta_mirna), 98))
    max_diff = max(max_diff_mirna, max_diff_mrna)

    
    #calcute statistic between without m6A AND with m6A 
    mrna_mean_with = np.nanmean(ig_mrna_with, axis=1)
    mrna_mean_without = np.nanmean(ig_mrna_without, axis=1)
    diff_per_pair_mrna = mrna_mean_with - mrna_mean_without
    mirna_mean_with = np.nanmean(ig_mirna_with, axis=1)
    mirna_mean_without = np.nanmean(ig_mirna_without, axis=1)
    diff_per_pair_mirna = mirna_mean_with - mirna_mean_without

    cles = np

    fig, axes = plt.subplots(3, 2, figsize = (15, 16), dpi=300,
                             gridspec_kw={})

    # with m6A
    plot_heatmap(ax=axes[0, 0], type="mrna", input_matrix=ig_mrna_with, cmap="viridis",max_val=v_max, min_val=v_min,
                title="A1) Target site, with m6A",  x_label="target site position(3' -> 5')", y_label=y_label,
                seed_origin=seed_origin_col, m6a_position=m6a_sites, cbar_label="IG Score")

    axes[0, 0].set_ylabel("miRNA | Ensembl Target ID", fontsize=10)
    axes[0, 0].legend(loc="lower left", fontsize=8.5, frameon=True)
    
    plot_heatmap(ax=axes[0, 1], type="mirna", input_matrix=ig_mirna_with, cmap="viridis",max_val=v_max, min_val=v_min,
                title="A2) paired miRNA, with m6A", x_label="miRNA position(5' -> 3')", y_label=y_label,
                seed_origin=seed_origin_col, m6a_position=m6a_sites, cbar_label="IG Score")

    #without m6a
    plot_heatmap(ax=axes[1, 0], type="mrna", input_matrix=ig_mrna_without, cmap="viridis",max_val=v_max, min_val=v_min,
                title="B1) Target site, without m6A",  x_label="target site position(3' -> 5')", y_label=y_label,
                seed_origin=seed_origin_col, m6a_position=m6a_sites, cbar_label="IG Score")

    axes[1, 0].set_ylabel("miRNA | Ensembl Target ID", fontsize=10)
    
    plot_heatmap(ax=axes[1, 1], type="mirna", input_matrix=ig_mirna_without, cmap="viridis",max_val=v_max, min_val=v_min,
                title="B2) paired miRNA, without m6A", x_label="miRNA position(5' -> 3')", y_label=y_label,
                seed_origin=seed_origin_col, m6a_position=m6a_sites, cbar_label="IG Score")

    #DELTA = With - Without
    plot_heatmap(ax=axes[2, 0], type="mrna", input_matrix=delta_mrna, cmap="RdBu_r", max_val=max_diff, min_val= -max_diff,
                title=f"c1) Target site delta IG | Wilcoxon p = {p_val_global:.2e}, CLES = {cles_global:.2f}", 
                x_label="target site position(3' -> 5')", y_label=y_label,
                seed_origin=seed_origin_col, m6a_position=m6a_sites, cbar_label="IG Score")

    axes[1, 0].set_ylabel("miRNA | Ensembl Target ID", fontsize=10)
    
    plot_heatmap(ax=axes[2, 1], type="mirna", input_matrix=delta_mirna, cmap="RdBu_r", max_val=max_diff, min_val=-max_diff,
                title= f"C2) Paired miRNA delta IG | Wilcoxon p = {p_val_global:.2e}, CLES = {cles_global:.2f}"
                x_label="miRNA position(5' -> 3')", y_label=y_label,
                seed_origin=seed_origin_col, m6a_position=m6a_sites, cbar_label="IG Score")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()






def plot_target_region(aligned_with_mrna, aligned_without_mrna,
    seed_origin_col, distances, len_seed, save_path):

    
    aligned_delta_mrna = aligned_with_mrna - aligned_without_mrna
    abs_dist = np.abs(distances)
    
    total_width = aligned_with_mrna.shape[1]
    rel_positions = np.arange(total_width) - seed_origin_col


    groups = [
            ("Proximal", (abs_dist >= 0) & (abs_dist <= 5), "#d62728"),
            ("Intermediate", (abs_dist >= 6) & (abs_dist <= 15), "#ff7f0e"),
            ("Distal", (abs_dist > 15), "#2ca02c"),
        ]

    fig, ax = plt.subplots(
        2, 3,
        figsize = (),
        gridspec_kw={"width_rations: , wspace:"}
    )

    panel_titles = ["0-5 nt", "6-15 nt", "> 15 nt"]

    for idx , (label, mask) in enumerate(groups): 
        with_m6a = aligned_with_mrna[mask]
        without_m6a = aligned_without_mrna[mask]
        ax = ax[0][idx]

        #get number for each position 
        with_score = np.nanmean(with_m6a, axis=0)
        without_score = np.nanmean(without_m6a, axis=0)

        n_with = np.sum(~np.isnan(with_m6a))
        n_without = np.sum(~np.isnan(without_m6a))
        sem_with = np.nanstd(with_m6a,axis=0) /np.sqrt (n_with)
        sem_without = np.nanstd(without_m6a, axis=0) / np.sqrt(n_without)

        x_axis = np.arange(with_score.shape[0])
        x_label = [x - seed_origin_col for x in x_axis]
        
        ax.plot(x_axis , with_score , line_type = "_" , line_width=2.0, color="navy", label=f"with m6A in {label} region")
        ax.fill_between(x_axis, with_score - 1.96 * sem_with, with_score + 1.96 * sem_with, color="navy", alpha=0.15)
        
        ax.plot(x_axis , without_score , line_type = "_" , line_width=2.0, color="red", label=f"without_m6A")
        ax.fill_between(x_axis, without_score - 1.96 * sem_without, with_score + 1.96 * sem_without, color="red", alpha=0.15)
        ax.set_title(f"{panel_titles[idx]} distance from seed" , fontsize=12)

        ax.axvspan(0, len_seed, color ="gray", alpha=0.12, label="seed region")
        ax.axvline(0, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
        
        if idx == 0:
            ax.set_ylabel("Mean IG attribution", fontsize=11)
            ax.legend(loc="upper  left", fontsize=9)
        ax.grid(True, alpha=0.5)

        ax.set_ylabel(f"mean IG attribution", fontsize=9)
        ax.legend(loc="upper_left")

        y_max_raw = np.maximum(np.nanmax(with_m6a), np.nanmax(without_m6a))
        
        for idx in range(3):
            ax[idx].set_ylim(bottom=None, top=y_max_raw * 1.12)


    #plot diffrence
    sem =
    seed_cols = (x_axis >= 0) & (x_axis <= 7) 
    for idx , (label, mask) in enumerate(groups): 
        ax = ax[1][idx]
        delta_m6a = aligned_delta_mrna[mask]
        
        n_d = np.sum(~np.isnan(delta_m6a), axis= 0)
        
        delta_score = np.nanmean(delta_m6a, axis=0)
        sem_d = np.nanstd(delta_score, axis=0) / np.sqrt(n_d)
        ax.plot(x_axis, delta_score, color="", linewidth=2.0, label=label)
        ax.fill_between(x_axis, delta_score - 1.96 * sem_d, delta_score + 1.96 * sem_d, color=delta_color, alpha=0.15)

        ax.set_title("panel_titles[idx] distance from seed" , fontsize=12)

        ax.axvspan(1, len_seed, color = "red", alpha=0.12, label="seed region")
        ax.set_xlabel()
        ax.set_ylabel(f"mean IG attribution", fontsize=9)
        ax.legend(loc="upper_left")

        y_max_raw = max(np.nanmax(with_m6a), np.nanmax(without_m6a))
        
        for idx in range(3):
            ax[idx].set_ylim(bottom=None, top=y_max_raw * 1.12)

        # درج p-value مقایسه Proximal با Distal در گوشه پنل D
            if "Proximal " in seed_region_vals and "Distal (> 12 nt)" in seed_region_vals:
                g1 = seed_region_vals["Proximal (0–5 nt)"]
                g3 = seed_region_vals["Distal (> 12 nt)"]
                _, p_val = mannwhitneyu(g1[~np.isnan(g1)], g3[~np.isnan(g3)], alternative="greater")
                ax_d.text(
                    0.04, 0.94,
                    f"Proximal vs. Distal:\n$p$ = {p_val:.2e}",
                    transform=ax_d.transAx, fontsize=9, verticalalignment="top",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9)
                )

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.show()


            rom statsmodels.stats.multitest import multipletests
import numpy as np

# فرض: raw_pvals لیستی از p-value های محاسبه‌شده برای نواحی یا گروه‌هاست
reject, pvals_bonf, _, _ = multipletests(raw_pvals, alpha=0.05, method="bonferroni")
_, pvals_fdr, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")

# تبدیل به -log10(p_adj) در صورت نیاز برای رسم ماتریس
neg_log10_p = -np.log10(np.clip(pvals_bonf, 1e-300, 1.0))



def compute_region_vectorized(
    ig_mrna_with, ig_mrna_without,
    m6a_positions,seed_starts, seed_ends
    ):

    n_sample, seq_len = ig_mrna_with.shape
    
    cols = np.arange(seq_len)[None, :] #(1,40)
    s_start = seed_starts[:, None] 
    s_end = seed_ends[:, None]
    m_pos = m6a_positions[:, None]

    mask_seed = (cols >= s_start) & (cols < s_end)
    mask_m6a = (cols >= (m_pos - 2)) & (cols <= (m_pos + 2))
    mask_supp = (cols >= (s_start - 4)) & (cols <= (s_start - 10))
    mask_flank = ~(mask_seed | mask_m6a | mask_supp)
    
    regions = [
            ("Canonical Seed Region", mask_seed),
            ("m6A Local Window", mask_m6a),
            ("3'-Supplementary Region", mask_supp),
            ("Flanking Context (Control)", mask_flank),
        ]

    row=[]
    raw_pvals = []
    for name, mask in regions:
        arr_with = np.nanmean(np.where(mask, ig_mrna_with, np.nan), axis=1)
        arr_without = np.nanmean(np.where(mask, ig_mrna_without, np.nan), axis=1)
        diffrence = arr_with - arr_without
    
        _ , p_raw = wilcoxon(arr_with, arr_without, alternative="two-sided")
        raw_pvals.append(p_raw)
        cles = float((np.sum(diffrence > 0) + 0.5 * np.sum(diffrence == 0)) / n_sample)


    

    