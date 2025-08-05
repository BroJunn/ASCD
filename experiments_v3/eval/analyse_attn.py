import os
import torch
from matplotlib import pyplot as plt
import numpy as np
from tqdm import tqdm

colors = ['#999999', '#82B0D2', '#FFBE7A', '#BEB8DC']
markers = ['o', '^', 's', 'D']
alias = ['sys', 'vis', 'text', 'output']

def plot_attn_along_generation(attns, save_name='temp_vis.png'):
    plt.figure(figsize=(10, 6))

    generated_token_num, elem_num = attns.shape
    for i in range(elem_num):
        plt.plot(attns[:, i],
                marker=markers[i],
                markersize=3,
                color=colors[i],
                label=f"{alias[i]}",
                linestyle='-',
                alpha=0.7,
                linewidth=1.5)
    plt.title("Attention Distribution along Generation", fontsize=16)
    plt.xlabel("Token Index", fontsize=14)
    plt.ylabel("Attention Ratio", fontsize=14)
    plt.legend(loc="best", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_name, format='pdf', dpi=500)
    plt.close()

def topk_mask(mat_2d, k):
    flat_indices = torch.topk(mat_2d.view(-1), k).indices
    rows, cols = flat_indices // mat_2d.size(1), flat_indices % mat_2d.size(1)
    mask = torch.zeros_like(mat_2d, dtype=torch.float32)
    mask[rows, cols] = 1
    return mask

def topk_min_mask(mat_2d, k):
    flat_indices = torch.topk(mat_2d.view(-1), k, largest=False).indices
    rows, cols = flat_indices // mat_2d.size(1), flat_indices % mat_2d.size(1)
    mask = torch.zeros_like(mat_2d, dtype=torch.float32)
    mask[rows, cols] = 1
    return mask

def plot_attn_of_layers_heads(heatmap, save_name='temp_vis'):
    plt.figure(figsize=(8, 8))
    im = plt.imshow(heatmap, cmap='inferno_r', aspect='auto', origin='lower', interpolation='nearest')

    plt.tight_layout()
    plt.xticks([])
    plt.yticks([])
    plt.xlabel('')
    plt.ylabel('')
    plt.savefig(save_name+'.svg', format='svg', dpi=1000)
    plt.close()

def main(attn_data_dir, topk_accum, pt2save, vis2save):
    file_names = os.listdir(attn_data_dir)
    data_temp = torch.load(os.path.join(attn_data_dir, file_names[0]), map_location=torch.device('cpu'))
    mask_sum = torch.zeros(data_temp['attn'].shape[1], data_temp['attn'].shape[2])

    for _, file_name in tqdm(enumerate(file_names)):
        data = torch.load(os.path.join(attn_data_dir, file_name), map_location=torch.device('cpu'))
        mat_2d = (data['attn'][:, :, :, 2:].sum(dim=3)/data['attn'][:, :, :, 1]).mean(dim=0)
        mask = topk_mask(mat_2d, topk_accum)
        mask_sum += mask

    torch.save(mask_sum, pt2save)
    print(f"hallucination-heads-score-map has been saved to {pt2save}!")
    if vis2save is not None and vis2save != "":
        plot_attn_of_layers_heads(mask_sum.numpy(), save_name=vis2save)
        print(f"visualization of top {topk_accum} heads has been saved to {vis2save}!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn_data_dir", type=str, default="/leonardo_scratch/large/userexternal/ywang005/llava_logs/max_new_tokens_64-seed_42")
    parser.add_argument("--topk_accum", type=int, default=64)
    parser.add_argument("--pt2save", type=str, default="hallucination-heads-score-map-temp.pt")
    parser.add_argument("--vis2save", type=str, default="")
    args = parser.parse_args()
    main(args.attn_data_dir, args.topk_accum, args.pt2save, args.vis2save)