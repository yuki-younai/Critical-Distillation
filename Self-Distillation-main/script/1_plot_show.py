#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone Plotting Script for Self-Distillation Analysis
"""

import argparse
import os
import logging
import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Plotting for Self-Distillation Analysis")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the analysis_stats.csv or full_results.json file")
    parser.add_argument("--output_dir", type=str, default="plots", help="Directory to save output plots")
    parser.add_argument("--prefix", type=str, default="analysis", help="Prefix for output files")
    return parser.parse_args()

def load_data(path):
    """
    Load data from CSV or JSON file and return as DataFrame.
    """
    if path.endswith('.csv'):
        return pd.read_csv(path)
    elif path.endswith('.json'):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Convert JSON structure to flat DataFrame for plotting
        records = []
        for i, sample in enumerate(data):
            turn = sample.get('turn', 0)
            metrics = sample.get('metrics', [])
            for m in metrics:
                # Add turn info to each metric record
                record = m.copy()
                record['turn'] = turn
                record['sample_id'] = i  # Add unique sample identifier
                # Remove extra fields if necessary, but keeping them is fine
                if 'token' in record:
                    del record['token'] # optional cleanup
                records.append(record)
        
        df = pd.DataFrame(records)
        return df
    else:
        raise ValueError("Unsupported file format. Please provide .csv or .json file.")

def plot_token_distribution(df, output_dir, prefix, colors):
    """
    Figure 1: Token-level Distribution (LogP & Entropy)
    """
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    
    # Filter for first 256 tokens to keep plot readable
    df_tok = df[df['token_idx'] <= 255].copy()
    
    if df_tok.empty:
        logger.warning("No token data available for distribution plot.")
        plt.close(fig1)
        return

    # Aggregation
    tok_stats = df_tok.groupby('token_idx').agg({
        'logp': ['mean', 'std', 'count'],
        'entropy': ['mean', 'std']
    }).reset_index()
    tok_stats.columns = ['token_idx', 'logp_mean', 'logp_std', 'count', 'ent_mean', 'ent_std']
    
    # Calculate CI (95%)
    # Fill NaNs with 0 for count to avoid division by zero
    tok_stats['count'] = tok_stats['count'].replace(0, 1)
    tok_stats['logp_ci'] = 1.96 * tok_stats['logp_std'] / np.sqrt(tok_stats['count'])
    tok_stats['ent_ci'] = 1.96 * tok_stats['ent_std'] / np.sqrt(tok_stats['count'])
    
    # Dual Axis
    ax1_twin = ax1.twinx()
    
    # Plot Scatter (LogP)
    if len(df_tok) > 10000:
        plot_data = df_tok.sample(10000, random_state=42)
    else:
        plot_data = df_tok
        
    sns.scatterplot(
        data=plot_data, 
        x='token_idx', 
        y='logp', 
        ax=ax1, 
        color=colors[0], 
        alpha=0.1, 
        s=10, 
        linewidth=0,
        label='LogP Samples'
    )
    
    # Plot Mean Lines with Shadow (CI)
    # LogP
    sns.lineplot(
        x=tok_stats['token_idx'], 
        y=tok_stats['logp_mean'], 
        ax=ax1, 
        color=colors[0], 
        linewidth=2.5, 
        label='Mean LogP'
    )
    ax1.fill_between(
        tok_stats['token_idx'], 
        tok_stats['logp_mean'] - tok_stats['logp_ci'], 
        tok_stats['logp_mean'] + tok_stats['logp_ci'], 
        color=colors[0], 
        alpha=0.2
    )
    
    # Entropy (Twin Axis)
    sns.lineplot(
        x=tok_stats['token_idx'], 
        y=tok_stats['ent_mean'], 
        ax=ax1_twin, 
        color=colors[3], 
        linewidth=2.5, 
        label='Mean Entropy'
    )
    ax1_twin.fill_between(
        tok_stats['token_idx'], 
        tok_stats['ent_mean'] - tok_stats['ent_ci'], 
        tok_stats['ent_mean'] + tok_stats['ent_ci'], 
        color=colors[3], 
        alpha=0.2
    )
    
    # Labels and Title
    ax1.set_xlabel("Token Position Index", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Log Probability", color=colors[0], fontsize=14, fontweight='bold')
    ax1_twin.set_ylabel("Entropy", color=colors[3], fontsize=14, fontweight='bold')
    
    ax1.tick_params(axis='y', labelcolor=colors[0])
    ax1_twin.tick_params(axis='y', labelcolor=colors[3])
    
    ax1.set_title(f"Token-level Dynamics: LogP & Entropy ({prefix})", fontsize=16, pad=20)
    
    # Legend
    custom_lines = [
        Line2D([0], [0], color=colors[0], lw=2.5, label='Mean LogP'),
        Line2D([0], [0], color=colors[3], lw=2.5, label='Mean Entropy'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[0], markersize=5, label='LogP Sample')
    ]
    ax1.legend(handles=custom_lines, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    if ax1_twin.get_legend(): ax1_twin.get_legend().remove()

    plt.tight_layout()
    f1_base = os.path.join(output_dir, f"{prefix}_token_dist")
    fig1.savefig(f"{f1_base}.png", dpi=300, bbox_inches='tight')
    fig1.savefig(f"{f1_base}.pdf", bbox_inches='tight')
    plt.close(fig1)

def plot_turn_trend(df, output_dir, prefix, colors):
    """
    Figure 2: Turn-level Mean Trend
    """
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    
    df_tok = df[df['token_idx'] <= 255].copy()
    
    # Check if we have KL data
    has_kl = 'kl_div' in df_tok.columns and not df_tok['kl_div'].isna().all()
    
    agg_dict = {
        'logp': 'mean',
        'entropy': 'mean',
    }
    if has_kl:
        agg_dict['kl_div'] = ['mean', 'std']
        
    turn_stats = df_tok.groupby('turn').agg(agg_dict).reset_index()
    
    if has_kl:
        turn_stats.columns = ['turn', 'logp_mean', 'ent_mean', 'kl_mean', 'kl_std']
    else:
        turn_stats.columns = ['turn', 'logp_mean', 'ent_mean']
        turn_stats['kl_mean'] = np.nan
        turn_stats['kl_std'] = np.nan
    
    ax2_twin = ax2.twinx()
    
    # Plot
    sns.lineplot(data=turn_stats, x='turn', y='logp_mean', ax=ax2, color=colors[0], marker='o', linewidth=2, label='LogP')
    sns.lineplot(data=turn_stats, x='turn', y='ent_mean', ax=ax2_twin, color=colors[3], marker='s', linewidth=2, label='Entropy')
    
    # Highlight KL Spikes if KL exists
    anomalies = pd.DataFrame()
    if has_kl:
        kl_mean_val = turn_stats['kl_mean'].mean()
        kl_std_val = turn_stats['kl_mean'].std()
        if not np.isnan(kl_std_val) and kl_std_val > 0:
            kl_threshold = kl_mean_val + 2 * kl_std_val
            anomalies = turn_stats[turn_stats['kl_mean'] > kl_threshold]
            
            for _, row in anomalies.iterrows():
                ax2.axvline(x=row['turn'], color='gray', linestyle='--', alpha=0.3)
                ax2.annotate('KL Spike', 
                             xy=(row['turn'], ax2.get_ylim()[0]), 
                             xytext=(row['turn'], ax2.get_ylim()[0] + (ax2.get_ylim()[1]-ax2.get_ylim()[0])*0.05),
                             arrowprops=dict(facecolor='black', shrink=0.05, alpha=0.5),
                             fontsize=9, rotation=90, ha='center')

    # Axes styling
    ax2.set_xlabel("Conversation Turn", fontsize=14, fontweight='bold')
    ax2.set_ylabel("Average Log Probability", color=colors[0], fontsize=14, fontweight='bold')
    ax2_twin.set_ylabel("Average Entropy", color=colors[3], fontsize=14, fontweight='bold')
    
    ax2.tick_params(axis='y', labelcolor=colors[0])
    ax2_twin.tick_params(axis='y', labelcolor=colors[3])
    
    ax2.set_title(f"Turn-level Evolution ({prefix})", fontsize=16, pad=20)
    
    # Combined Legend
    handles2 = [
        Line2D([0], [0], color=colors[0], marker='o', lw=2, label='Avg LogP'),
        Line2D([0], [0], color=colors[3], marker='s', lw=2, label='Avg Entropy')
    ]
    ax2.legend(handles=handles2, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    if ax2_twin.get_legend(): ax2_twin.get_legend().remove()

    plt.tight_layout()
    f2_base = os.path.join(output_dir, f"{prefix}_turn_trend")
    fig2.savefig(f"{f2_base}.png", dpi=300, bbox_inches='tight')
    fig2.savefig(f"{f2_base}.pdf", bbox_inches='tight')
    plt.close(fig2)
    return turn_stats, anomalies

def plot_kl_trend(turn_stats, anomalies, output_dir, prefix, colors):
    """
    Figure 3: KL Divergence Trend
    """
    if turn_stats['kl_mean'].isna().all():
        logger.warning("No KL data available for KL trend plot.")
        return

    fig3, ax3 = plt.subplots(figsize=(12, 8))
    
    x_turns = turn_stats['turn']
    y_kl = turn_stats['kl_mean']
    
    bars = ax3.bar(x_turns, y_kl, color=colors[2], alpha=0.5, label='KL Divergence', width=0.6)
    sns.lineplot(x=x_turns, y=y_kl, ax=ax3, color=colors[2], linewidth=2, alpha=0.8)
    
    # Highlight anomalies
    if not anomalies.empty:
        ax3.scatter(anomalies['turn'], anomalies['kl_mean'], color=colors[3], marker='*', s=150, zorder=5, label='Anomaly (> 2σ)')
    
    ax3.set_xlabel("Conversation Turn", fontsize=14, fontweight='bold')
    ax3.set_ylabel("KL Divergence (Teacher || Student)", fontsize=14, fontweight='bold')
    ax3.set_title(f"KL Divergence across Turns ({prefix})", fontsize=16, pad=20)
    
    ax3.legend(loc='upper right', frameon=True)
    
    plt.tight_layout()
    f3_base = os.path.join(output_dir, f"{prefix}_kl_trend")
    fig3.savefig(f"{f3_base}.png", dpi=300, bbox_inches='tight')
    fig3.savefig(f"{f3_base}.pdf", bbox_inches='tight')
    plt.close(fig3)

def plot_kl_distribution(turn_stats, output_dir, prefix, colors):
    """
    Figure 4: KL Distribution
    """
    data_kl = turn_stats['kl_mean'].dropna()
    
    if len(data_kl) <= 1:
        logger.warning("Not enough KL data for distribution plot.")
        return

    fig4, ax4 = plt.subplots(figsize=(12, 8))
    
    sns.histplot(data_kl, kde=True, ax=ax4, color=colors[4], stat='density', alpha=0.6, edgecolor=None)
    
    mu = data_kl.mean()
    sigma = data_kl.std()
    
    ax4.axvline(mu, color=colors[0], linestyle='--', linewidth=2, label=f'Mean: {mu:.3f}')
    if not np.isnan(sigma) and sigma > 0:
        ax4.axvline(mu + sigma, color=colors[1], linestyle=':', linewidth=2, label=f'+1σ: {mu+sigma:.3f}')
        ax4.axvline(mu + 2*sigma, color=colors[3], linestyle=':', linewidth=2, label=f'+2σ: {mu+2*sigma:.3f}')
    
    ax4.legend(loc='upper right', title="Statistics")
    
    ax4.set_xlabel("KL Divergence", fontsize=14, fontweight='bold')
    ax4.set_ylabel("Density", fontsize=14, fontweight='bold')
    ax4.set_title(f"Distribution of KL Divergence ({prefix})", fontsize=16, pad=20)

    plt.tight_layout()
    f4_base = os.path.join(output_dir, f"{prefix}_kl_dist")
    fig4.savefig(f"{f4_base}.png", dpi=300, bbox_inches='tight')
    fig4.savefig(f"{f4_base}.pdf", bbox_inches='tight')
    plt.close(fig4)

def plot_overall_kl_distribution(df, output_dir, prefix, colors):
    """
    Figure 5: Overall KL Distribution (Mean KL per sample)
    """
    # Group by sample_id to get mean KL per sample
    if 'sample_id' not in df.columns:
        # Fallback if sample_id missing (e.g. from CSV)
        # Try to use existing grouping logic or skip
        logger.warning("sample_id not found in DataFrame. Skipping overall KL distribution plot.")
        return

    # Filter tokens if needed, or use all tokens
    # Typically we calculate mean KL over all tokens in the response
    sample_stats = df.groupby('sample_id')['kl_div'].mean().dropna()
    
    if len(sample_stats) <= 1:
        logger.warning("Not enough sample KL data for distribution plot.")
        return

    fig5, ax5 = plt.subplots(figsize=(12, 8))
    
    sns.histplot(sample_stats, kde=True, ax=ax5, color=colors[5] if len(colors)>5 else colors[0], stat='density', alpha=0.6, edgecolor=None)
    
    mu = sample_stats.mean()
    sigma = sample_stats.std()
    
    ax5.axvline(mu, color=colors[0], linestyle='--', linewidth=2, label=f'Mean: {mu:.3f}')
    if not np.isnan(sigma) and sigma > 0:
        ax5.axvline(mu + sigma, color=colors[1], linestyle=':', linewidth=2, label=f'+1σ: {mu+sigma:.3f}')
        ax5.axvline(mu + 2*sigma, color=colors[3], linestyle=':', linewidth=2, label=f'+2σ: {mu+2*sigma:.3f}')
    
    ax5.legend(loc='upper right', title="Statistics")
    
    ax5.set_xlabel("Mean KL Divergence per Sample", fontsize=14, fontweight='bold')
    ax5.set_ylabel("Density", fontsize=14, fontweight='bold')
    ax5.set_title(f"Overall Distribution of Sample Mean KL ({prefix})", fontsize=16, pad=20)

    plt.tight_layout()
    f5_base = os.path.join(output_dir, f"{prefix}_overall_kl_dist")
    fig5.savefig(f"{f5_base}.png", dpi=300, bbox_inches='tight')
    fig5.savefig(f"{f5_base}.pdf", bbox_inches='tight')
    plt.close(fig5)

def plot_dual_kl_trend(df, output_dir, prefix, colors):
    """
    Figure 6: Dual KL Divergence Trend (Forward vs Reverse)
    """
    # Check if we have forward/reverse KL data
    cols = df.columns
    has_fwd = 'forward_kl' in cols
    has_rev = 'reverse_kl' in cols
    
    if not (has_fwd or has_rev):
        logger.warning("No forward/reverse KL data available. Skipping dual KL plot.")
        return

    # Aggregate by turn
    agg_dict = {}
    if has_fwd: agg_dict['forward_kl'] = 'mean'
    if has_rev: agg_dict['reverse_kl'] = 'mean'
    
    turn_stats = df.groupby('turn').agg(agg_dict).reset_index()
    
    fig6, ax6 = plt.subplots(figsize=(12, 8))
    
    if has_fwd:
        sns.lineplot(data=turn_stats, x='turn', y='forward_kl', ax=ax6, color=colors[2], marker='o', linewidth=2.5, label='Forward KL (P||Q)')
        
    if has_rev:
        sns.lineplot(data=turn_stats, x='turn', y='reverse_kl', ax=ax6, color=colors[4], marker='s', linewidth=2.5, linestyle='--', label='Reverse KL (Q||P)')
    
    ax6.set_xlabel("Conversation Turn", fontsize=14, fontweight='bold')
    ax6.set_ylabel("KL Divergence", fontsize=14, fontweight='bold')
    ax6.set_title(f"Forward vs Reverse KL Divergence ({prefix})", fontsize=16, pad=20)
    
    ax6.legend(loc='upper right', frameon=True)
    
    plt.tight_layout()
    f6_base = os.path.join(output_dir, f"{prefix}_dual_kl_trend")
    fig6.savefig(f"{f6_base}.png", dpi=300, bbox_inches='tight')
    fig6.savefig(f"{f6_base}.pdf", bbox_inches='tight')
    plt.close(fig6)

def plot_dual_kl_distribution(df, output_dir, prefix, colors):
    """
    Figure 7: Dual KL Distribution (Forward vs Reverse)
    """
    if 'sample_id' not in df.columns:
        return

    cols = df.columns
    has_fwd = 'forward_kl' in cols
    has_rev = 'reverse_kl' in cols
    
    if not (has_fwd or has_rev):
        return

    # Group by sample
    agg_dict = {}
    if has_fwd: agg_dict['forward_kl'] = 'mean'
    if has_rev: agg_dict['reverse_kl'] = 'mean'
    
    sample_stats = df.groupby('sample_id').agg(agg_dict).dropna()
    
    if len(sample_stats) <= 1:
        return

    fig7, ax7 = plt.subplots(figsize=(12, 8))
    
    if has_fwd:
        sns.kdeplot(sample_stats['forward_kl'], ax=ax7, color=colors[2], fill=True, alpha=0.3, linewidth=2, label='Forward KL (P||Q)')
        ax7.axvline(sample_stats['forward_kl'].mean(), color=colors[2], linestyle='--', alpha=0.8)
        
    if has_rev:
        sns.kdeplot(sample_stats['reverse_kl'], ax=ax7, color=colors[4], fill=True, alpha=0.3, linewidth=2, linestyle='--', label='Reverse KL (Q||P)')
        ax7.axvline(sample_stats['reverse_kl'].mean(), color=colors[4], linestyle=':', alpha=0.8)
    
    ax7.set_xlabel("Mean KL Divergence per Sample", fontsize=14, fontweight='bold')
    ax7.set_ylabel("Density", fontsize=14, fontweight='bold')
    ax7.set_title(f"Distribution of Forward vs Reverse KL ({prefix})", fontsize=16, pad=20)
    
    ax7.legend(loc='upper right')

    plt.tight_layout()
    f7_base = os.path.join(output_dir, f"{prefix}_dual_kl_dist")
    fig7.savefig(f"{f7_base}.png", dpi=300, bbox_inches='tight')
    fig7.savefig(f"{f7_base}.pdf", bbox_inches='tight')
    plt.close(fig7)

def plot_sft_filter_figures(df, output_dir, prefix, colors):
    """
    Generate plots for SFT filter analysis (sample-level metrics).
    """
    logger.info("Generating SFT Filter Analysis plots...")
    
    # 1. Distribution of LogP (Prompt vs Teacher) for Response
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    if 'response_mean_logp_prompt' in df.columns:
        sns.kdeplot(df['response_mean_logp_prompt'], ax=ax1, color=colors[0], label='Response LogP (Prompt)', fill=True, alpha=0.3)
    if 'response_mean_logp_teacher' in df.columns:
        sns.kdeplot(df['response_mean_logp_teacher'], ax=ax1, color=colors[1], label='Response LogP (Teacher)', fill=True, alpha=0.3)
    ax1.set_title(f"Distribution of Response Log Probabilities ({prefix})")
    ax1.set_xlabel("Mean Log Probability")
    ax1.legend()
    fig1.savefig(os.path.join(output_dir, f"{prefix}_response_logp_dist.png"))
    plt.close(fig1)

    # 2. Distribution of LogP (Prompt vs Teacher) for Golden
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    if 'golden_mean_logp_prompt' in df.columns:
        sns.kdeplot(df['golden_mean_logp_prompt'], ax=ax2, color=colors[2], label='Golden LogP (Prompt)', fill=True, alpha=0.3)
    if 'golden_mean_logp_teacher' in df.columns:
        sns.kdeplot(df['golden_mean_logp_teacher'], ax=ax2, color=colors[3], label='Golden LogP (Teacher)', fill=True, alpha=0.3)
    ax2.set_title(f"Distribution of Golden Action Log Probabilities ({prefix})")
    ax2.set_xlabel("Mean Log Probability")
    ax2.legend()
    fig2.savefig(os.path.join(output_dir, f"{prefix}_golden_logp_dist.png"))
    plt.close(fig2)

    # 3. Scatter: Prompt LogP vs Teacher LogP (Response)
    if 'response_mean_logp_prompt' in df.columns and 'response_mean_logp_teacher' in df.columns:
        fig3, ax3 = plt.subplots(figsize=(8, 8))
        sns.scatterplot(data=df, x='response_mean_logp_prompt', y='response_mean_logp_teacher', ax=ax3, alpha=0.5, color=colors[4])
        # Add y=x line
        lims = [
            np.min([ax3.get_xlim(), ax3.get_ylim()]),  # min of both axes
            np.max([ax3.get_xlim(), ax3.get_ylim()]),  # max of both axes
        ]
        ax3.plot(lims, lims, 'k--', alpha=0.75, zorder=0)
        ax3.set_title(f"Response LogP: Prompt vs Teacher ({prefix})")
        fig3.savefig(os.path.join(output_dir, f"{prefix}_response_logp_scatter.png"))
        plt.close(fig3)

    # 4. Distribution of Differences
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    if 'diff_response_prob' in df.columns:
        sns.histplot(df['diff_response_prob'], ax=ax4, color=colors[5], kde=True, label='Diff Response Prob (Prompt - Teacher)')
    if 'diff_golden_prob' in df.columns:
        sns.histplot(df['diff_golden_prob'], ax=ax4, color=colors[6], kde=True, label='Diff Golden Prob (Prompt - Teacher)', alpha=0.5)
    ax4.set_title(f"Distribution of Probability Differences ({prefix})")
    ax4.legend()
    fig4.savefig(os.path.join(output_dir, f"{prefix}_prob_diff_dist.png"))
    plt.close(fig4)

def plot_all_figures(df, output_dir, prefix):
    """
    Orchestrate the plotting of all figures.
    """
    if df.empty:
        logger.warning("DataFrame is empty. Skipping plotting.")
        return

    # Create output dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style and context for publication-quality plots
    sns.set_theme(style="whitegrid", context="talk")
    # Use a colorblind-friendly palette
    colors = sns.color_palette("deep")
    
    # Set font settings
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # Check data format and plot accordingly
    if 'token_idx' in df.columns:
        # Token-level analysis
        plot_token_distribution(df, output_dir, prefix, colors)
        turn_stats, anomalies = plot_turn_trend(df, output_dir, prefix, colors)
        plot_kl_trend(turn_stats, anomalies, output_dir, prefix, colors)
        plot_kl_distribution(turn_stats, output_dir, prefix, colors)
        plot_overall_kl_distribution(df, output_dir, prefix, colors)
        plot_dual_kl_trend(df, output_dir, prefix, colors)
        plot_dual_kl_distribution(df, output_dir, prefix, colors)
    elif 'response_mean_logp_prompt' in df.columns:
        # SFT LogP Filter data (sample-level)
        plot_sft_filter_figures(df, output_dir, prefix, colors)
    else:
        logger.warning("Unknown DataFrame format. Skipping plotting.")
    
    logger.info(f"Plots saved to {output_dir}")

def main():
    args = parse_args()
    
    if not os.path.exists(args.data_path):
        logger.error(f"Data file not found: {args.data_path}")
        return

    logger.info(f"Loading data from {args.data_path}...")
    try:
        df = load_data(args.data_path)
        plot_all_figures(df, args.output_dir, args.prefix)
    except Exception as e:
        logger.error(f"Failed to process data: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
