#!/usr/bin/env python3
"""
MetaGenomics: Shotgun Metagenomics & 16S rRNA Analysis Engine
Pure NumPy/SciPy/scikit-learn — no QIIME2, no mothur, no HUMAnN3.
"""
import os, json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

# ── Taxon Database ────────────────────────────────────────────────────────────
TAXON_DATABASE = {
    "Faecalibacterium_prausnitzii": {"phylum": "Firmicutes", "class": "Clostridia",
        "family": "Oscillospiraceae", "guild": "butyrate_producer", "avg_healthy": 0.05,
        "associations": ["IBD_depleted", "anti_inflammatory"]},
    "Lachnospiraceae_NK4A136_group": {"phylum": "Firmicutes", "class": "Clostridia",
        "family": "Lachnospiraceae", "guild": "butyrate_producer", "avg_healthy": 0.04,
        "associations": ["healthy_gut"]},
    "Blautia_obeum": {"phylum": "Firmicutes", "class": "Clostridia",
        "family": "Lachnospiraceae", "guild": "acetogen", "avg_healthy": 0.03,
        "associations": []},
    "Ruminococcus_gnavus": {"phylum": "Firmicutes", "class": "Clostridia",
        "family": "Lachnospiraceae", "guild": "mucin_degrader", "avg_healthy": 0.015,
        "associations": ["IBD_enriched", "Crohns"]},
    "Eubacterium_rectale": {"phylum": "Firmicutes", "class": "Clostridia",
        "family": "Lachnospiraceae", "guild": "butyrate_producer", "avg_healthy": 0.04,
        "associations": ["healthy_gut"]},
    "Coprococcus_eutactus": {"phylum": "Firmicutes", "class": "Clostridia",
        "family": "Lachnospiraceae", "guild": "butyrate_producer", "avg_healthy": 0.02,
        "associations": []},
    "Lactobacillus_acidophilus": {"phylum": "Firmicutes", "class": "Bacilli",
        "family": "Lactobacillaceae", "guild": "lactic_acid_producer", "avg_healthy": 0.005,
        "associations": ["probiotic"]},
    "Bifidobacterium_longum": {"phylum": "Actinobacteria", "class": "Actinomycetia",
        "family": "Bifidobacteriaceae", "guild": "lactic_acid_producer", "avg_healthy": 0.02,
        "associations": ["infant_gut", "probiotic"]},
    "Bacteroides_uniformis": {"phylum": "Bacteroidetes", "class": "Bacteroidia",
        "family": "Bacteroidaceae", "guild": "polysaccharide_degrader", "avg_healthy": 0.04,
        "associations": []},
    "Bacteroides_thetaiotaomicron": {"phylum": "Bacteroidetes", "class": "Bacteroidia",
        "family": "Bacteroidaceae", "guild": "polysaccharide_degrader", "avg_healthy": 0.04,
        "associations": ["gut_symbiont"]},
    "Bacteroides_fragilis": {"phylum": "Bacteroidetes", "class": "Bacteroidia",
        "family": "Bacteroidaceae", "guild": "polysaccharide_degrader", "avg_healthy": 0.015,
        "associations": ["opportunistic_pathogen"]},
    "Prevotella_copri": {"phylum": "Bacteroidetes", "class": "Bacteroidia",
        "family": "Prevotellaceae", "guild": "polysaccharide_degrader", "avg_healthy": 0.01,
        "associations": ["RA_enriched", "high_fiber_diet"]},
    "Alistipes_putredinis": {"phylum": "Bacteroidetes", "class": "Bacteroidia",
        "family": "Rikenellaceae", "guild": "polysaccharide_degrader", "avg_healthy": 0.02,
        "associations": []},
    "Escherichia_coli": {"phylum": "Proteobacteria", "class": "Gammaproteobacteria",
        "family": "Enterobacteriaceae", "guild": "facultative_anaerobe", "avg_healthy": 0.002,
        "associations": ["dysbiosis_marker", "ARG_carrier"]},
    "Akkermansia_muciniphila": {"phylum": "Verrucomicrobia", "class": "Verrucomicrobiae",
        "family": "Akkermansiaceae", "guild": "mucin_degrader", "avg_healthy": 0.025,
        "associations": ["metabolic_health", "anti_obesity"]},
    "Methanobrevibacter_smithii": {"phylum": "Euryarchaeota", "class": "Methanobacteria",
        "family": "Methanobacteriaceae", "guild": "methanogen", "avg_healthy": 0.008,
        "associations": ["hydrogen_sink", "obesity_associated"]},
}

COG_CATEGORIES = {
    "J": "Translation", "A": "RNA processing", "K": "Transcription",
    "L": "Replication", "B": "Chromatin", "D": "Cell cycle",
    "Y": "Nuclear structure", "V": "Defense mechanisms",
    "T": "Signal transduction", "M": "Membrane biogenesis",
    "N": "Cell motility", "Z": "Cytoskeleton", "W": "Extracellular structures",
    "U": "Intracellular trafficking", "O": "Posttranslational modification",
    "X": "Mobilome", "C": "Energy production", "G": "Carbohydrate metabolism",
    "E": "Amino acid metabolism", "F": "Nucleotide metabolism",
    "H": "Coenzyme metabolism", "I": "Lipid metabolism",
    "P": "Inorganic ion metabolism", "Q": "Secondary metabolites", "S": "Function unknown",
}

ARG_CLASSES = {
    "bla_CTX-M": "Beta-lactam (ESBL)", "bla_TEM": "Beta-lactam",
    "bla_SHV": "Beta-lactam", "bla_OXA": "Beta-lactam (carbapenemase)",
    "bla_KPC": "Carbapenem", "bla_NDM": "Carbapenem (MBL)",
    "mcr-1": "Colistin", "vanA": "Vancomycin", "vanB": "Vancomycin",
    "tetM": "Tetracycline", "tetO": "Tetracycline",
    "ermB": "Macrolide (MLSB)", "ermC": "Macrolide", "mefA": "Macrolide (efflux)",
    "sul1": "Sulfonamide", "sul2": "Sulfonamide",
    "aac(6')-Ib": "Aminoglycoside", "aadA": "Aminoglycoside",
    "qnrA": "Fluoroquinolone", "catA": "Chloramphenicol",
}

PHYLUM_COLORS = {
    "Firmicutes": "#e74c3c", "Bacteroidetes": "#3498db",
    "Proteobacteria": "#f39c12", "Actinobacteria": "#2ecc71",
    "Verrucomicrobia": "#9b59b6", "Euryarchaeota": "#1abc9c", "Other": "#95a5a6"
}

# ── Data Classes ───────────────────────────────────────────────────────────────
@dataclass
class MetaGenomicSample:
    sample_id: str
    taxon_counts: dict
    metadata: dict = field(default_factory=dict)
    functional_counts: dict = field(default_factory=dict)
    arg_counts: dict = field(default_factory=dict)

    @property
    def total_reads(self): return sum(self.taxon_counts.values())
    @property
    def relative_abundance(self):
        total = max(self.total_reads, 1)
        return {t: c / total for t, c in self.taxon_counts.items()}

# ── Data Generation ───────────────────────────────────────────────────────────
def generate_synthetic_cohort(n_samples=30, n_taxa=80, n_case=15,
                               condition="IBD", rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    CONDITION_PROFILES = {
        "IBD": {"depleted_taxa": ["Faecalibacterium_prausnitzii","Eubacterium_rectale",
                    "Lachnospiraceae_NK4A136_group","Akkermansia_muciniphila"],
                "enriched_taxa": ["Ruminococcus_gnavus","Escherichia_coli","Bacteroides_fragilis"]},
        "CRC": {"depleted_taxa": ["Faecalibacterium_prausnitzii","Coprococcus_eutactus",
                    "Bifidobacterium_longum"],
                "enriched_taxa": ["Bacteroides_fragilis","Escherichia_coli","Ruminococcus_gnavus"]},
        "obesity": {"depleted_taxa": ["Akkermansia_muciniphila","Faecalibacterium_prausnitzii",
                    "Bacteroides_uniformis"],
                "enriched_taxa": ["Methanobrevibacter_smithii","Lachnospiraceae_NK4A136_group"]},
        "T2D": {"depleted_taxa": ["Akkermansia_muciniphila","Lactobacillus_acidophilus",
                    "Coprococcus_eutactus"],
                "enriched_taxa": ["Bacteroides_fragilis","Escherichia_coli"]},
    }
    profile = CONDITION_PROFILES.get(condition, CONDITION_PROFILES["IBD"])
    db_taxa = list(TAXON_DATABASE.keys())
    extra_taxa = [f"OTU_{i:04d}" for i in range(n_taxa - len(db_taxa))]
    all_taxa = (db_taxa + extra_taxa)[:n_taxa]
    base_log_mean = np.zeros(n_taxa)
    for i, t in enumerate(all_taxa):
        if t in TAXON_DATABASE:
            base_log_mean[i] = np.log(max(TAXON_DATABASE[t]["avg_healthy"] * 10000, 1))
        else:
            base_log_mean[i] = rng.uniform(0, 4)
    samples = []
    for s in range(n_samples):
        is_case = s < n_case
        group = "case" if is_case else "control"
        log_mean = base_log_mean + rng.normal(0, 0.5, n_taxa)
        for t in profile["depleted_taxa"]:
            if t in all_taxa:
                idx = all_taxa.index(t)
                if is_case: log_mean[idx] -= rng.uniform(1.0, 2.5)
        for t in profile["enriched_taxa"]:
            if t in all_taxa:
                idx = all_taxa.index(t)
                if is_case: log_mean[idx] += rng.uniform(1.0, 2.5)
        means = np.exp(np.clip(log_mean, -2, 10))
        total_target = int(rng.integers(50000, 200000))
        means = means / means.sum() * total_target
        nb_r = 10.0
        nb_p = nb_r / (nb_r + means)
        nb_p = np.clip(nb_p, 0.001, 0.999)
        counts = rng.negative_binomial(nb_r, nb_p)
        taxon_counts = {t: int(c) for t, c in zip(all_taxa, counts) if c > 0}
        cog_counts = {cat: int(rng.integers(100, 5000)) for cat in COG_CATEGORIES}
        if is_case:
            for cat in ["V", "X"]:
                cog_counts[cat] = int(cog_counts[cat] * 1.5)
        n_args = rng.integers(0, 5 if is_case else 2)
        arg_counts = {arg: int(rng.integers(10, 500))
                      for arg in rng.choice(list(ARG_CLASSES.keys()), size=int(n_args), replace=False)}
        samples.append(MetaGenomicSample(
            sample_id=f"sample_{s+1:03d}_{group}",
            taxon_counts=taxon_counts,
            metadata={"group": group, "condition": condition if is_case else "healthy",
                       "age": int(rng.integers(25, 75)),
                       "bmi": round(float(rng.normal(28 if is_case else 24, 4)), 1),
                       "sequencing_depth": sum(taxon_counts.values())},
            functional_counts=cog_counts, arg_counts=arg_counts,
        ))
    print(f"Generated {n_samples} samples ({n_case} {condition} cases, "
          f"{n_samples-n_case} controls), {n_taxa} taxa")
    return samples, all_taxa

def build_otu_table(samples, taxa):
    data = {s.sample_id: {t: s.taxon_counts.get(t, 0) for t in taxa} for s in samples}
    return pd.DataFrame(data, index=taxa).fillna(0).astype(int)

# ── Rarefaction & Normalization ───────────────────────────────────────────────
def rarefy(otu_table, depth=None, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    totals = otu_table.sum(axis=0)
    depth = int(totals.min()) if depth is None else depth
    valid = totals[totals >= depth].index
    print(f"Rarefaction: dropping {len(totals)-len(valid)} samples below depth {depth}")
    rarefied = pd.DataFrame(index=otu_table.index)
    for sample in valid:
        pool = np.repeat(np.arange(len(otu_table[sample].values)),
                         otu_table[sample].values.astype(int))
        sub = rng.choice(pool, size=depth, replace=False)
        rarefied[sample] = np.bincount(sub, minlength=len(otu_table.index))
    print(f"Rarefied: {len(valid)} samples retained")
    return rarefied.astype(int)

def clr_transform(otu_table, pseudocount=0.5):
    X = otu_table.values.astype(float) + pseudocount
    log_gm = np.log(X).mean(axis=0)
    CLR = np.log(X) - log_gm[np.newaxis, :]
    return pd.DataFrame(CLR, index=otu_table.index, columns=otu_table.columns)

# ── Alpha Diversity ────────────────────────────────────────────────────────────
def compute_alpha_diversity(otu_table):
    from scipy.stats import entropy as scipy_entropy
    results = []
    for sid in otu_table.columns:
        counts = otu_table[sid].values.astype(float)
        counts = counts[counts > 0]
        if len(counts) == 0: continue
        total = counts.sum()
        p = counts / total
        shannon = float(-np.sum(p * np.log(p + 1e-300)))
        simpson = float(1 - np.sum(p ** 2))
        s_obs = len(counts)
        f1, f2 = int((counts == 1).sum()), int((counts == 2).sum())
        chao1 = s_obs + f1**2/(2*f2) if f2 > 0 else s_obs + f1*(f1-1)/2 if f1 > 0 else float(s_obs)
        evenness = shannon / np.log(s_obs) if s_obs > 1 else 0.0
        results.append({"sample_id": sid, "shannon": round(shannon, 4),
                        "simpson": round(simpson, 4), "chao1": round(float(chao1), 1),
                        "observed_otus": int(s_obs), "evenness": round(float(evenness), 4),
                        "dominance": round(float(1-simpson), 4), "total_reads": int(total)})
    df = pd.DataFrame(results).set_index("sample_id")
    print(f"Alpha diversity: {len(df)} samples, Shannon={df['shannon'].mean():.3f}±{df['shannon'].std():.3f}")
    return df

# ── Beta Diversity ─────────────────────────────────────────────────────────────
def bray_curtis(a, b):
    return float(np.abs(a-b).sum() / max((a+b).sum(), 1e-10))

def compute_beta_diversity(otu_table, metric="bray_curtis"):
    n = otu_table.shape[1]
    samples = otu_table.columns.tolist()
    D = np.zeros((n, n))
    X = otu_table.values.T.astype(float)
    for i in range(n):
        for j in range(i+1, n):
            if metric == "bray_curtis": d = bray_curtis(X[i], X[j])
            elif metric == "jaccard":
                a, b = X[i]>0, X[j]>0
                d = 1 - (a&b).sum() / max((a|b).sum(), 1)
            elif metric == "aitchison":
                xi, xj = X[i]+0.5, X[j]+0.5
                d = float(np.linalg.norm(np.log(xi)-np.log(xi).mean() - (np.log(xj)-np.log(xj).mean())))
            else: raise ValueError(f"Unknown metric: {metric}")
            D[i,j] = D[j,i] = d
    print(f"Beta diversity ({metric}): {n} samples, mean={D[np.triu_indices(n,k=1)].mean():.3f}")
    return D

def pcoa(D, n_components=3):
    n = D.shape[0]
    D2 = D**2
    H = np.eye(n) - np.ones((n,n))/n
    A = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(A)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    pos = eigvals > 0
    coords = eigvecs[:,:min(n_components, pos.sum())] * np.sqrt(eigvals[:min(n_components, pos.sum())])
    total_var = eigvals[pos].sum()
    var_expl = eigvals[:min(n_components, pos.sum())] / (total_var+1e-10)
    print(f"PCoA: PC1={var_expl[0]:.1%}, PC2={var_expl[1] if len(var_expl)>1 else 0:.1%}")
    return coords, eigvals, var_expl

def permanova(D, group_labels, n_perms=999, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    groups = np.unique(group_labels); k = len(groups)
    def F_stat(labels):
        SS_total = (D**2).sum() / (2*n)
        SS_within = sum((D[np.ix_(labels==g, labels==g)]**2).sum()/(2*(labels==g).sum())
                         for g in groups if (labels==g).sum()>1)
        return (SS_total - SS_within) / SS_within if SS_within > 0 else float("inf")
    n = D.shape[0]
    F_obs = F_stat(group_labels)
    F_perm = np.array([F_stat(rng.permutation(group_labels)) for _ in range(n_perms)])
    p_val = round(float((F_perm >= F_obs).mean()), 4)
    SS_total = (D**2).sum()/(2*n)
    SS_within = sum((D[np.ix_(group_labels==g, group_labels==g)]**2).sum()/(2*(group_labels==g).sum())
                     for g in groups if (group_labels==g).sum()>1)
    r2 = round(float(1 - SS_within/SS_total), 4) if SS_total > 0 else 0
    print(f"PERMANOVA: F={F_obs:.3f}, R²={r2:.3f}, p={p_val} ({n_perms} permutations)")
    return {"F_statistic": round(F_obs,4), "R_squared": r2, "p_value": p_val, "n_permutations": n_perms}

# ── Differential Abundance ────────────────────────────────────────────────────
from scipy.stats import kruskal, mannwhitneyu
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def lefse_analysis(otu_table, group_labels, alpha_kw=0.05, lda_threshold=2.0, n_top=30):
    taxa = otu_table.index.tolist()
    groups = np.unique(group_labels)
    rel_ab = otu_table/(otu_table.sum(axis=0)+1e-10) + 1e-8
    results = []
    for taxon in taxa:
        vals = rel_ab.loc[taxon]
        gdata = [vals[group_labels==g].values for g in groups]
        try: kw_stat, kw_p = kruskal(*gdata)
        except: continue
        if kw_p >= alpha_kw: continue
        consistent = True
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                _, pp = mannwhitneyu(gdata[i], gdata[j], alternative="two-sided")
                if pp >= alpha_kw: consistent = False; break
            if not consistent: break
        if not consistent: continue
        try:
            X_lda = np.log10(vals.values.reshape(-1,1)+1e-8)
            lda = LinearDiscriminantAnalysis().fit(X_lda, group_labels)
            cmeans = [np.log10(g+1e-8).mean() for g in gdata]
            pstd = np.std([np.log10(g+1e-8) for g in gdata])
            lda_score = max(abs(cm-cmeans[0]) for cm in cmeans[1:])/max(pstd,1e-10)*2
        except: lda_score = 0.0
        if lda_score < lda_threshold: continue
        enriched = max({g: np.log10(vals[group_labels==g].values+1e-8).mean() for g in groups},
                       key=lambda g: g)
        results.append({"taxon": taxon, "lda_score": round(float(lda_score),3),
                         "kruskal_pval": round(float(kw_p),6), "enriched_group": enriched,
                         "direction": 1 if enriched==groups[0] else -1})
    df = pd.DataFrame(results).sort_values("lda_score", ascending=False).head(n_top)
    if len(df): print(f"LEfSe: {len(df)} biomarkers (LDA>{lda_threshold})")
    else: print("LEfSe: No significant biomarkers found")
    return df

def aldex2_da(otu_table, group_labels, n_mc=128, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    taxa = otu_table.index.tolist()
    groups = np.unique(group_labels)
    X = otu_table.values.T.astype(float) + 0.5
    case_mask = group_labels == groups[0]
    ctrl_mask = ~case_mask
    effects = np.zeros((n_mc, len(taxa)))
    pvals = np.zeros((n_mc, len(taxa)))
    for mc in range(n_mc):
        X_mc = np.array([rng.dirichlet(X[i]) for i in range(len(X))])
        clr = np.log(X_mc+1e-300); clr = clr - clr.mean(axis=1, keepdims=True)
        for g in range(len(taxa)):
            cc, ct = clr[case_mask,g], clr[ctrl_mask,g]
            try: _, p = mannwhitneyu(cc, ct, alternative="two-sided")
            except: p = 1.0
            pvals[mc,g] = p
            effects[mc,g] = (cc.mean()-ct.mean())/max(np.sqrt(cc.var()+ct.var())/np.sqrt(2),1e-10)
    med_p = np.median(pvals, axis=0); med_e = np.median(effects, axis=0)
    sorted_idx = np.argsort(med_p); n = len(med_p)
    fdr = np.minimum(med_p[sorted_idx]*n/(np.arange(n)+1), 1.0)
    fdr_arr = np.zeros(n); fdr_arr[sorted_idx] = fdr
    res = pd.DataFrame({"taxon": taxa, "effect_size_cohens_d": np.round(med_e,4),
                        "pvalue": np.round(med_p,6), "fdr": np.round(fdr_arr,6),
                        "significant": fdr_arr < 0.05}).sort_values("fdr")
    print(f"ALDEx2: {res['significant'].sum()}/{len(taxa)} significant (FDR<0.05)")
    return res

# ── Co-occurrence Network ──────────────────────────────────────────────────────
from scipy.stats import spearmanr

def sparcc_network(otu_table, threshold=0.5, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    clr = clr_transform(otu_table)
    taxa = otu_table.index.tolist(); n_t = len(taxa)
    corr = np.zeros((n_t, n_t))
    for i in range(n_t):
        for j in range(i+1, n_t):
            r, _ = spearmanr(clr.iloc[i].values, clr.iloc[j].values)
            corr[i,j] = corr[j,i] = r
    edges = [{"taxon_a": taxa[i], "taxon_b": taxa[j],
               "correlation": round(float(corr[i,j]),4),
               "interaction": "positive" if corr[i,j]>0 else "negative"}
             for i in range(n_t) for j in range(i+1,n_t) if abs(corr[i,j])>=threshold]
    nodes = [{"taxon": taxa[i], "degree": int((abs(corr[i])>=threshold).sum()-1)}
             for i in range(n_t) if (abs(corr[i])>=threshold).sum()>1]
    nodes_df = pd.DataFrame(nodes).sort_values("degree", ascending=False)
    print(f"Network: {len(edges)} edges (|r|>{threshold}), {len(nodes_df)} connected nodes")
    if len(nodes_df): print(f"  Top hubs: {', '.join(nodes_df.head(3)['taxon'].tolist())}")
    return {"edges": edges, "nodes": nodes_df.to_dict("records"),
            "n_edges": len(edges), "n_nodes": len(nodes_df),
            "taxa": taxa, "correlation_matrix": corr}

# ── Visualization ──────────────────────────────────────────────────────────────
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def visualize(samples, otu_table, alpha_df, pcoa_coords, pcoa_var,
              lefse_df, network_result, group_col="group", output_path="metagenomics.html"):
    rel_ab = otu_table.div(otu_table.sum(axis=0), axis=1)
    top10 = rel_ab.mean(axis=1).nlargest(10).index.tolist()
    meta_df = pd.DataFrame([s.metadata for s in samples], index=[s.sample_id for s in samples])
    groups = meta_df[group_col].unique() if group_col in meta_df.columns else []
    gcolors = {"case": "#e74c3c", "control": "#3498db"}

    fig = make_subplots(rows=3, cols=2,
        subplot_titles=["Taxonomic Composition (Top 10 Taxa)","Alpha Diversity by Group",
                        "Beta Diversity: PCoA (Bray-Curtis)","LEfSe Biomarkers (|LDA|)",
                        "Co-occurrence Network","Summary"],
        specs=[[{"type":"bar"},{"type":"box"}],
               [{"type":"scatter"},{"type":"bar"}],
               [{"type":"scatter"},{"type":"table"}]],
        vertical_spacing=0.12, horizontal_spacing=0.08)

    for taxon in top10:
        phylum = TAXON_DATABASE.get(taxon, {}).get("phylum", "Other")
        fig.add_trace(go.Bar(x=rel_ab.columns, y=rel_ab.loc[taxon], name=taxon[:25],
                             marker_color=PHYLUM_COLORS.get(phylum,"#95a5a6"),
                             hovertemplate=f"{taxon}: %{{y:.2%}}<extra></extra>"), row=1, col=1)

    for metric in ["shannon","chao1"]:
        for g in groups:
            gids = meta_df[meta_df[group_col]==g].index
            vals = alpha_df.loc[alpha_df.index.isin(gids), metric].values
            fig.add_trace(go.Box(y=vals, name=f"{g} ({metric})",
                                 marker_color=gcolors.get(g,"#95a5a6"), boxmean=True,
                                 showlegend=(metric=="shannon")), row=1, col=2)

    for g in groups:
        mask = (meta_df[group_col]==g).values
        fig.add_trace(go.Scatter(x=pcoa_coords[mask,0], y=pcoa_coords[mask,1],
                                  mode="markers", marker=dict(size=8, color=gcolors.get(g,"#95a5a6")),
                                  name=f"PCoA: {g}"), row=2, col=1)
    fig.update_xaxes(title=f"PC1 ({pcoa_var[0]:.1%})", row=2, col=1)
    fig.update_yaxes(title=f"PC2 ({pcoa_var[1] if len(pcoa_var)>1 else 0:.1%})", row=2, col=1)

    if len(lefse_df):
        tl = lefse_df.head(20)
        fig.add_trace(go.Bar(x=tl["lda_score"]*tl["direction"], y=tl["taxon"].str[:30],
                             orientation="h",
                             marker_color=["#e74c3c" if d==1 else "#3498db" for d in tl["direction"]],
                             name="LDA score"), row=2, col=2)
        fig.add_vline(x=0, line_color="black", line_width=1, row=2, col=2)

    if network_result and network_result["edges"]:
        taxa_list = network_result["taxa"][:20]
        n_n = len(taxa_list)
        angles = np.linspace(0, 2*np.pi, n_n, endpoint=False)
        pos = {t: (np.cos(a), np.sin(a)) for t, a in zip(taxa_list, angles)}
        edge_set = network_result["edges"][:50]
        for e in edge_set:
            p0, p1 = pos.get(e["taxon_a"],(0,0)), pos.get(e["taxon_b"],(0,0))
            fig.add_trace(go.Scatter(x=[p0[0],p1[0],None], y=[p0[1],p1[1],None], mode="lines",
                                     line=dict(color="#e74c3c" if e["interaction"]=="positive" else "#3498db",
                                               width=abs(e["correlation"])*2),
                                     showlegend=False, hoverinfo="skip"), row=3, col=1)
        fig.add_trace(go.Scatter(x=[pos[t][0] for t in taxa_list], y=[pos[t][1] for t in taxa_list],
                                  mode="markers+text", marker=dict(size=10, color="#2c3e50"),
                                  text=[t[:12] for t in taxa_list], textposition="top center",
                                  showlegend=False), row=3, col=1)

    fig.add_trace(go.Table(
        header=dict(values=["Metric","Value"], fill_color="#2c3e50", font=dict(color="white",size=12)),
        cells=dict(values=[["Samples","Taxa (observed)","Reads (median)","Shannon (mean±sd)",
                             "LEfSe biomarkers","Network edges"],
                            [str(len(samples)), str(int(alpha_df["observed_otus"].mean())),
                             f"{alpha_df['total_reads'].median():.0f}",
                             f"{alpha_df['shannon'].mean():.3f}±{alpha_df['shannon'].std():.3f}",
                             str(len(lefse_df)), str(network_result.get("n_edges",0))]],
                   fill_color="#ecf0f1", font=dict(size=11), height=25)), row=3, col=2)

    fig.update_layout(title=dict(text="<b>MetaGenomics: Microbial Community Analysis</b>", x=0.5),
                      height=1100, template="plotly_white", barmode="stack", showlegend=True)
    fig.write_html(output_path)
    print(f"Visualization: {output_path}")
    return fig

# ── Main Pipeline ─────────────────────────────────────────────────────────────
def run_metagenomics(samples=None, otu_table=None, taxa=None, condition="IBD",
                     group_col="group", out_dir="metagenomics_output",
                     rarefaction_depth=None, beta_metric="bray_curtis",
                     run_network=True, n_synthetic_samples=30, n_synthetic_taxa=80):
    os.makedirs(out_dir, exist_ok=True)
    print("="*60 + "\n  MetaGenomics: Microbial Community Analysis Engine\n" + "="*60)

    if samples is None:
        print(f"\n[1/5] Generating synthetic {condition} cohort...")
        samples, taxa = generate_synthetic_cohort(n_synthetic_samples, n_synthetic_taxa,
                                                    n_synthetic_samples//2, condition)
    else:
        print(f"\n[1/5] Using {len(samples)} provided samples")
        if taxa is None:
            taxa = list(set(t for s in samples for t in s.taxon_counts))
    if otu_table is None:
        otu_table = build_otu_table(samples, taxa)
    print(f"  OTU table: {otu_table.shape[0]} taxa × {otu_table.shape[1]} samples")

    print(f"\n[2/5] Rarefaction...")
    otu_rare = rarefy(otu_table, depth=rarefaction_depth)
    otu_rare.to_csv(f"{out_dir}/otu_rarefied.csv")

    print(f"\n[3/5] Alpha diversity...")
    alpha_df = compute_alpha_diversity(otu_rare)
    alpha_df.to_csv(f"{out_dir}/alpha_diversity.csv")
    meta_df = pd.DataFrame([s.metadata for s in samples], index=[s.sample_id for s in samples])
    if group_col in meta_df.columns:
        gps = meta_df[group_col].unique()
        if len(gps) == 2:
            g0, g1 = meta_df[meta_df[group_col]==gps[0]].index, meta_df[meta_df[group_col]==gps[1]].index
            for m in ["shannon","chao1"]:
                v0 = alpha_df.loc[alpha_df.index.isin(g0),m].values
                v1 = alpha_df.loc[alpha_df.index.isin(g1),m].values
                _, p = mannwhitneyu(v0, v1, alternative="two-sided")
                print(f"  {m}: {gps[0]}={v0.mean():.3f} vs {gps[1]}={v1.mean():.3f}, p={p:.4f}")

    print(f"\n[4/5] Beta diversity + PERMANOVA...")
    D = compute_beta_diversity(otu_rare, metric=beta_metric)
    pcoa_coords, _, pcoa_var = pcoa(D)
    if group_col in meta_df.columns:
        glabels = meta_df.loc[otu_rare.columns, group_col].values
        perm_result = permanova(D, glabels)
    else:
        perm_result = {}; glabels = np.zeros(len(samples))

    print(f"\n[5/5] LEfSe + Network...")
    gseries = meta_df.loc[otu_rare.columns, group_col] if group_col in meta_df.columns \
              else pd.Series(["all"]*otu_rare.shape[1], index=otu_rare.columns)
    lefse_df = lefse_analysis(otu_rare, gseries)
    if len(lefse_df): lefse_df.to_csv(f"{out_dir}/lefse_biomarkers.csv", index=False)
    net = sparcc_network(otu_rare.loc[otu_rare.mean(axis=1).nlargest(30).index]) if run_network \
          else {"edges":[],"nodes":[],"n_edges":0,"n_nodes":0}
    if net["edges"]: pd.DataFrame(net["edges"]).to_csv(f"{out_dir}/cooccurrence_network.csv", index=False)

    visualize(samples, otu_rare, alpha_df, pcoa_coords, pcoa_var,
              lefse_df, net, group_col, f"{out_dir}/metagenomics.html")

    arg_sum = {}
    for s in samples:
        for arg, cnt in s.arg_counts.items():
            arg_sum[arg] = arg_sum.get(arg, 0) + cnt
    if arg_sum:
        arg_df = pd.DataFrame([{"ARG":k,"total_reads":v,"class":ARG_CLASSES.get(k,"Unknown")}
                               for k,v in sorted(arg_sum.items(), key=lambda x:-x[1])])
        arg_df.to_csv(f"{out_dir}/arg_profile.csv", index=False)

    dom_phyla = {}
    for t in otu_rare.mean(axis=1).nlargest(20).index:
        p = TAXON_DATABASE.get(t,{}).get("phylum","Unknown")
        dom_phyla[p] = dom_phyla.get(p,0) + 1

    summary = {"condition": condition, "n_samples": len(samples),
                "n_taxa": int((otu_rare>0).any(axis=1).sum()),
                "alpha_shannon_mean": round(float(alpha_df["shannon"].mean()),3),
                "alpha_chao1_mean": round(float(alpha_df["chao1"].mean()),1),
                "permanova": perm_result, "n_lefse_biomarkers": len(lefse_df),
                "n_network_edges": net["n_edges"], "dominant_phyla": dom_phyla}
    with open(f"{out_dir}/summary.json","w") as f: json.dump(summary, f, indent=2)
    print(f"\n{'='*60}\n  Complete: {out_dir}/\n  Shannon: {summary['alpha_shannon_mean']:.3f} | "
          f"LEfSe: {summary['n_lefse_biomarkers']} biomarkers\n{'='*60}")
    return summary

if __name__ == "__main__":
    import sys
    cond = sys.argv[1] if len(sys.argv) > 1 else "IBD"
    run_metagenomics(condition=cond, out_dir="metagenomics_output",
                     beta_metric="bray_curtis", run_network=True,
                     n_synthetic_samples=30, n_synthetic_taxa=80)
