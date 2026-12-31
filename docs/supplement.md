---
title: "Supplementary Information for: Close-kin mark-recapture in *Anopheles funestus* from reduced-representation sequencing"
author: "Brian Polo, Seline Omondi, Laban Adero, Victoria Nguyai, Julias Ochieng, Calvins Walloh, Alphonse Omondi, Stephen Owino, Samson Otieno, Brian Morgan Odhiambo, Bernard Abongo, Daniel McDermott, Martin J. Donnelly, Eric Ochomo, Sanjay C. Nagi"
---

# Supplementary Notes

## Supplementary Note 1. Population context (MalariaGEN Af1)

In the Af1 context, AnoKin samples fall within the East African group. A classifier trained on the published cohort labels assigns all 835 AnoKin samples to the Equatorial cluster with probability near 1, as it does for all 42 samples from the nearby trial cluster C38; the nearest Af1 neighbours come from Siaya, Kisumu and Uganda (Supplementary Fig. 1). The Fst between AnoKin and C38 (0.077) is a platform artefact: it is 0.003 between Af1 Siaya and C38 samples that were both sequenced by WGS, and F~IS~ at the shared loci is 0.257 for AnoKin and -0.017 for C38. Local PCA recovers three inversions that match published breakpoints (2Rh, 3Ra, 3Rb; our blocks lie 87-95% inside the published intervals), and about 25% of the usable DArTseq markers sit inside them.

![](../results/fig_af1_pca.png){width=80%}

**Supplementary Figure 1. AnoKin in the Af1 principal-component space, coloured by country.** The PCA of Fig. 2 (PC1-PC6), with Af1 reference samples coloured by country of collection; AnoKin and the 42 samples from ATSB cluster C38 are projected.

## Supplementary Note 2. Kinship under dropout

**Supplementary Table 1. Kinship classification of AnoKin pairs under raw KING-robust and the GRM.**

| | Raw KING-robust | GRM kinship |
|:-------------------------------------------|:-------------------------|:--------------------------|
| Background mean (robust SD) | -0.113 (0.0457) | -0.0006 (0.0071) |
| FS or PO (above 0.177) | 4 | 4 |
| Second degree (0.0884-0.177) | 607 | 5 |
| Third degree (0.0442-0.0884) | 1,542 | 62 |

![](../results/fig_dropout_sim_dense.png){width=100%}

**Supplementary Figure 2. Validation of kinship estimators under simulated dropout.** Whole-genome data from 464 Kenyan *An. funestus* degraded at the DArTseq sites. Left: AUC for separating true close pairs from unrelated; middle: recall of true close pairs at zero false positives; right: background kinship of unrelated pairs. Raw KING-robust (red), offset-corrected KING (blue), GRM (green).

**Detection in the dropout simulation and the role of marker number.** In the dense design with matched dropout, the GRM detected 145.6 of the 164 pairs with a true (WGS) kinship above 0.177 (89%), the offset-corrected estimator 154.5 (94%, with false pairs) and raw KING-robust 97.2 (59%). In a sparse design mimicking AnoKin (345 samples, four planted close pairs, 20 replicates), the GRM recovered an average of 3.45 of the four benchmark close pairs at 0.177, compared with 2.10 for raw KING-robust; at 0.0884, the GRM recovered all four with no false positives. Applied to AnoKin, the offset-corrected estimator identified the same four pairs above 0.177 as the GRM. This is the recall of pairs already above the threshold, so it excludes the full siblings whose true kinship falls below 0.177. Marker number was not the limiting factor. Without dropout, the 6,723 DArTseq-equivalent markers recovered 156 of 163 Siaya pairs above 0.177 (151 with inversions masked; 153-154 for random subsets of 4,007 markers) and 186 of 188 above 0.0884, with no false positives, and the robust SD of background kinship was 0.004-0.0075 at whole-genome density against 0.016-0.018 at 4,000-7,000 markers. The AnoKin background (robust SD 0.0457 for raw KING-robust on 11,357 markers) was 2.5 times that of the DArTseq-equivalent Siaya markers (0.018), despite 1.7 times as many markers. Because Siaya and AnoKin are different populations, this comparison is indicative.

**Why dropout biases KING-robust but not the GRM.** Let a fraction $d_i$ of the heterozygous calls of sample $i$ lose one allele, so that each becomes either homozygote with equal probability (the model of Dodds et al.^4^). For two unrelated samples at a marker with allele frequency $p$ ($q = 1 - p$), the expected number of shared heterozygous genotypes falls by a factor $(1-d_i)(1-d_j)$, and the expected number of opposite homozygotes rises. The numerator of KING-robust, $N_{Aa,Aa} - 2N_{AA,aa}$, which is zero in expectation without dropout, becomes $-2pq(d_i + d_j)$, and its denominator, the heterozygote counts of the two samples, becomes $2pq(2 - d_i - d_j)$. The background kinship of unrelated pairs is therefore about $-(d_i + d_j)/2$ and differs between samples with their dropout. In a simulation of 120 unrelated samples with $d_i$ from 0 to 0.18 (mean 0.09), the mean KING-robust background was -0.110 against -0.111 predicted (r = 0.985 across pairs), and +0.0005 without dropout. The GRM instead averages $(x_i - 2p)(x_j - 2p)/(2p(1-p))$ over markers. Symmetric dropout leaves a sample's expected dose unchanged (a heterozygote has expected dose (0 + 2)/2 = 1), so independent dropout in two samples leaves the expectation of this product unchanged for unrelated and related pairs alike, and adds only variance. In the same simulation the GRM background was -0.0046 with dropout and -0.0042 without (SD 0.0038 and 0.0035). The offset is the expected consequence of estimating allele frequencies from the sample, about $-1/(2(n-1))$, which is also the AnoKin background (-0.0006 for $n$ = 836). When dropout was one-sided (80% or all dropped heterozygotes falling to the same homozygote), the KING-robust background worsened (-0.135 and -0.149) and the GRM background stayed at -0.005. One-sided dropout can still attenuate the kinship of relatives, which is why the GRM was validated on whole-genome data with asymmetric and marker-level dropout (Supplementary Fig. 2). This derivation is ours; we found no earlier derivation of the KING-robust bias. Ritland's moment estimator was also unaffected by dropout in simulated ddRAD data^5^. The code is `scripts/diag_grm_dropout_theory.py`.

**Missing genotypes in the GRM.** The GRM sets missing calls to the mean (a standardised value of zero) and divides by the total number of markers, so a pair's kinship is attenuated by the fraction of markers not scored in both samples. In the AnoKin data (11,355 markers after re-applying MAF > 0.01, dropping two of the 11,357 markers; 1.75% missing; 19 samples with more than 10% missing) the median fraction of markers scored in both samples was 0.978 (minimum 0.644). Mean imputation of this kind biases relatedness downward when data are missing^4,6^. We therefore recomputed the GRM, normalising by the markers scored in both samples. The background (-0.00065 against -0.00067) and its robust SD (0.0071 against 0.0073) were unchanged, and the same four pairs exceeded 0.177. The kinship of these pairs rose by 0.003-0.005 (0.379 to 0.383, 0.299 to 0.304, 0.230 to 0.235 and 0.219 to 0.222). One pair moved above 0.0884 (0.0884 to 0.0890), giving 10 pairs rather than 9, and all pairs above 0.0442 grew from 71 to 87 (so the third-degree class grew from 62 to 77); 38% of the additional pairs involved a sample with more than 10% missing data. These changes do not affect the conclusions, and we retained the mean-imputed estimator used throughout the validation simulations, which added missing data at the AnoKin rate (1.75%), so the validation applies to the estimator as used. The code is `scripts/diag_grm_missing_sensitivity.py`.

## Supplementary Note 3. Diagnostics of the second- and third-degree pairs

The 607 apparent second-degree pairs of the raw KING-robust analysis were examined with four tests (original analysis, before the GRM): spatial distance (pairs no closer than random, Mann-Whitney p = 0.53), a Gaussian mixture of the pairwise kinship distribution (no distinct half-sibling component; 0 of 607 pairs assigned to a kin component), the network of pairs (a single component of 470 individuals driven by two hub samples with 465 and 131 connections, a star not a family clique topology) and a half-sibling-based population estimate (N = 1,150, implausible). Re-estimated with the GRM only five second-degree pairs remain, all in adjacent plate wells (binomial *p* = 2 × 10^-11^ overall; 4 of 4 same-day pairs against 6.01%, *p* = 1.3 × 10^-5^, plus 1 different-day pair against 0.08%, *p* = 0.0008), and four form a star around H5 (well B1 of plate 5). Of the 62 third-degree pairs, 7 are in adjacent wells (weighted same-day null 1.04%, *p* = 3.8 × 10^-6^; overall null *p* = 5 × 10^-7^), they are not spatially clustered (mean distance 1.87 km against 2.02 km for random pairs, *p* = 0.20), and one sample (H4, ep0000915142, one of the duplicate-barcode samples) appears in six of them; 39 of the 62 carried localised IBD≥1 segments and none carried IBD2. Contamination is a hypothesis; no negative-control data were included.

![](../results/fig_kin_spatial.png){width=90%}

**Supplementary Figure 3. Spatial pattern of all kin pairs.** Connections on the map, distances against random pairs, kinship against distance, and the time between collections (orange: full-sibling-level, 4; blue: second degree, 5; green: third degree, 62).

![](../results/fig_ckmr_estimate.png){width=90%}

**Supplementary Figure 4. Population-size estimate.** Bootstrap distribution of N-hat (k = 4) and its sensitivity to the kinship threshold. The threshold panel is from the raw-threshold analysis.

## Supplementary Note 4. Pedigree simulations and estimator validation

The very high kinship values among Kenyan WGS pairs that we could not otherwise explain (Siaya pairs reaching 0.47) are consistent with ordinary full siblings: 37% of Siaya pairs above 0.177 exceed 0.30 and 4.3% exceed 0.40, against 25% and 1.4% for simulated siblings with the published map and 38% and 5.2% with the map halved (and 0% in the human-like genome). Individual extreme pairs remain unverified.

**Supplementary Table 2. Realised kinship in simulated pedigrees (published *funestus* map, Poisson crossovers).**

| Relationship (expected) | SD, *funestus* | SD, human-like | Ratio | 2.5-97.5% range, *funestus* |
|:------------------------------------|:-----------------------|:-----------------------|:-----------|:-----------------------------------------|
| Full sibling (0.25) | 0.065 | 0.0175 | 3.7 | 0.108-0.369 |
| Half sibling (0.125) | 0.047 | 0.013 | 3.6 | 0.041-0.217 |
| Grandparent (0.125) | 0.060 | 0.016 | 3.9 | 0.010-0.235 |
| Avuncular (0.125) | 0.046 | 0.012 | 3.9 | 0.036-0.214 |
| First cousin (0.0625) | 0.037 | 0.009 | 4.1 | 0.006-0.149 |
| Parent-offspring (0.25) | 0 | 0 | | exactly 0.25 |

**Supplementary Table 3. Realised kinship under two published *An. funestus* linkage maps (Poisson crossovers, 400 replicates).** The 119 cM map^2^ is based on 349 F2 progeny in 11 families. Full siblings: with the 119 cM map 62% fall in the first-degree band (0.177–0.354; 38% outside) against 82% with the 338 cM map; half siblings: 12% fall below 0.0442 against 5%.

| Relationship | Map | Expected | SD | 2.5-97.5% range | Above 0.177 |
|:----------------|:--------------------------------|:------|:------|:----------------|:------|
| Full sibling | published (Wondji 2005), 338 cM | 0.250 | 0.065 | 0.124-0.367 | 86% |
| Half sibling | published (Wondji 2005), 338 cM | 0.125 | 0.050 | 0.035-0.223 | 16% |
| Avuncular | published (Wondji 2005), 338 cM | 0.125 | 0.042 | 0.048-0.206 |  |
| First cousin | published (Wondji 2005), 338 cM | 0.062 | 0.040 | 0.005-0.153 |  |
| Full sibling | Wondji 2007, 119 cM | 0.250 | 0.094 | 0.079-0.441 | 78% |
| Half sibling | Wondji 2007, 119 cM | 0.125 | 0.067 | 0.006-0.250 | 27% |
| Avuncular | Wondji 2007, 119 cM | 0.125 | 0.064 | 0.008-0.242 |  |
| First cousin | Wondji 2007, 119 cM | 0.062 | 0.052 | 0.000-0.179 |  |

Estimators were also tested on pedigree genotypes with dropout (Supplementary Table 4): raw KING-robust has a bias of -0.081 for full siblings and calls 48% of them above 0.177 (the oracle: 83%); the GRM has bias -0.009, calls 79%, and finds no false pairs among 815,775 unrelated pairs.

**Supplementary Table 4. Estimators on pedigree genotypes with dropout (full siblings; oracle = true kinship).**

| Estimator | Bias | Full siblings above 0.177 | False pairs above 0.0442 |
|:---------------------------------|:------------|:---------------------------------------|:-------------------------------------|
| Oracle | 0 | 0.83 | 0 |
| Raw KING-robust | -0.081 | 0.48 | 4 |
| Offset-corrected KING | +0.022 | 0.88 | 120 |
| GRM kinship | -0.009 | 0.79 | 0 |

## Supplementary Note 5. Relationship classifier

This note describes a gradient-boosted relationship classifier (scikit-learn) based on identity-by-descent (IBD) patterns. It is exploratory and none of the main-text conclusions depends on it.

Because *Anopheles* have so few crossovers, the pattern of sharing along the genome is informative in a way that its genome-wide mean is not. In particular, only full siblings carry regions where both chromosomes are shared (IBD2), whereas parent-offspring, half-sibling, avuncular and grandparent pairs do not. In windowed genotype data, IBD2 appears as windows with near-identical genotypes, and IBD of at least one chromosome as windows with no opposite homozygotes. Observed IBD2-like windows track the true IBD2 fraction almost linearly even with dropout.

On held-out simulated pedigrees with dropout, the classifier using these features separates full siblings from the other classes almost as well as an oracle that knows the true IBD state (Supplementary Table 5, Supplementary Fig. 5). Full-sibling AUC rises from 0.886 (kinship alone) to 0.995 (oracle 0.996), recall to 0.94 and precision to 0.99. Parent-offspring and full-sibling pairs, indistinguishable by kinship or IBS0 alone, are separated with no confusions in 300 pairs. Only 2 of 411 second-degree pairs are called full siblings (0.5%; about 13% with the threshold). The three second-degree types (half-sibling, grandparent, avuncular) share the same IBD structure and remain pooled; third and fourth degree are weak even for the oracle. The result holds on 5,200 markers outside the inversions (full-sibling AUC 0.983).

**Supplementary Table 5. Held-out classification of simulated pairs (dropout, GRM kinship at least 0.0442; 1,085 pairs).**

| Model | Accuracy | PO recall | FS recall | FS AUC | FS precision | PO-FS confusions (of 300) |
|:------------------------------------------------|:----------------|:----------------|:----------------|:----------------|:--------------------|:---------------------------------------|
| Fixed thresholds on kinship | 0.511 | 0 | 0.80 | n/a | 0.35 | all PO called FS |
| Classifier, kinship alone | 0.548 | 0.93 | 0.53 | 0.886 | 0.66 | 48 |
| Classifier, IBD-pattern features | **0.682** | **1.00** | **0.94** | **0.995** | **0.99** | **0** |
| Oracle (true kinship, true IBD2) | 0.678 | 1.00 | 0.98 | 0.996 | 1.00 | 0 |

![](../results/fig_relclass_performance.png){width=90%}

**Supplementary Figure 5. Classifier performance on simulated pedigrees with dropout.** Left: calibration of the full-sibling posterior (kinship alone, IBD-pattern features, oracle). Right: per-class recall.

**Do the features work on real data?** All of the above is simulation, so we tested the features on real genotypes (Supplementary Fig. 6).

1. *Real unrelated pairs match simulated ones.* Across 5,994 real unrelated pairs and 3,178 simulated, medians of every feature were identical and the longest run of consecutive IBD windows was at most 6 (IBD of at least one chromosome) and 2 (IBD2-like) in both: real data do not produce spurious blocks.
2. *Real full-sibling pairs show long contiguous blocks.* The three full-sibling pairs have runs of 28 and 24, 17 and 12, and 5 and 13 windows (about 35-55 Mb), which never occur in unrelated pairs; their IBD2-like runs exceed those of simulated parent-offspring pairs, favouring full sibling over parent-offspring. The five "second-degree" artefact pairs and the 62 third-degree pairs have runs in the unrelated range.
3. *Genotyping error beyond dropout is small.* IBD2 regions of the two non-adjacent pairs (FS1, FS3) contain no opposite homozygotes; a random error rate of 0.1-0.5% would give 0.07-0.27 per window. The diagonal-well pair (FS2, `915332 × 914830`) shows only 1 opposite homozygote across 1,238 markers in its HMM-called IBD2 segments (`IBS2 = 0.987`, `0.08%`), which appeared as 0.17 per core window only because that single SNP fell inside a 6-window run; this rate is compatible with normal double allelic dropout at $\bar{D} = 0.09$.
4. *Marker number is sufficient.* Full-sibling AUC was 0.966, 0.981, 0.991 and 0.995 with 1,168, 2,336, 4,673 and 9,346 markers (kinship alone 0.85-0.89), so the benefit saturates near 4,700 markers.
5. *Concordance with whole-genome data.* For 189 close Siaya pairs, features computed from only the DArTseq-equivalent sites agree with the IBD structure measured from about 700,000 WGS markers (Spearman 0.90 for the IBD2-like fraction against the WGS IBD2 fraction; 0.975 for the IBD-of-at-least-one-chromosome fraction). Of the 175 real pairs the classifier calls full sibling, the WGS IBD2 fractions have a median of 0.239 (simulated full siblings 0.226); every pair with clear WGS IBD2 is called full sibling, and none is called parent-offspring.

![](../results/fig_relclass_tracks.png){width=90%}

**Supplementary Figure 6. IBD structure along the genome in real pairs.** Per-window identity (IBS2, blue line) and opposite-homozygote counts (red bars) for the four full-sibling-level pairs, one second-degree artefact pair and one unrelated pair. Contiguous blocks of high identity with no opposite homozygotes are the signature of IBD.

Applied to the AnoKin candidate pairs, FS1 (ep…915423 × 916899), FS2 (ep…915332 × 914830) and FS3 (ep…915455 × 846123) are classified full sibling with posterior near 1 (kinship alone gave 0.19 and 0.39 for two of them), unchanged when inversions are masked, matching the three-state diploid HMM reported in the main text. The excluded pair EX1 (ep…917698 × 915794 [H2], 1.70× expected heterozygosity) is classified PO (0.76), but heterozygosity is outside the range of the training data and it shows 0.0 cM of IBD2, so we regard it as excluded. The posterior-weighted number of full-sibling pairs is 3.2 (95% 3-4) for all candidate pairs and 3.0 (3-3) for the three retained pairs, giving $\hat N$ of about 110,000 and 116,000, matching main-text Table 2.

The IBD-pattern classifier also reduces the probability that a half-sibling or other second-degree pair is called first degree from about 0.133 to about 0.005, which would remove most of the half-sibling contamination bias in the population-size estimate described in the main text (by calculation; not re-simulated). Its posteriors can be unreliable for heavily contaminated samples (such as EX1, `917698 × 915794`, which falls outside the training heterozygosity range).

## Supplementary Note 6. Dispersal-kernel recovery

**Dispersal.** The finite sampling frame biases the naive mean sibling distance low: the observable mean is 15-22% below the true mean for a Gaussian kernel, 28-44% for exponential and 60-69% for a fat-tailed kernel, because pairs with a sibling beyond the edge of the frame are invisible (Supplementary Fig. 7). More pairs do not remove this: the relative error of the naive mean is 0.46, 0.39, 0.34 and 0.33 with 4, 10, 20 and 50 pairs. A frame-aware likelihood is unbiased and overtakes it from about 20 pairs, with a relative error of 0.60, 0.45, 0.33 and 0.20 (family known) at 4, 10, 20 and 50 pairs and 81% of estimates within 25% of the truth at 50 pairs. Kernel shape needs about 50 pairs: the correct family is chosen in 82-94% of Gaussian cases at any number of pairs, but only 16-22% of exponential cases at 4 pairs rising to 70-86% at 50. False pairs matter more than missed ones: if 25% of called pairs are false, the naive mean is biased up by 31-113%.

**Pairs and samples needed for dispersal.** We extended the simulation to 4-200 pairs (400 replicates per kernel and pair number; independent draws from those above, so values differ slightly) and asked how many pairs reach a target precision, then converted pairs to genotyped mosquitoes with the detection model (expected detected pairs $p_{\text{det}}\,n(n-1)/(2N)$, observed count Poisson, 80% probability of reaching the target). The estimand matters. With the kernel family chosen by likelihood, the median sibling distance is estimated much better than the mean, because the mean depends on the tail of the kernel: an exponential kernel is often mistaken for a fat-tailed one, which implies a larger mean (Supplementary Table 6; main-text Fig. 5a). The naive mean never fell below a relative RMSE of about 0.33 because of the edge effect. Samples needed are given in Supplementary Table 7. Restricting the frame to the houses within 1.5 km of the centre raised the error moderately (Supplementary Table 8). A frame twice as wide with the same kernel is equivalent to the same frame with a kernel half the size, which is among the nine kernels, and across the three scales of a family the error with 50 pairs (family known) changed modestly (0.10-0.14 for Gaussian, 0.17-0.27 for exponential, 0.24-0.31 for fat-tailed kernels), so frame size matters less than the number of pairs and the tail of the kernel.

**Reconstructing the whole distribution of sibling distances.** The median or the mean is a single summary; dispersal is the distribution of sibling distances (the kernel), and what matters for buffers and spread is how many siblings go far. We therefore asked how well the whole distribution can be reconstructed. In the same frame (128 houses, 300 m catchment), with the nine kernels above, we simulated 4-800 pairs (400 replicates per kernel and pair number) and compared the distance distribution implied by the fitted kernel with the true, untruncated distribution of sibling distances of the simulated kernel. The error is the Kolmogorov-Smirnov (KS) distance, the largest gap between the two cumulative distributions: 0.05 means the cumulative distribution is within five percentage points everywhere. We also report the relative error of the 10th, 25th, 50th, 75th and 90th percentiles. The kernel scale was refined between the 22% grid steps by a parabola through the log-likelihood profile; without this, the grid itself set a floor of about 0.06 on the KS distance. The naive comparator is the empirical distribution of the observed distances (up to 200 pairs). Results are in Supplementary Tables 9-11 and main-text Fig. 5b. Three points stand out. First, the naive distribution does not converge: its KS distance is still 0.28 (median kernel) to 0.46 (worst kernel) at 200 pairs, and flattens, because the frame removes long distances. Second, the frame-aware fit converges steadily, to a KS distance of 0.10 with about 40 pairs and 0.05 with about 126 (kernel family chosen by likelihood, median over the nine kernels); knowing the family beforehand roughly halves these numbers (19 and 89), so the cost of not knowing the family is substantial. Third, the upper tail converges slowly and unevenly: the 90th percentile of the distance reached a relative RMSE of 0.30 with about 59 pairs for the median kernel but about 649 for the hardest, because for a fat-tailed kernel the 90th percentile is dominated by a few rare long-distance pairs that a few hundred pairs rarely contain. A low KS distance therefore does not guarantee a good tail. These results hold only if the true family is among those fitted, sampling effort is even across houses, siblings are displaced independently and there are no false pairs (main text, Methods).

**Supplementary Table 6. Sibling pairs needed to reach each dispersal target** (relative RMSE of the estimated distance, or the proportion of runs identifying the kernel family; smallest number of pairs on a monotone envelope of the simulated curves, per kernel, then median and worst of the nine kernels).

| Target | Estimator | Median kernel | Worst kernel | Kernels (of 9) not reached |
|:--|:--|--:|--:|--:|
| mean distance, relative RMSE <= 0.30 | Frame-aware, family known | 24 | 55 | 0 |
| mean distance, relative RMSE <= 0.30 | Frame-aware, family chosen | 61 | not reached by 200 | 1 |
| mean distance, relative RMSE <= 0.30 | Naive | not reached by 200 | not reached by 200 | 5 |
| mean distance, relative RMSE <= 0.20 | Frame-aware, family known | 48 | 139 | 0 |
| mean distance, relative RMSE <= 0.20 | Frame-aware, family chosen | 145 | not reached by 200 | 3 |
| mean distance, relative RMSE <= 0.20 | Naive | not reached by 200 | not reached by 200 | 8 |
| median distance, relative RMSE <= 0.30 | Frame-aware, family known | 24 | 51 | 0 |
| median distance, relative RMSE <= 0.30 | Frame-aware, family chosen | 20 | 52 | 0 |
| median distance, relative RMSE <= 0.30 | Naive | not reached by 200 | not reached by 200 | 6 |
| median distance, relative RMSE <= 0.20 | Frame-aware, family known | 48 | 99 | 0 |
| median distance, relative RMSE <= 0.20 | Frame-aware, family chosen | 64 | 99 | 0 |
| median distance, relative RMSE <= 0.20 | Naive | not reached by 200 | not reached by 200 | 8 |
| median distance, relative RMSE <= 0.15 | Frame-aware, family known | 74 | not reached by 200 | 1 |
| median distance, relative RMSE <= 0.15 | Frame-aware, family chosen | 160 | not reached by 200 | 1 |
| median distance, relative RMSE <= 0.15 | Naive | not reached by 200 | not reached by 200 | 8 |
| kernel family identified in >= 80% | Likelihood | 42 | 100 | 0 |
| kernel family identified in >= 90% | Likelihood | 100 | not reached by 200 | 1 |

**Supplementary Table 7. Mosquitoes to genotype for each dispersal target** (kernel family chosen by likelihood; 80% probability of reaching the number of pairs; IBD2 HMM has recall $p_{\text{det}}$ = 0.88; ideal has $p_{\text{det}}$ = 1.00; the earlier GRM + QC baseline at $p_{\text{det}}$ = 0.77 is ~7% larger).

| Target | Kernel case | Pairs | Scenario | N = 10,000 | 50,000 | 100,000 | 500,000 |
|:--|:--|--:|:--|--:|--:|--:|--:|
| median distance, relative RMSE <= 0.30 | median kernel | 20 | IBD2 HMM | 734 | 1,640 | 2,319 | 5,183 |
| median distance, relative RMSE <= 0.30 | median kernel | 20 | ideal | 689 | 1,538 | 2,175 | 4,863 |
| median distance, relative RMSE <= 0.30 | worst kernel | 53 | IBD2 HMM | 1,159 | 2,591 | 3,663 | 8,190 |
| median distance, relative RMSE <= 0.30 | worst kernel | 53 | ideal | 1,087 | 2,430 | 3,436 | 7,683 |
| median distance, relative RMSE <= 0.20 | median kernel | 65 | IBD2 HMM | 1,277 | 2,855 | 4,037 | 9,026 |
| median distance, relative RMSE <= 0.20 | median kernel | 65 | ideal | 1,198 | 2,678 | 3,787 | 8,467 |
| median distance, relative RMSE <= 0.20 | worst kernel | 99 | IBD2 HMM | 1,562 | 3,492 | 4,938 | 11,041 |
| median distance, relative RMSE <= 0.20 | worst kernel | 99 | ideal | 1,466 | 3,276 | 4,633 | 10,358 |
| kernel family identified in >= 80% | median kernel | 43 | IBD2 HMM | 1,050 | 2,346 | 3,318 | 7,417 |
| kernel family identified in >= 80% | median kernel | 43 | ideal | 985 | 2,201 | 3,112 | 6,958 |
| kernel family identified in >= 80% | worst kernel | 101 | IBD2 HMM | 1,577 | 3,526 | 4,986 | 11,148 |
| kernel family identified in >= 80% | worst kernel | 101 | ideal | 1,480 | 3,308 | 4,677 | 10,458 |
| mean distance, relative RMSE <= 0.20 | median kernel | 145 | IBD2 HMM | 1,878 | 4,198 | 5,937 | 13,274 |
| mean distance, relative RMSE <= 0.20 | median kernel | 145 | ideal | 1,762 | 3,938 | 5,569 | 12,452 |

**Supplementary Table 8. Effect of the size of the sampling frame** (relative RMSE of the true distance, mean of the Gaussian 0.6, exponential 0.8 and fat-tailed 0.3 kernels, with k = 20 and 50 pairs).

| Frame | Houses | Width x height (km) | Mean distance, family known (k = 20 / 50) | Mean distance, family chosen (k = 20 / 50) | Median distance, family chosen (k = 20 / 50) | Family identified (k = 50) |
|:--|--:|:--|:--|:--|:--|--:|
| All 128 houses | 128 | 5.2 x 3.9 | 0.32 / 0.19 | 0.54 / 0.41 | 0.30 / 0.19 | 0.80 |
| Within 2.0 km of centre | 101 | 3.8 x 3.7 | 0.35 / 0.20 | 0.59 / 0.49 | 0.32 / 0.20 | 0.77 |
| Within 1.5 km of centre | 76 | 2.2 x 2.5 | 0.38 / 0.22 | 0.68 / 0.51 | 0.38 / 0.25 | 0.73 |

**Supplementary Table 9. Reconstruction of the whole distribution of sibling distances by number of pairs** (kernel family chosen by likelihood unless stated; for each estimator, median / worst of the nine kernels of the KS distance between the true and estimated distribution; 400 replicates per kernel; relative error of the median and 90th percentile of the distance).

| Pairs | Naive sample, KS | Frame-aware, family known, KS | Frame-aware, family chosen, KS | Median distance, relative error | 90th percentile, relative error |
|--:|:--|:--|:--|:--|:--|
| 4 | 0.486 / 0.566 | 0.213 / 0.238 | 0.257 / 0.301 | 0.54 | 0.65 / 0.96 |
| 10 | 0.382 / 0.484 | 0.135 / 0.171 | 0.179 / 0.196 | 0.37 | 0.55 / 0.76 |
| 20 | 0.334 / 0.460 | 0.095 / 0.130 | 0.131 / 0.150 | 0.27 | 0.46 / 0.65 |
| 50 | 0.310 / 0.464 | 0.066 / 0.088 | 0.084 / 0.101 | 0.23 | 0.32 / 0.65 |
| 100 | 0.293 / 0.461 | 0.047 / 0.064 | 0.059 / 0.072 | 0.16 | 0.22 / 0.62 |
| 200 | 0.282 / 0.463 | 0.034 / 0.044 | 0.039 / 0.059 | 0.12 | 0.16 / 0.60 |
| 400 | not run | 0.023 / 0.034 | 0.025 / 0.034 | 0.08 | 0.09 / 0.35 |
| 800 | not run | 0.017 / 0.026 | 0.018 / 0.026 | 0.06 | 0.06 / 0.27 |

**Supplementary Table 10. Sibling pairs needed to reconstruct the distribution** (smallest number of pairs on a monotone envelope of the simulated curves, per kernel, then median and worst of the nine kernels; KS, mean KS distance over replicates).

| Target | Estimator | Median kernel | Worst kernel | Kernels (of 9) not reached |
|:--|:--|--:|--:|--:|
| whole distribution, KS <= 0.10 | Frame-aware, family known | 19 | 38 | 0 |
| whole distribution, KS <= 0.10 | Frame-aware, family chosen | 40 | 52 | 0 |
| whole distribution, KS <= 0.10 | Naive | not reached by 800 | not reached by 800 | 9 |
| whole distribution, KS <= 0.05 | Frame-aware, family known | 89 | 170 | 0 |
| whole distribution, KS <= 0.05 | Frame-aware, family chosen | 126 | 245 | 0 |
| whole distribution, KS <= 0.05 | Naive | not reached by 800 | not reached by 800 | 9 |
| 90th percentile, relative RMSE <= 0.30 | Frame-aware, family known | 19 | 44 | 0 |
| 90th percentile, relative RMSE <= 0.30 | Frame-aware, family chosen | 59 | 649 | 0 |
| 90th percentile, relative RMSE <= 0.30 | Naive | 86 | not reached by 800 | 4 |

**Supplementary Table 11. Mosquitoes to genotype to reconstruct the distribution** (kernel family chosen by likelihood; 80% probability of reaching the number of pairs; IBD2 HMM recall $p_{\text{det}}$ = 0.88; population sizes are the *k* = 3 recall-adjusted 95% interval and point estimates).

| Target | Kernel case | Pairs | N = 35,000 | 100,000 | 102,000 | 116,000 | 175,000 | 496,000 |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| whole distribution, KS <= 0.10 | median kernel | 40 | 1,898 | 3,206 | 3,244 | 3,458 | 4,235 | 7,143 |
| whole distribution, KS <= 0.10 | worst kernel | 52 | 2,149 | 3,630 | 3,673 | 3,916 | 4,795 | 8,087 |
| whole distribution, KS <= 0.05 | median kernel | 126 | 3,284 | 5,547 | 5,613 | 5,983 | 7,328 | 12,358 |
| whole distribution, KS <= 0.05 | worst kernel | 245 | 4,534 | 7,659 | 7,750 | 8,262 | 10,118 | 17,065 |
| 90th percentile, relative RMSE <= 0.30 | median kernel | 59 | 2,282 | 3,855 | 3,900 | 4,158 | 5,092 | 8,588 |
| 90th percentile, relative RMSE <= 0.30 | worst kernel | 649 | 7,307 | 12,344 | 12,490 | 13,314 | 16,307 | 27,503 |

**Supplementary Table 12. Samples required for a target CV of the population-size estimate** (IBD2 HMM recall $p_{\text{det}}$ = 0.88; expected number of pairs: 9.9, 15.7, 29.2 and 104.1; solved from the exact distribution of $\hat N \propto 1/k$).

| Population size | CV 0.45 | CV 0.30 | CV 0.20 | CV 0.10 |
| :-- | :-- | :-- | :-- | :-- |
| 10,000 | 476 | 598 | 816 | 1,539 |
| 50,000 | 1,063 | 1,336 | 1,823 | 3,440 |
| 100,000 | 1,503 | 1,890 | 2,578 | 4,864 |
| 500,000 | 3,359 | 4,224 | 5,763 | 10,875 |

**Detection-error bias and interval coverage (population-size simulation).** With 836 samples at *N* = 100,000, three full-sibling pairs are expected under IBD2 calling, giving a CV near 0.6. Exact Poisson intervals achieve nominal coverage (0.93–0.95) once ~8 pairs are expected, and fail below ~2 expected pairs (where estimates conditioned on $k \ge 1$ are also biased low). Unadjusted estimates are biased high by approximately $1/p_{\text{det}}$ (median 1.33× truth for GRM + QC, recall 0.77; 1.43× for raw KING-robust), and raw KING-robust remains 0.69× truth after recall adjustment because artefact pairs persist. If half-siblings outnumber full siblings 3:1 (or 10:1) and each is misclassified as first degree with probability 0.133, the recall-adjusted estimate drops to 0.67× (or 0.37×) truth. Direct IBD2 calling eliminates this contamination in simulation (0/150 HS, 0/150 grandparent and 0/150 avuncular pairs called full siblings; Supplementary Note 7).

Applied to the AnoKin pairs, the observed 0.82 km mean for the three full-sibling pairs (0.81 km for all four) is an observable, edge-truncated mean. The frame-aware likelihood gives a true mean sibling distance of 0.86 km under a Gaussian kernel (95% interval 0.47-1.91 km for the three pairs; 0.47-1.56 km for all four), 1.30 km under exponential (0.45 to about 3.8 km), and at least 1.0 km if fat-tailed. The log-likelihoods differ by under 1.5, so the kernel is not identified, and AnoKin constrains the mean to roughly 0.5-1.9 km only if the kernel is Gaussian.

![](../results/fig_power_dispersal.png){width=100%}

**Supplementary Figure 7. Dispersal-kernel recovery in the AnoKin sampling frame.** Left: relative error of the naive mean sibling distance by number of pairs and kernel; middle: edge effect of the finite frame; right: kernel-family identification.

## Supplementary Note 7. Three-state diploid HMM (`IBD2`) validation

To call full siblings directly from `IBD2` segments without relying on fixed kinship thresholds or phasing, we used the three-state unphased diploid continuous-time HMM (`IBD0`, `IBD1`, `IBD2`) implemented as `helixx.ancibd_gp_ibd2` (`helixx` commit `cb8d690`; `scripts/call_ibd2_hmm.py`). Unlike the five-state dosage-collapsing `ancibd_gp` model, it retains the full `[P(0/0), P(0/1), P(1/1)]` diploid genotype posterior triple, enabling exact Mendelian `IBD1` and `IBD2` emission ratios under HWE with symmetric error smoothing (`error_rate = 0.002`) and dropout-aware Bayesian genotype posteriors ($\bar{D} = 0.09$). Segments were called with `post_thresh = 0.95`, `max_gap_cm = 0.75`, `min_cm = 8.0`, and `min_snps = 220` (`IBD2`: $P(\text{IBD2}) \ge 0.95$; `IBD1`: $P(\text{IBD1}) + P(\text{IBD2}) \ge 0.95$).

**Supplementary Table 13. Validation of `helixx.ancibd_gp_ibd2` on `ped-sim` pedigrees ($\bar{D} = 0.09$ dropout) and 464 Siaya Af1 whole genomes (107,416 pairs).**

| Dataset / relationship | True → called `IBD≥1` (median cM) | `IBD≥1` recall (Pearson *r*) | True → called `IBD2` (median cM) | `IBD2` recall (Pearson *r*) | Unrelated FP (`IBD1` / `IBD2`) |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `ped-sim` PO (*n* = 150) | 338.0 → 270.2 | 100% (n/a) | 0.0 → 0.0 | 0.0% | 0 / 0 (of 178,800) |
| `ped-sim` FS (*n* = 150) | 254.8 → 202.3 | 100% (0.926) | 76.0 → 56.2 | **88.0%** (0.946) | 0 / 0 (of 178,800) |
| `ped-sim` HS (*n* = 150) | 175.9 → 119.6 | 100% (0.905) | 0.0 → 0.0 | 0.0% | 0 / 0 (of 44,700) |
| `ped-sim` Grandparent (*n* = 150) | 167.3 → 119.9 | 98% (0.945) | 0.0 → 0.0 | 0.0% | 0 / 0 (of 100,575) |
| `ped-sim` Avuncular (*n* = 150) | 173.7 → 115.8 | 99% (0.928) | 0.0 → 0.0 | 0.0% | 0 / 0 (of 44,700) |
| `ped-sim` First cousin (*n* = 450) | 75.5 → 48.0 | 85% (0.924) | 0.0 → 0.0 | 0.0% | 0 / 0 (of 44,700) |
| Siaya WGS thinned ~35k (FS *n* = 171) | ρ = 0.969 vs win. | 100% | med. 88.6 (ρ = 0.960) | **100.0%** (1/23 non-FS) | 0 `IBD2` (of 107,222) |
| Siaya DArTseq-equivalent clean (FS *n* = 171) | ρ = 0.920 vs win. | 100% | med. 47.8 (ρ = 0.952) | **86.5%** (0/23 non-FS) | 0 `IBD2` (of 107,222) |
| Siaya DArTseq-equivalent $\bar{D} = 0.09$ (FS *n* = 171) | ρ = 0.900 vs win. | 100% | med. 45.2 (ρ = 0.950) | **84.8%** (0/23 non-FS) | 0 `IBD2` (of 107,222) |

In Siaya, 15 of 171 true full siblings (WGS window `IBD2 ≥ 0.02`) fell below the WGS KING-robust 0.177 threshold; `ancibd_gp_ibd2` on DArTseq-equivalent markers with $\bar{D} = 0.09$ dropout recovered 11 of these 15 pairs with zero non-FS or unrelated false positives.

![](../results/fig_ibd2_bench.png){width=100%}

**Supplementary Figure 8. Validation of the three-state diploid HMM (`helixx.ancibd_gp_ibd2`).** **a**, Called versus true total IBD length (cM) on `ped-sim` pedigrees under AnoKin-matched allelic dropout ($\bar{D} = 0.09$, Bayesian genotype posteriors). Zero false-positive `IBD2` calls occurred across 592,275 unrelated pairs and 1,050 non-FS related pairs. **b**, Real-data validation in 464 Kenyan *An. funestus* WGS samples (Siaya, 107,416 pairs): `IBD2` called from DArTseq-equivalent sites with simulated $\bar{D} = 0.09$ dropout versus thinned WGS (~35k SNPs), coloured by WGS-defined full-sibling status (`IBD2 ≥ 0.02`, *n* = 171) and WGS KING-robust threshold (`0.177`). Eleven of 15 true full siblings missed by KING-robust (`< 0.177`, amber triangles) are recovered, with zero non-FS or unrelated false positives.

**Inversion overlap in AnoKin.** Across all 349,030 AnoKin pairs (3.97 s runtime), `ancibd_gp_ibd2` called 1,055 `IBD1` segments and 7 `IBD2` segments (the latter confined to 3 pairs). Among unrelated pairs, 96.9% (955/986) of `IBD1` segments overlapped the six published inversions (`2Rt`, `2Ra`, `2Rh`, `3Ra`, `3Rb`, `3La`), so `IBD1` alone cannot be interpreted outside inversion masks. For the 7 `IBD2` segments: **FS3** (`ep0000846123 × ep0000915455`: `2RL` 42.7–49.4 Mb, 10.5 cM, 6.7 Mb non-inversion; `3RL` 0.2–19.3 Mb, 43.0 cM, 9.1 Mb non-inversion); **FS2** (`ep0000914830 × ep0000915332`: `3RL` 0.2–4.8 Mb, 10.3 cM, 2.0 Mb non-inversion; `3RL` 5.3–20.9 Mb, 35.0 cM, 8.7 Mb non-inversion; `IBS2 = 0.987`, 1 opposite homozygote in 1,238 markers); and **FS1** (`ep0000915423 × ep0000916899`: `2RL` 26.5–31.6 Mb [8.0 cM], 32.3–37.5 Mb [8.1 cM]; `3RL` 5.6–11.8 Mb [13.9 cM]; these three 8 cM calls overlap `2Ra`/`2Rh`/`3Ra`, while the pair's broader `IBD2` posterior track reaches mean `P(IBD2) = 0.466` on `2RL` and `0.180` on `3RL`, and calls 47.5 cM at `min_cm = 4`).

# References

1. Wondji, C. S. et al. An integrated genetic and physical map for the malaria vector *Anopheles funestus*. *Genetics* **171**, 1779–1787 (2005). https://doi.org/10.1534/genetics.105.044800
2. Wondji, C. S. et al. Mapping a quantitative trait locus (QTL) conferring pyrethroid resistance in the African malaria vector *Anopheles funestus*. *BMC Genomics* **8**, 34 (2007). https://doi.org/10.1186/1471-2164-8-34
3. Boddé, M. et al. Genomic diversity of the African malaria vector *Anopheles funestus*. *Science* **389**, eadu3596 (2025). https://doi.org/10.1126/science.adu3596
4. Dodds, K. G. et al. Construction of relatedness matrices using genotyping-by-sequencing data. *BMC Genomics* **16**, 1047 (2015). https://doi.org/10.1186/s12864-015-2252-3
5. Attard, C. R. M., Beheregaray, L. B. & Möller, L. M. Genotyping-by-sequencing for estimating relatedness in nonmodel organisms: avoiding the trap of precise bias. *Mol. Ecol. Resour.* **18**, 381–390 (2018). https://doi.org/10.1111/1755-0998.12739
6. Dou, J. et al. Estimation of kinship coefficient in structured and admixed populations using sparse sequencing data. *PLoS Genet.* **13**, e1007021 (2017). https://doi.org/10.1371/journal.pgen.1007021
