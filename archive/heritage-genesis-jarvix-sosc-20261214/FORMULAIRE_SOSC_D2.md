# Formulaire SOSC/D2 — transcription des relations fournies le 14 décembre 2026

Archive historique : les coefficients et résultats empiriques ci-dessous sont rapportés, non validés par cette archive. Voir audits/03-sosc/report.md pour les contre-exemples. Ne pas importer automatiquement dans le moteur.

## SVD
r_eff=(Σs_i²)²/Σs_i⁴ ; r_eff_norm=r_eff/min(N,M).
A_w=mean(s_i²)/s_1² ; A_w_log=min(log(10 A_w+1)/log(100),1).
SC=Σs_i²/s_1² ; SC_norm=min(SC/50,1).
β=-d log P(f)/d log f ; P(f)∝1/f^β.
Interprétations historiques : rang effectif élevé robuste, attention fragile, β≈2 critique. À tester.
Correction : A_w∈[1/m,1] pour matrice non nulle ; SC=m A_w. L'anisotropie annoncée 100–500 est incompatible avec cette définition. Rang algébrique plein ≠ rang effectif maximal.

## QR
QR=0.4(1-r_eff_norm)+0.3 A_w_log+0.3 SC_norm.
Seuils historiques : <0.60 INT4/NVFP4 ; <0.80 INT8/FP8 ; ≥0.80 FP16/BF16.
R² rapportés : 0.71 multivarié ; -0.08 A_w seul. Pourcentages annoncés 80/15/5. Calibration non fournie.

## K-Class
K=d/√N, d degré moyen ; d∝N^α ; η=α-0.5.
Classes rapportées : biologique 0.14±0.09 (CV66%), ESN 1.69±1.16 (CV69%), neuromorphique 6.27±3.07 (CV49%).
K→Energy r=0.86 ; K→Info r=0.006. À reproduire avec données originales.

## TIN
ΔMSE=w_OSI OSI+w_MC MC+w_TTI TTI+ε.
TIN=softmax(|w_OSI|,|w_MC|,|w_TTI|).
R_OSI>0.5 amplification (Lorenz R²=0.99) ; R_MC>0.5 mémoire (NARMA10 R²=0.97) ; R_TTI>0.5 temporel (Mackey τ=100 R²>0.96).
OSI_t=||W x_t||/(|ρ-ρ_c|+ε) ; OSI_std=std(OSI_t). Gain Δr=+0.42 rapporté après calibration ρ_c.
MC=Σ_{k=1..50} corr²(u(t-k),W_out x(t)).
TTI(τ)=I(X_t;X_{t-τ}), estimation par mutual_info_score sur données discrétisées.
Corrections : standardiser les variables, séparer readouts par délai et test, éviter fuite temporelle ; TTI n'est pas transfert causal.

## D2 (LLM, hors moteur autonome)
quant_risk=0.79 r_eff+0.13 α_w+0.08 SC.
R²=0.71 rapporté Qwen/OPT ; échec GPT2/Pythia/BLOOM.
Seuils <1.2 NVFP4 ; <1.6 INT8 ; <2 FP8 ; ≥2 FP16.
log σ_i=-(α_HT/2) log i+C ; α_HT=-2 slope. Attention 1.33, MLP 0.54 rapportés.
Autre heuristique citée : 0.6(1-r_eff_norm)+0.4 min(α_w/100,1), non validée. Ne pas mélanger ces versions.

## RhoNorm
W'=W ρ_target/ρ(W), pour ρ(W)>0. Rayon spectral exact en arithmétique exacte.
K→ρ r=0.94 sans normalisation ; r=0.00 avec, rapporté.

## Efficacité SOSC
Efficiency=MC TTI exp(-|β-2|)/(K C_ρ+r_eff), C_ρ=1/(|ρ-1|+ε).
I=MC^a ITI^b Φ(β) ; C=K^γ r_eff^δ C_ρ^ε ; coefficients f(TIN,η,Ω).
ITI/TTI et ε doivent être explicités ; contrôler les unités, les singularités et la validation hors entraînement.

## Sources à retrouver (non incluses dans cette livraison)
SOSC_v4 : SOSC_D2_UNIFIED.py, SOSC_Layer_Optimizer.py, SOSC_SnapKV_Pruner.py, SOSC_measure.py, SOSC_eta.py, K_class.py, beta_llm.py, SOSC_cross.py, proofs.py.
Résultats : output_e1, output_e3, output_lif, output_pruner, output_profiler, output_unified.
Rapports : BILAN_FINAL.md, PUBLICATION_CORE.md, CROSS_REFERENCE_FINALE.md, CROSS_REFERENCE_INTEGRALE.md, CHALLENGE_LITTERATURE.md, VALIDATION_LITTERATURE.md, D2_VS_LITTERATURE.md, D2_SOSC_CROSS.md, TABLEAU_FINAL_HYPOTHESES.md, FONCTIONS_POUR_REFUTEES.md, HYPOTHESES_REFUTEES_MAIS_UTILES.md, LES_7_ABANDONNES_ENCORE_UTILES.md, REVUE_EXTERNE.md, NOYAU_PUBLIABLE.md, SOSC_CORE.md, SOSC_DIFF.md, FORMULAIRE_COMPLET.md, SYNTHESE_FINALE.md.
Commandes historiques : python SOSC_D2_UNIFIED.py --model Qwen/Qwen2.5-1.5B --gpu rtx4090 --fast --dynamic ; python SOSC_measure.py ; python K_class.py ; python SOSC_eta.py.
Références fournies, non revérifiées ici :
https://arxiv.org/html/2602.00969v1
https://arxiv.org/html/2511.11663v2
https://arxiv.org/html/2503.01901v1
https://aws.amazon.com/blogs/machine-learning/deploying-quantized-models-on-amazon-sagemaker-ai-with-unsloth/
https://arxiv.org/html/2412.14363v1
https://github.com/Dynamis-Labs/spectralquant
https://forums.developer.nvidia.com/t/gguf-quantizer-independently-fingerprints-the-universal-depth-layout/376424

Pistes historiques : svds/Lanczos, validation GGUF, justification par couche, capacité matérielle, calibration quantification→PPL, rotation Hadamard, propagation d'erreur. Aucun gain nouveau démontré.
