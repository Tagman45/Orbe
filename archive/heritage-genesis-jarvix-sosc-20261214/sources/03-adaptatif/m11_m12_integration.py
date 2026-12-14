#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX v7.0 — NPU + FASTFLOW + LLM INTEGRATION                              ║
║  Intégration M11-M12 depuis GENESIS-X v16.4                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

M11 : NPU Support (AMD Ryzen AI XDNA2)
M12 : FastFlow + LLM (Dale Attention)

Usage :
    python -m npu.npu_info_display  # Afficher info NPU
    python -m llm.dale_fastflow_runner  # Lancer LLM avec Dale
"""

import sys
import os
from pathlib import Path

# Ajouter JARVIX au path
JARVIX_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(JARVIX_ROOT))

print("\n" + "="*80)
print("  JARVIX v7.0 — M11-M12 INTEGRATION")
print("="*80 + "\n")

# ═══════════════════════════════════════════════════════════════════════════════
# M11 : NPU SUPPORT
# ═══════════════════════════════════════════════════════════════════════════════

print("M11 : NPU SUPPORT (AMD Ryzen AI XDNA2)")
print("-"*80)

try:
    import onnxruntime as ort
    
    # Vérifier NPU
    available_providers = ort.get_available_providers()
    print(f"  ONNX Runtime providers : {available_providers}")
    
    npu_available = 'VitisAIExecutionProvider' in available_providers or \
                    'DirectMLExecutionProvider' in available_providers
    
    if npu_available:
        print("  [OK] NPU détectée !")
    else:
        print("  [WARN] NPU non détectée (CPU fallback)")
        
except ImportError:
    print("  [WARN] onnxruntime non installé")
    print("  Installation : pip install onnxruntime-directml")
    npu_available = False

print()

# ═══════════════════════════════════════════════════════════════════════════════
# M12 : FASTFLOW + LLM
# ═══════════════════════════════════════════════════════════════════════════════

print("M12 : FASTFLOW + LLM (Dale Attention)")
print("-"*80)

try:
    # Just check if files exist, don't import heavy dependencies
    from pathlib import Path
    llm_dir = JARVIX_ROOT / "llm"
    
    if llm_dir.exists():
        files = list(llm_dir.glob("*.py"))
        print(f"  [OK] Modules FastFlow présents ({len(files)} fichiers)")
        
        # Vérifier modèle GGUF
        model_paths = [
            JARVIX_ROOT / "llm" / "qwen2.5-coder-0.5b.gguf",
            JARVIX_ROOT.parent / "linux snn" / "GENESIS_v11_1" / "llm" / "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
        ]
        
        model_found = None
        for path in model_paths:
            if path.exists():
                model_found = path
                break
        
        if model_found:
            print(f"  [OK] Modèle GGUF trouvé : {model_found.name}")
            fastflow_available = True
        else:
            print("  [WARN] Modèle GGUF non trouvé")
            print("  Télécharger : qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
            fastflow_available = False
    else:
        print("  [WARN] Dossier llm/ non trouvé")
        fastflow_available = False
        
except Exception as e:
    print(f"  [WARN] Error: {e}")
    fastflow_available = False

print()

# ═══════════════════════════════════════════════════════════════════════════════
# RÉSUMÉ
# ═══════════════════════════════════════════════════════════════════════════════

print("="*80)
print("  RÉSUMÉ M11-M12")
print("="*80)
print(f"  M11 (NPU)        : {'[OK]' if npu_available else '[WARN]'} {'Disponible' if npu_available else 'Documentation seulement'}")
print(f"  M12 (FastFlow)   : {'[OK]' if fastflow_available else '[WARN]'} {'Disponible' if fastflow_available else 'Documentation seulement'}")
print("="*80 + "\n")

# ═══════════════════════════════════════════════════════════════════════════════
# COMMANDES
# ═══════════════════════════════════════════════════════════════════════════════

print("COMMANDES DISPONIBLES :")
print("-"*80)
print("  1. Afficher info NPU :")
print("     python -m npu.npu_info_display")
print()
print("  2. Lancer FastFlow + LLM :")
print("     python -m llm.dale_fastflow_runner")
print()
print("  3. Test intégration :")
print("     python -m llm.llm_integration")
print()
print("  4. Documentation :")
print("     docs/NPU_FASTFLOW_GUIDE.md (869 lignes)")
print("     docs/DALE_FASTFLOW_DOCUMENTATION.md (344 lignes)")
print("     docs/LM_STUDIO_GUIDE.md (214 lignes)")
print("="*80 + "\n")

input("Appuyez sur Entrée pour quitter...")
