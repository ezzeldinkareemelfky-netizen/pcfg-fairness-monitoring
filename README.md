# Detection-Theoretic Fairness Monitoring (PCFG)

Official code, evaluation scripts, and artifacts for:
**Detection-Theoretic Fairness Monitoring: How Missed Detections and False-Alarm Suppression Erode Autonomous AI Guardrails**

## Quick Reproduction
1. **Live 10-Minute Defense Demo (CPU, 0s, offline):**
   ```bash
   python3 demo_live_10min.py
   ```
2. **Magnitude-$P_d$, Silent Breach Rate (SBR) & Monte Carlo $\text{ARL}_0$:**
   ```bash
   python3 exp_v16_metrics.py
   ```
3. **Improved $\mathcal{V}_{\text{fact}}^+$ Utility Recovery:**
   ```bash
   python3 exp_vfact_improved.py
   ```
4. **Tier-2 Second-Model & Independent LLM-Judge Validation (Colab T4 GPU):**
   ```bash
   python3 colab_tier2_validation.py --model_id Qwen/Qwen2.5-3B-Instruct
   ```
