# Numerical checks of the analysis

These scripts check the results of Section 3 of the thesis "Distributed Training under Packet Loss".
The thesis states the outcome in one paragraph. The full tables are in the supplement
[`verification.pdf`](verification.pdf) (source: `verification.tex`). The scripts need only Python 3.8+
and NumPy and use fixed random seeds, so every run reproduces the stored output exactly.

| Script | What it checks | Stored output |
|---|---|---|
| `appendix_checks.py` | Parts A1 to A6, see below (about 4 minutes) | `appendix_checks_output.txt` |
| `fritchman_check.py` | Corollary 3.5 for a three-state Fritchman chain (error states that lose every broadcast) | `fritchman_check_output.txt` |
| `ge_predictions.py` | Corollary 3.5 for the Gilbert-Elliott channel of the experiments: predicted staleness age and drift | `ge_predictions_output.txt` |
| `bf16_momentum_check.py` | Model of bf16 rounding of the replicas under momentum updates (explains the late-training drift) | `bf16_momentum_check_output.txt` |
| `adamw_bound_check.py` | The bound on the update size in Assumption A3 for AdamW (Appendix A, "Update size under AdamW"): the Adam step is at most 1.165 per coordinate, the weights stay below max(starting value, 11.65), and the root-mean-square of every coordinate of the update is at most 2.332 times the peak learning rate for the random initialization. Standard library only | `adamw_bound_check_output.txt` |

One more check, `drop_log_mirror.py`, is in the simulator repository
([`tools/packet_loss_validation/`](https://github.com/eweintra38/Megatron-LM-PacketLoss/tree/main/tools/packet_loss_validation) on its main branch).
It mirrors the simulator's measurement logging in NumPy and tests the estimators, not a result of Section 3.

Run a script with `python <script>.py`. `appendix_checks.py` also accepts part names, for example
`python appendix_checks.py A1 A5`.

## Parts of `appendix_checks.py`

| Part | Method | Thesis result |
|---|---|---|
| A1 | Exact enumeration of all delivery patterns, p = 2/5, t = 1..8, rational arithmetic | Theorem 3.1 at finite t (the two expressions in its proof) and the bounds of Corollary 3.4 |
| A2 | Monte Carlo, 200,000 runs, steady state, with uncorrelated, constant, mixed and momentum updates | Limits of Theorem 3.1, bounds of Corollary 3.4, Lemma 3.2 with the window formula for correlated updates |
| A3 | Monte Carlo, 2,000,000 samples, N = 8 | Corollary 3.6: weights, unbiasedness, variance, also with losses correlated across senders |
| A4 | Full protocol, steps (1) to (4), SGD on least squares | Corollary 3.7, the decoupling in Assumption A3, drift does not grow with time |
| A5 | Gilbert-Elliott across iterations, bursts within an iteration with and without interleaving | Theorem 3.3, Corollary 3.5, the interleaving remark of Section 3.2 |
| A6 | Shard-level against packet-level loss | Loss granularity paragraph of Section 3 |

## Labels in the stored output

`appendix_checks.py` prints labels in the numbering of an earlier draft. They correspond to the thesis as follows.

| Label in the output | Result in the thesis |
|---|---|
| (ii) | Theorem 3.1(ii), two copies, uncorrelated updates |
| (i) | Corollary 3.4(ii), two copies, arbitrary updates |
| (iii) | Theorem 3.1(i) for uncorrelated updates, Corollary 3.4(i) for arbitrary updates |
| Thm 3.4 | Theorem 3.3 |
| Cor 3.6 | Corollary 3.6(iii) with losses correlated across senders |
| bound1, bound2 | The two bounds of Corollary 3.7 |
