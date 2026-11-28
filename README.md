# Distributed Training under Packet Loss

Material accompanying the thesis *Distributed Training under Packet Loss*
(Erez Weintraub, Ron Banner, Ariel Orda).

The thesis studies data-parallel training with a sharded optimizer when messages between workers
can be lost. Each shard owner averages the gradient pieces that arrive, and a worker that misses a
parameter broadcast keeps its previous copy. The thesis proves that lost gradient pieces leave the
aggregated gradient unbiased when the replicas agree and increase its variance by at most about
1/(1-p), and that the drift between replicas caused by lost broadcasts stays bounded throughout
training. It then tests these results by training LLaMA-style models with 134M to 1.16B parameters
in Megatron-LM on Gaudi 3 accelerators with simulated packet loss.

## Contents

| Folder | What it holds | Thesis part |
|---|---|---|
| `numerical-verification/` | NumPy scripts that check every result of the analysis, their stored output, and a supplement with the detailed tables (`verification.pdf`) | Section 3 |
| `experiments/` | How the training runs were made, the results of all 147 runs (`experiments.csv`), and a supplement with all experiments, tables and figures (`additional-results.pdf`) | Sections 4 and 5 |
| `megatron/` | Megatron-LM with the packet-loss simulator, at the commit used for all runs | Section 4 |

`megatron/` is a git submodule that points to
[eweintra38/Megatron-LM-PacketLoss](https://github.com/eweintra38/Megatron-LM-PacketLoss) at commit
`ea9b0c3`. The simulator is documented there in `PACKET_LOSS.md`.

## Getting the material

The scripts in `numerical-verification/` need only Python 3.8+ and NumPy:

```bash
git clone https://github.com/eweintra38/distributed-training-under-packet-loss
cd distributed-training-under-packet-loss/numerical-verification
python appendix_checks.py
```

To fetch the Megatron-LM code as well, clone with `--recurse-submodules`. On Windows, follow the
section "Cloning on Windows" of `PACKET_LOSS.md` in the simulator repository.
