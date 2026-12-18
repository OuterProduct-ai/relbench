"""Train one config: python train.py config/<db>__<task>/<role>.toml [cluster_sweep.py options]

cluster_sweep.py's remote run, detached: creates an 8xH100 TrainingCluster and submits a driver Run that trains every
seed of the config on it, on its [run] dataset (and, for a refit, its max_updates), uploads results/<name>/<driver run>/
to the Volume relbench-cluster-sweeps and deletes the cluster.
"""

import sys

import cluster_sweep

sys.argv[1:1] = ["run"]
sys.argv += ["--remote", "--detach"]
cluster_sweep.main()
