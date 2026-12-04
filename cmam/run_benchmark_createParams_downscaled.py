import numpy as np
import sys
import os
from multiarea_model import MultiAreaModel
from start_jobs import start_job # create parameter folders
from params import params
from config import base_path

num_processes = int(sys.argv[1])
local_num_threads = int(sys.argv[2])
t_sim = float(sys.argv[3])
rng_seed = int(sys.argv[4])
data_path = sys.argv[5]
label = sys.argv[6]
record_spikes = sys.argv[7].lower() in ("true", "1", "yes")
Q = int(sys.argv[8])
# Optional: connection rule for the clusters (see default_params.py)
connection_rule = sys.argv[9] if len(sys.argv) > 9 else 'fixed_total_number'

sim_params = {'num_processes': num_processes,
              'local_num_threads': local_num_threads,
              'recording_dict': {'record_vm': False},
              't_sim': t_sim,
              'rng_seed': rng_seed 
              }

if not record_spikes:
    sim_params['recording_dict']['areas_recorded'] = []

os.makedirs(os.path.join(data_path, label), exist_ok=True)

network_params = params(Q, connection_rule)

for net_params in network_params:
    # Downscale the network so that it can run on a laptop
    net_params.update({'N_scaling': 0.005,
                       'K_scaling': 0.005,
                       'fullscale_rates': os.path.join(base_path, 'tests/fullscale_rates.json')
                       })
    M = MultiAreaModel(net_params,
                       simulation=True,
                       sim_spec=sim_params,
                       theory=False,
                       analysis=False,
                       data_path=data_path,
                       data_folder_hash=label)

print("M.label: ", M.label)
print("M.simulation.label: ", M.simulation.label)

start_job(M.simulation.label, data_path, data_folder_hash=label)
