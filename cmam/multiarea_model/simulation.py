
"""
multiarea_model
==============

Simulation class of the multi-area model of macaque visual vortex by
Schmidt et al. (2018).


Classes
-------
Simulation : Loads a parameter file that specifies simulation
parameters for a simulation of the instance of the model. A simulation
is identified by a unique hash label.

"""

import json
import nest
import numpy as np
import os
import pprint
import shutil
import time
import math
import pickle

from .analysis_helpers import _load_npy_to_dict, model_iter
from config import base_path, data_path
from copy import deepcopy
from .default_params import nested_update, sim_params
from .default_params import check_custom_params, network_params, complete_area_list 
from dicthash import dicthash
from .multiarea_helpers import extract_area_dict, create_vector_mask
try:
    from .sumatra_helpers import register_runtime
    sumatra_found = True
except ImportError:
    sumatra_found = False

class Simulation:
    def __init__(self, network, sim_spec, network_spec, data_folder_hash):
        """
        Simulation class.
        An instance of the simulation class with the given parameters.
        Can be created as a member class of a multiarea_model instance
        or standalone.

        Parameters
        ----------
        network : multiarea_model
            An instance of the multiarea_model class that specifies
            the network to be simulated.
        params : dict
            custom simulation parameters that overwrite the
            default parameters defined in default_params.py
        """
        self.data_folder_hash = data_folder_hash
        self.params = deepcopy(sim_params)
        if isinstance(sim_spec, dict):
            self.custom_params = sim_spec
        else:
            fn = os.path.join(data_path,
                              sim_spec,
                              '_'.join(('custom_params',
                                        sim_spec)))

            # =================================================================
            # ================== Parallel reading in of data ==================
            # =================================================================
            with open(fn, 'r') as f:
                self.custom_params = json.load(f)['sim_params']

        self.params = nested_update(self.params, self.custom_params)
        
        self.network = network
        self.label = dicthash.generate_hash_from_dict({'params': self.params,
                                                       'network_label': self.network.label})
        print("Simulation label: {}".format(self.label))

        self.areas_simulated = self.params['areas_simulated']
        self.areas_recorded = self.params['recording_dict']['areas_recorded']
        self.T = self.params['t_sim']
        self.pre_T = self.params['t_presim']

        self.data_dir = os.path.join(data_path, self.data_folder_hash)
        if nest.Rank() == 0:
            try:
                os.makedirs(os.path.join(self.data_dir, 'recordings'))
            except OSError:
                pass
            self.copy_files()
            print("Copied files.")
            d = {'sim_params': self.custom_params,
                 'network_params': self.network.custom_params,
                 'network_label': self.network.label}
            with open(os.path.join(self.data_dir,
                                   'custom_params'), 'w') as f:
                json.dump(d, f)
            print("Initialized simulation class.")
            self.dump()

    def __eq__(self, other):
        # Two simulations are equal if the simulation parameters and
        # the simulated networks are equal.
        return self.label == other.label

    def __hash__(self):
        return hash(self.label)

    def __str__(self):
        s = "Simulation {} of network {} with parameters:".format(self.label, self.network.label)
        s += pprint.pformat(self.params, width=1)
        return s

    def dump(self):
        """Dump all data. If the first does not exist, then all others cannot exist."""
        fn = os.path.join(self.data_dir, 'W.pkl')
        if not os.path.isfile(fn):
            for name in ['W', 'W_sd', 'K', 'N', 'synapses', 'rates', 'J', 'add_DC_drive']:
                        obj = getattr(self.network, name)
                        if hasattr(obj, "to_dict"):
                            obj = obj.to_dict()
                        with open(os.path.join(self.data_dir, f'{name}.pkl'), 'wb') as f:
                            pickle.dump(obj, f)

    def copy_files(self):
        """
        Copy all relevant files for the simulation to its data directory.
        """
        files = [os.path.join('multiarea_model',
                              'data_multiarea',
                              'Model.py'),
                 os.path.join('multiarea_model',
                              'data_multiarea',
                              'VisualCortex_Data.py'),
                 os.path.join('multiarea_model',
                              'multiarea_model.py'),
                 os.path.join('multiarea_model',
                              'simulation.py'),
                 os.path.join('multiarea_model',
                              'default_params.py'),]
        if self.network.params['connection_params']['replace_cc_input_source'] is not None:
            fs = self.network.params['connection_params']['replace_cc_input_source']
            if '.json' in fs:
                files.append(fs)
            else:  # Assume that the cc input is stored in one npy file per population
                fn_iter = model_iter(mode='single', areas=self.network.area_list)
                for it in fn_iter:
                    fp_it = (fs,) + it
                    fp_ = '{}.npy'.format('-'.join(fp_it))
                    files.append(fp_)
        for f in files:
            shutil.copy2(os.path.join(base_path, f),
                         self.data_dir)

    def prepare(self):
        """
        Prepare NEST Kernel.
        """
        nest.ResetKernel()
        rng_seed = self.params['rng_seed']
        num_processes = int(self.params['num_processes'])
        local_num_threads = self.params['local_num_threads']
        vp = num_processes * local_num_threads
        nest.SetKernelStatus({'resolution': self.params['dt'],
                              'total_num_virtual_procs': vp,
                              'overwrite_files': True,
                              'data_path': os.path.join(self.data_dir, 'recordings'),
                              'print_time': False,                      
                              'rng_seed': rng_seed})
        nest.SetDefaults(self.network.params['neuron_params']['neuron_model'],
                         self.network.params['neuron_params']['single_neuron_dict'])
    
    def create_recording_devices(self):
        """
        Create devices for all populations. Depending on the
        configuration, this will create:
        - spike detector
        - voltmeter
        """
        try:
            self.spike_detector = nest.Create('spike_recorder')
        except:
            self.spike_detector = nest.Create('spike_detector')
        status_dict = deepcopy(self.params['recording_dict']['spike_dict'])
        label = '-'.join((self.label,
                          status_dict['label']))
        status_dict.update({'label': label})
        nest.SetStatus(self.spike_detector, status_dict)

        if self.params['recording_dict']['record_vm']:
            self.voltmeter = nest.Create('voltmeter')
            status_dict = self.params['recording_dict']['vm_dict']
            label = '-'.join((self.label,
                              status_dict['label']))
            status_dict.update({'label': label})
            nest.SetStatus(self.voltmeter, status_dict)

    def create_areas(self):
        """
        Create all areas with their populations and internal connections.
        """
        self.areas = []
        for area_name in self.areas_simulated:
            a = Area(self, self.network, area_name)
            self.areas.append(a)
            print("Memory after {0} : {1:.2f} MB".format(area_name, self.memory() / 1024.))

    def create_stimulation(self):
        """
        Create all stimulations.
        """
        for area in self.areas:
            area.connect_microstimulation()
            print("Memory after {0} : {1:.2f} MB".format(area.name, self.memory() / 1024.))

    def create_cluster_stimulation(self):
        """
        Create all stimulations.
        """
        for area in self.areas:
            area.connect_cluster_stimulation()
            print("Memory after {0} : {1:.2f} MB".format(area.name, self.memory() / 1024.))

    def create_pulvinar_stimulation(self):
        """
        Create all stimulations.
        """
        for area in self.areas:
            area.connect_pulvinar_stimulation()
            print("Memory after {0} : {1:.2f} MB".format(area.name, self.memory() / 1024.))

    def cortico_cortical_input(self):
        """
        Create connections between areas.
        """
        replace_cc = self.network.params['connection_params']['replace_cc']
        replace_non_simulated_areas = self.network.params['connection_params'][
            'replace_non_simulated_areas']
        if self.network.params['connection_params']['replace_cc_input_source'] is None:
            replace_cc_input_source = None
        else:
            replace_cc_input_source = os.path.join(self.data_dir,
                                                   self.network.params['connection_params'][
                                                       'replace_cc_input_source'])

        if not replace_cc and set(self.areas_simulated) != set(self.network.area_list):
            if replace_non_simulated_areas == 'het_current_nonstat':
                fn_iter = model_iter(mode='single', areas=self.network.area_list)
                non_simulated_cc_input = _load_npy_to_dict(replace_cc_input_source, fn_iter)
            elif replace_non_simulated_areas == 'het_poisson_stat':
                fn = self.network.params['connection_params']['replace_cc_input_source']
                with open(fn, 'r') as f:
                    non_simulated_cc_input = json.load(f)
            elif replace_non_simulated_areas == 'hom_poisson_stat':
                non_simulated_cc_input = {source_area_name:
                                          {source_pop:
                                           self.network.params['input_params']['rate_ext']
                                           for source_pop in
                                           self.network.structure[source_area_name]}
                                          for source_area_name in self.network.area_list}
            else:
                raise KeyError("Please define a valid method to"
                               " replace non-simulated areas.")

        if replace_cc == 'het_current_nonstat':
            fn_iter = model_iter(mode='single', areas=self.network.area_list)
            cc_input = _load_npy_to_dict(replace_cc_input_source, fn_iter)
        elif replace_cc == 'het_poisson_stat':
            with open(self.network.params['connection_params'][
                    'replace_cc_input_source'], 'r') as f:
                cc_input = json.load(f)
        elif replace_cc == 'hom_poisson_stat':
            cc_input = {source_area_name:
                        {source_pop:
                         self.network.params['input_params']['rate_ext']
                         for source_pop in
                         self.network.structure[source_area_name]}
                        for source_area_name in self.network.area_list}

        # Connections between simulated areas are not replaced
        if not replace_cc:
            for target_area in self.areas:
                # Loop source area though complete list of areas
                for source_area_name in self.network.area_list:
                    if target_area.name != source_area_name:
                        # If source_area is part of the simulated network,
                        # connect it to target_area
                        if source_area_name in self.areas:
                            source_area = self.areas[self.areas.index(source_area_name)]
                            connect(self,
                                    target_area,
                                    source_area)
                        # Else, replace the input from source_area with the
                        # chosen method
                        else:
                            target_area.create_additional_input(replace_non_simulated_areas,
                                                                source_area_name,
                                                                non_simulated_cc_input[
                                                                    source_area_name])
        # Connections between all simulated areas are replaced
        else:
            for target_area in self.areas:
                for source_area in self.areas:
                    if source_area != target_area:
                        target_area.create_additional_input(replace_cc,
                                                            source_area.name,
                                                            cc_input[source_area.name])

    def simulate(self):
        """
        Create the network and execute simulation.
        Record used memory and wallclock time.
        """

        t0 = time.time()
        self.base_memory = self.memory()
        self.prepare()
        t1 = time.time()
        self.time_kernel_prepare = t1 - t0
        print("Prepared simulation in {0:.2f} seconds.".format(self.time_kernel_prepare))

        self.create_recording_devices()
        self.create_areas()
        t2 = time.time()
        self.time_network_local = t2 - t1
        print("Created areas and internal connections in {0:.2f} seconds.".format(
            self.time_network_local))
        
        print(f"nest.resolution = {nest.resolution}")
        print(f"self.params['dt'] = {self.params['dt']}")

        self.cortico_cortical_input()
        t3 = time.time()
        self.time_network_global = t3 - t2
        print("Created cortico-cortical connections in {0:.2f} seconds.".format(
            self.time_network_global))

        # Stimulates only one cluster of an area
        self.create_cluster_stimulation()
        t4 = time.time()
        self.time_create_cluster_stimulation = t4 - t3
        print("Created cluster stimulations in {0:.2f} seconds.".format(
            self.time_create_cluster_stimulation))

        self.network_memory = self.memory()
        print(f'Calls to connect: {connect.call_counter}')
        print(f'Number of synapses: {connect.synapse_counter}')

        self.save_network_gids()
        self.save_cluster_stim_gids()

        print("Network size:", nest.GetKernelStatus('network_size'))
        print("Saved network in {0:2f} seconds.".format(time.time() - t4))
        
        t5 = time.time()
        nest.Prepare()
        self.time_network_prepare = time.time() - t5
        print("Preparation took {0:.2f} seconds.".format(self.time_network_prepare))
        
        t6 = time.time()
        nest.Run(self.pre_T)
        self.time_presimulate = time.time() - t6
        print("Presimulated network in {0:.2f} seconds.".format(self.time_presimulate))
        self.intermediate_kernel_status = nest.kernel_status

        t7 = time.time()
        nest.Run(self.T)
        self.time_simulate = time.time() - t7
        
        self.total_memory = self.memory()
        print("Simulated network in {0:.2f} seconds.".format(self.time_simulate))
        self.logging()

    def memory(self):
        """
        Use NEST's memory wrapper function to record used memory.
        """
        return nest.memory_size 
    
    def logging(self):
        """
        Write runtime and memory for all MPI processes to file.
        """

        d = {'py_time_kernel_prepare': self.time_kernel_prepare,
             'py_time_network_local': self.time_network_local,
             'py_time_network_global': self.time_network_global,
             'py_time_presimulate': self.time_presimulate,
             'py_time_network_prepare': self.time_network_prepare,
             'py_time_simulate': self.time_simulate,
             'py_time_create_cluster_stimulation': self.time_create_cluster_stimulation,
             'base_memory': self.base_memory,
             'network_memory': self.network_memory,
             'total_memory': self.total_memory}

        final_kernel_status = nest.kernel_status
        d.update(final_kernel_status)

        # Subtract timer information from presimulation period
        presim_timers = ['time_collocate_spike_data', 'time_communicate_spike_data', 'time_deliver_secondary_data', 'time_deliver_spike_data', 'time_gather_secondary_data', 'time_gather_spike_data', 'time_omp_synchronization_simulation', 'time_mpi_synchronization', 'time_simulate', 'time_update']
        presim_timers.extend([timer + '_cpu' for timer in presim_timers])
        other_timers = ['time_communicate_prepare', 'time_communicate_target_data', 'time_construction_connect', 'time_construction_create', 'time_gather_target_data', 'time_omp_synchronization_construction']
        other_timers.extend([timer + '_cpu' for timer in other_timers])

        for timer in presim_timers:
            try:
                try:   
                    timer_array = tuple(d[timer][tid] - self.intermediate_kernel_status[timer][tid] for tid in range(len(d[timer])))
                    d[timer] = timer_array[0]
                    d[timer + "_max"] = max(timer_array)
                    d[timer + "_min"] = min(timer_array)
                    d[timer + "_mean"] = np.mean(timer_array)
                    d[timer + "_all"] = timer_array
                    d[timer + '_presim'] = self.intermediate_kernel_status[timer][0]
                    d[timer + "_presim_max"] = max(self.intermediate_kernel_status[timer])
                    d[timer + "_presim_min"] = min(self.intermediate_kernel_status[timer])
                    d[timer + "_presim_avg"] = np.mean(self.intermediate_kernel_status[timer])
                    d[timer + "_presim_all"] = self.intermediate_kernel_status[timer]
                except TypeError:
                    # No threaded timers, fall back to scalar handling
                    d[timer] -= self.intermediate_kernel_status[timer]
                    d[timer + '_presim'] = self.intermediate_kernel_status[timer]
            except KeyError:
                # KeyError if compiled without detailed timers, except time_simulate
                continue

        for timer in other_timers:
            try:
                try:
                    timer_array = d[timer]
                    d[timer] = timer_array[0]
                    d[timer + "_max"] = max(timer_array)
                    d[timer + "_min"] = min(timer_array)
                    d[timer + "_mean"] = np.mean(timer_array)
                    d[timer + "_all"] = timer_array
                except TypeError:
                    # No threaded timers, d[timer] is already a scalar and is set after nest.kernel_status
                    continue
            except KeyError:
                # KeyError if compiled without detailed timers, except time_simulate
                continue
        print(d)

        nest.Cleanup()


        fn = os.path.join(self.data_dir,
                          'recordings',
                          '_'.join((self.label,
                                    'logfile',
                                    str(nest.Rank()))))
        with open(fn, 'a') as f:
            for key, value in d.items():
                f.write(key + ' ' + str(value) + '\n')

        try:
            fn_cycle_time = os.path.join(self.data_dir,
                                         'recordings',
                                         '_'.join((self.label,
                                                   'cycle_time_log',
                                                   str(nest.Rank()))))

            np.savetxt(fn_cycle_time, np.transpose([d['cycle_time_log']['time_update'], d['cycle_time_log']['time_communicate_spike_data'], 
                                                    d['cycle_time_log']['local_spike_counter']]))
        except KeyError:
            # KeyError if compiled without cycle timers
            pass
    
    def save_network_gids(self): 
        with open(os.path.join(self.data_dir,
                               'recordings',
                               'network_gids.txt'), 'w') as f:
            for area in self.areas:
                for layer, d1 in self.network.N[area.name].items():
                    for pop in d1:
                        for cluster in area.subpopulations:
                            if self.network.params['USING_NEST_3']:
                                first_id = area.gids[(layer, pop, cluster)][0].get()['global_id']
                                last_id = area.gids[(layer, pop, cluster)][-1].get()['global_id']
                            else:
                                first_id = area.gids[(layer, pop, cluster)][0]
                                last_id = area.gids[(layer, pop, cluster)][1]
                            f.write("{area},{layer},{pop},{cluster},{g0},{g1}\n".format(area=area.name,
                                                                                        layer=layer,
                                                                                        pop=pop,
                                                                                        cluster=cluster,
                                                                                        g0=first_id,
                                                                                        g1=last_id))

    def save_stim_gids(self):
        with open(os.path.join(self.data_dir,
                               'recordings',
                               'stim_gids.txt'), 'w') as f:
            for area in self.areas:
                for layer, d1 in self.network.N[area.name].items():
                    for pop in d1:
                        for cluster in area.subpopulations:
                            if (layer, pop) not in area.microstimulation_gid:
                                continue
                            if self.network.params['USING_NEST_3']:
                                gid = area.microstimulation_gid[(layer, pop)].get()['global_id']
                            else:
                                gid = area.microstimulation_gid[(layer, pop)]
                            f.write("{area},{layer},{pop},{cluster},{g0}\n".format(area=area.name,
                                                                                   layer=layer,
                                                                                   pop=pop,
                                                                                   cluster=cluster,
                                                                                   g0=gid))

    def save_cluster_stim_gids(self):
        with open(os.path.join(self.data_dir,
                               'recordings',
                               'cluster_stimulation_gid.txt'), 'w') as f:
            for area in self.areas:
                for layer, d1 in self.network.N[area.name].items():
                    for pop in d1:
                        for cluster in area.subpopulations:
                            if (layer, pop, cluster) not in area.cluster_stimulation_gid:
                                continue
                            if self.network.params['USING_NEST_3']:
                                gid = area.cluster_stimulation_gid[(layer, pop, cluster)].get()['global_id']
                            else:
                                gid = area.cluster_stimulation_gid[(layer, pop, cluster)]
                            f.write("{area},{layer},{pop},{cluster},{g0}\n".format(area=area.name,
                                                                                   layer=layer,
                                                                                   pop=pop,
                                                                                   cluster=cluster,
                                                                                   g0=gid))

    def save_pulvinar_gids(self):
        with open(os.path.join(self.data_dir,
                               'recordings',
                               'pulvinar_gid.txt'), 'w') as f:
            for area in self.areas:
                for layer, d1 in self.network.N[area.name].items():
                    for pop in d1:
                        for cluster in area.subpopulations:
                            if (layer, pop, cluster) not in area.pulvinar_gid:
                                continue
                            if self.network.params['USING_NEST_3']:
                                gid = area.pulvinar_gid[(layer, pop, cluster)].get()['global_id']
                            else:
                                gid = area.pulvinar_gid[(layer, pop, cluster)]
                            f.write("{area},{layer},{pop},{cluster},{g0}\n".format(area=area.name,
                                                                                   layer=layer,
                                                                                   pop=pop,
                                                                                   cluster=cluster,
                                                                                   g0=gid))

    def register_runtime(self):
        if sumatra_found:
            register_runtime(self.label)
        else:
            raise ImportWarning('Sumatra is not installed, the '
                                'runtime cannot be registered.')

class Area:
    def __init__(self, simulation, network, name):
        """
        Area class.
        This class encapsulates a single area of the model.
        It creates all populations and the intrinsic connections between them.
        It provides an interface to allow connecting the area to other areas.

        Parameters
        ----------
        simulation : simulation
           An instance of the simulation class that specifies the
           simulation that the area is part of.
        network : multiarea_model
            An instance of the multiarea_model class that specifies
            the network the area is part of.
        name : str
            Name of the area.
        """
        self.simulation = simulation
        self.network = network
        self.name = name
        self.stim_area_params = self.network.params['stim_areas'][self.name]
        # Contains information about pulvinar stimulation # TODO generalize naming
        self.cluster_stimulation_params = self.network.params['cluster'][self.name]['cluster_stimulation_parameters']
        self.pulvinar_params = self.network.params['cluster'][self.name]['pulvinar_stimulation_parameters']
        self.cluster_params = self.network.params['cluster']
        # Number of clusters of the model
        self.num_cluster = self.cluster_params[name]['Q']
        # Number of NEST populations per population: with 'fixed_total_number'
        # every cluster is a separate NEST population, with the NEST clustered
        # rules the clustering is done inside NEST
        connection_rule = self.network.params['connection_params']['connection_rule']
        self.num_subpopulations = self.num_cluster if connection_rule == 'fixed_total_number' else 1
        self.subpopulations = [str(q) for q in range(self.num_subpopulations)]
        
        self.neuron_numbers = self.network.N[name]
        self.synapses = network.synapses[self.name]
        self.W = network.W[self.name]
        self.W_sd = network.W_sd[self.name]

        self.populations = []
        for t_layer, d1 in self.synapses.items():
            for t_pop in d1:
                for t_subpop in self.subpopulations:
                    self.populations.append((t_layer, t_pop, t_subpop))

        self.K_per_target_area = self.network.K[self.name]   

        self.create_populations()
        self.connect_devices()
        self.connect_populations()
        print("Rank {}: created area {}".format(nest.Rank(), self.name))

    def __str__(self):
        s = "Area {} with {} neurons.".format(
            self.name, int(self.neuron_numbers['total']))
        return s

    def __eq__(self, other):
        # If other is an instance of area, it should be the exact same
        # area This opens the possibility to have multiple instance of
        # one cortical areas
        if isinstance(other, Area):
            return self.name == other.name and self.gids == other.gids
        elif isinstance(other, str):
            return self.name == other

    def create_populations(self):
        """
        Create all populations of the area.
        """
        self.gids = {}
        for pop in self.populations:
            I_e = self.network.add_DC_drive[self.name][pop[0]][pop[1]]
            if not self.network.params['input_params']['poisson_input']:
                K_ext = self.K_per_target_area[pop[0]][pop[1]]['external']['external']['external'] / self.cluster_params['external']['Q']
                W_ext = self.network.W[self.name][pop[0]][pop[1]]['external']['external']['external']
                tau_syn = self.network.params['neuron_params']['single_neuron_dict']['tau_syn_ex']
                DC = K_ext * W_ext * tau_syn * 1.e-3 * \
                    self.network.params['rate_ext']
                I_e += DC

            # Store GIDCollection of each population
            self.gids[pop] = nest.Create(self.network.params['neuron_params']['neuron_model'],
                              math.ceil(self.neuron_numbers[pop[0]][pop[1]] / self.num_subpopulations),
                                         params={'I_e': I_e, 
                                                 'V_m': 
                                                 nest.random.normal(self.network.params['neuron_params']['V0_mean'],
                                         self.network.params['neuron_params']['V0_sd'])}
                                                 )
   
    def connect_populations(self):
        """
        Create connections between populations.
        """
        connect(self.simulation,
                self,
                self)

    def connect_devices(self):
        if self.name in self.simulation.params['recording_dict']['areas_recorded']:
            # Check if only a fraction of spikes should be recorded
            spk_rec_fraction = self.simulation.params['recording_dict']['Nrec_spikes_fraction']
            reduced = spk_rec_fraction < 1.0
            # If so, determine the step size for selecting neurons
            if reduced:
                if spk_rec_fraction <= 0.0:
                    raise ValueError("record_fraction must be > 0 when reduced recording is requested")
                # use ceil so we do not record more than the requested fraction
                record_step = max(1, int(math.ceil(1.0 / spk_rec_fraction)))

            for pop in self.populations:
                if reduced == False:
                    # Always record spikes from all neurons to get correct
                    # statistics
                    if self.network.params['USING_NEST_3']:
                        nest.Connect(self.gids[pop],
                                     self.simulation.spike_detector)
                    else:
                        nest.Connect(tuple(range(self.gids[pop][0], self.gids[pop][1] + 1)),
                                     self.simulation.spike_detector)
                else:
                    # Only record from a fraction of the neurons to reduce data volume
                    if self.network.params['USING_NEST_3']:
                        nest.Connect(self.gids[pop][::record_step],
                                     self.simulation.spike_detector)
                    else:
                        raise RuntimeError(
                                "Recording only a fraction of neurons is only supported in NEST 3."
                                )

        if self.simulation.params['recording_dict']['record_vm']:
            for pop in self.populations:
                nrec = int(self.simulation.params['recording_dict']['Nrec_vm_fraction'] * math.ceil(self.neuron_numbers[pop[0]][pop[1]] / self.num_subpopulations))
                if self.network.params['USING_NEST_3']:
                    nest.Connect(self.simulation.voltmeter,
                                 self.gids[pop][:nrec])
                else:
                    nest.Connect(self.simulation.voltmeter,
                                 tuple(range(self.gids[pop][0], self.gids[pop][0] + nrec + 1)))
        if self.network.params['input_params']['poisson_input']:
            self.poisson_generators = {} 
            for pop in self.populations:
                layer, pop_type, cluster = pop
                key = (layer, pop_type)
                if key not in self.poisson_generators:
                    # Rate, K_ext and W_ext are identical across all clusters of
                    # a given (layer, pop_type), so a single generator per
                    # (layer, pop_type) suffices instead of one per cluster.
                    K_ext = self.K_per_target_area[layer][pop_type]['external']['external']['external'] / self.cluster_params['external']['Q']
                    pg = nest.Create('poisson_generator')
                    nest.SetStatus(
                        pg, {'rate': self.network.rates[self.name][layer][pop_type] * K_ext})
                    self.poisson_generators[key] = pg 
                pg = self.poisson_generators[key]

                W_ext = self.network.W[self.name][layer][pop_type]['external']['external']['external']
                syn_spec = {'weight': W_ext}
                if self.network.params['USING_NEST_3']:
                    nest.Connect(pg,
                                 self.gids[pop],
                                 syn_spec=syn_spec)
                else:
                    nest.Connect(pg,
                                 tuple(
                                     range(self.gids[pop][0], self.gids[pop][1] + 1)), 
                                 syn_spec=syn_spec)

    def connect_microstimulation(self):
        """ Connects the microstimulation population to the corresponding areas."""
        self.stim_rate = self.stim_area_params['stim_rate']
        self.poisson_generators_stim = {}
        self.microstimulation_gid = {}
        if self.stim_rate > 0.:
            for pop in self.populations:
                layer, pop_type, cluster = pop
                key = (layer, pop_type)
                if key not in self.poisson_generators_stim:
                    # Rate and K_stim are identical across all clusters of a
                    # given (layer, pop_type), so a single generator per
                    # (layer, pop_type) suffices instead of one per cluster.
                    K_stim = self.K_per_target_area[layer][pop_type]['stim']['stim']['stim'] / self.cluster_params['stim']['Q']
                    self.stim_start = self.stim_area_params['stim_start']
                    self.stim_duration = self.stim_area_params['stim_duration']
                    self.stop_stim = self.stim_start + self.stim_duration

                    poisson_stim = nest.Create('poisson_generator')
                    self.microstimulation_gid[key] = poisson_stim[0]
                    nest.SetStatus(
                        poisson_stim, {
                            'rate': self.stim_rate * K_stim,
                            'start': self.stim_start,
                            'stop': self.stop_stim
                            }
                        )

                    print('area', self.name)
                    print('layer', layer)
                    print('population', pop_type)
                    print('cluster', cluster)
                    print('rate', self.stim_rate)

                    self.poisson_generators_stim[key] = poisson_stim

                poisson_stim = self.poisson_generators_stim[key]
                W_stim = self.network.W[self.name][layer][pop_type]['stim']['stim']['stim']
                W_stim_sd = self.network.W_sd[self.name][layer][pop_type]['stim']['stim']['stim']
                syn_spec = {
                        'synapse_model': 'static_synapse',
                        'weight': nest.random.normal(
                            mean=W_stim,
                            std=W_stim_sd
                            )
                          }

                if self.network.params['USING_NEST_3']:
                    nest.Connect(poisson_stim,
                                 self.gids[pop],
                                 syn_spec=syn_spec
                                 )
                else:
                    nest.Connect(poisson_stim,
                                 tuple(
                                     range(
                                         self.gids[pop][0], 
                                         self.gids[pop][1] + 1
                                         )
                                     ),
                                 syn_spec=syn_spec
                                 )
        if nest.Rank() == 0:
            print('Microstimulation connection established')

    def connect_cluster_stimulation(self):
        """ #TODO """
        self.cluster_stimulation_gid = {}
        for pop in self.populations:
            # pop contains layer, population, cluster
            layer, pop_type, cluster = pop
            K = self.K_per_target_area[layer][pop_type]['cluster_stim']['cluster_stim']['cluster_stim'] / self.cluster_params['cluster_stim']['Q']
            W = self.network.W[self.name][layer][pop_type]['cluster_stim']['cluster_stim']['cluster_stim']
            W_sd = self.network.W_sd[self.name][layer][pop_type]['cluster_stim']['cluster_stim']['cluster_stim']

            stim_start = self.cluster_stimulation_params[cluster]['stim_start']
            stim_rate = self.cluster_stimulation_params[cluster]['stim_rate']
            stim_duration = self.cluster_stimulation_params[cluster]['stim_duration']

            if isinstance(stim_rate, list):
                # stim_rate and stim_start have to be lists of the same length
                # stim_duration is not needed in this case
                # Example:
                # rate_times = [10., 20., 30.] and rate_values = [12., 0., 16.]
                # means that until t=10 rate is zero, between t=10 and t=20 the
                # rate is 12, between t=20 and t=30 the rate is 0, and from
                # t=30 on the rate is 16
                if not any(r != 0 for r in stim_rate):
                    continue
                rate = [r * K for r in stim_rate]

                poisson_stim = nest.Create('inhomogeneous_poisson_generator')
                self.cluster_stimulation_gid[pop] = poisson_stim[0]
                nest.SetStatus(
                    poisson_stim, {
                        'rate_times': stim_start,
                        'rate_values': rate,
                        }
                    )

                print('area', self.name)
                print('layer', layer)
                print('population', pop_type)
                print('cluster', cluster)
                print('rate', rate)
                print('stim_start', stim_start)

            else:
                if stim_rate == 0:
                    continue
                stim_stop = (stim_start + stim_duration)

                rate = stim_rate * K

                poisson_stim = nest.Create('poisson_generator')
                self.cluster_stimulation_gid[pop] = poisson_stim[0]
                nest.SetStatus(
                    poisson_stim, {
                        'rate': rate,
                        'start': stim_start,
                        'stop': stim_stop
                        }
                    )

                print('area', self.name)
                print('layer', layer)
                print('population', pop_type)
                print('cluster', cluster)
                print('rate', stim_rate)
            
            syn_spec = {
                    'synapse_model': 'static_synapse',
                    'weight': nest.random.normal(
                        mean=W,
                        std=W_sd
                        )
                      }

            if self.network.params['USING_NEST_3']:
                nest.Connect(poisson_stim,
                             self.gids[pop],
                             syn_spec=syn_spec
                             )
            else:
                nest.Connect(poisson_stim,
                             tuple(
                                 range(
                                     self.gids[pop][0],
                                     self.gids[pop][1] + 1
                                     )
                                 ),
                             syn_spec=syn_spec
                             )
        if nest.Rank() == 0:
            print('Cluster stimulation connection established')

    def connect_pulvinar_stimulation(self):
        """ Connects the pulvinar population to the corresponding areas."""
        self.pulvinar_gid = {}
        for pop in self.populations:
            # pop contains layer, population, cluster
            layer, pop_type, cluster = pop
            K = self.K_per_target_area[layer][pop_type]['pulvinar']['pulvinar']['pulvinar'] / self.cluster_params['pulvinar']['Q']
            W = self.network.W[self.name][layer][pop_type]['pulvinar']['pulvinar']['pulvinar']
            W_sd = self.network.W_sd[self.name][layer][pop_type]['pulvinar']['pulvinar']['pulvinar']

            stim_start = self.pulvinar_params[cluster]['stim_start']
            stim_rate = self.pulvinar_params[cluster]['stim_rate']
            stim_duration = self.pulvinar_params[cluster]['stim_duration']
            if isinstance(stim_rate, list):
                # stim_rate and stim_start have to be lists of the same length
                # stim_duration is not needed in this case
                # Example:
                # rate_times = [10., 20., 30.] and rate_values = [12., 0., 16.]
                # means that until t=10 rate is zero, between t=10 and t=20 the
                # rate is 12, between t=20 and t=30 the rate is 0, and from
                # t=30 on the rate is 16
                if not any(r != 0 for r in stim_rate):
                    continue
                rate = [r * K for r in stim_rate]

                poisson_stim = nest.Create('inhomogeneous_poisson_generator')
                self.pulvinar_gid[pop] = poisson_stim[0]
                nest.SetStatus(
                    poisson_stim, {
                        'rate_times': stim_start,
                        'rate_values': rate,
                        }
                    )
                print('area', self.name)
                print('layer', layer)
                print('population', pop_type)
                print('cluster', cluster)
                print('rate', rate)
                print('stim_start', stim_start)
            else:
                if stim_rate == 0.:
                    continue
                stim_stop = (stim_start + stim_duration)

                rate = stim_rate * K

                poisson_stim = nest.Create('poisson_generator')
                self.pulvinar_gid[pop] = poisson_stim[0]
                nest.SetStatus(
                    poisson_stim, {
                        'rate': rate,
                        'start': stim_start,
                        'stop': stim_stop
                        }
                    )
                print('area', self.name)
                print('layer', layer)
                print('population', pop_type)
                print('cluster', cluster)
                print('rate', stim_rate)
                print('stim_start', stim_start)
            
            syn_spec = {
                      'synapse_model': 'static_synapse',
                  'weight': nest.random.normal(
                      mean=W,
                      std=W_sd
                      )
                    }

            if self.network.params['USING_NEST_3']:
                nest.Connect(poisson_stim,
                             self.gids[pop],
                             syn_spec=syn_spec
                             )
            else:
                nest.Connect(poisson_stim,
                             tuple(
                                 range(
                                     self.gids[pop][0],
                                     self.gids[pop][1] + 1
                                     )
                                 ),
                             syn_spec=syn_spec
                             )
        if nest.Rank() == 0:
            print('Pulvinar stimulation connection established')

    def create_additional_input(self, input_type, source_area_name, cc_input):
        """
        Replace the input from a source area by the chosen type of input.

        Parameters
        ----------
        input_type : str, {'het_current_nonstat', 'hom_poisson_stat',
                           'het_poisson_stat'}
            Type of input to replace source area. The source area can
            be replaced by Poisson sources with the same global rate
            rate_ext ('hom_poisson_stat') or by specific rates
            ('het_poisson_stat') or by time-varying specific current
            ('het_current_nonstat')
        source_area_name: str
            Name of the source area to be replaced.
        cc_input : dict
            Dictionary of cortico-cortical input of the process
            replacing the source area.
        """
        synapses = extract_area_dict(self.network.synapses, 
                                     self.network.structure,
                                     self.name,
                                     source_area_name)
        W = extract_area_dict(self.network.W,
                              self.network.structure,
                              self.name,
                              source_area_name)

        v = self.network.params['delay_params']['interarea_speed']
        s = self.network.distances[self.name][source_area_name]
        delay = s / v
        for pop in self.populations:
            for source_pop in self.network.structure[source_area_name]:
                syn_spec = {'weight': W[''.join(pop[:-1])][source_pop],
                            'delay': delay}
                K = synapses[''.join(pop[:-1])][source_pop] / self.neuron_numbers[pop[0]][pop[1]]
                if input_type == 'het_current_nonstat':
                    curr_gen = nest.Create('step_current_generator')
                    dt = self.simulation.params['dt']
                    T = self.simulation.params['t_sim']
                    assert(len(cc_input[source_pop]) == int(T))
                    nest.SetStatus(curr_gen, {'amplitude_values': K * cc_input[source_pop] * 1e-3,
                                              'amplitude_times': np.arange(dt,
                                                                           T + dt,
                                                                           1.)})
                    if self.network.params['USING_NEST_3']:
                        nest.Connect(curr_gen,
                                     self.gids[pop],
                                     syn_spec=syn_spec)
                    else:
                        nest.Connect(curr_gen,
                                     tuple(
                                         range(self.gids[pop][0], self.gids[pop][1] + 1)),
                                     syn_spec=syn_spec)
                elif 'poisson_stat' in input_type:  # hom. and het. poisson lead here
                    pg = nest.Create('poisson_generator')
                    nest.SetStatus(pg, {'rate': K * cc_input[source_pop]})
                    if self.network.params['USING_NEST_3']:
                        nest.Connect(pg,
                                     self.gids[pop],
                                     syn_spec=syn_spec)
                    else:
                        nest.Connect(pg,
                                     tuple(
                                         range(self.gids[pop][0], self.gids[pop][1] + 1)),
                                     syn_spec=syn_spec)

def connect(simulation,
            target_area,
            source_area,
            ):
    """
    Connect two areas with each other.

    Parameters
    ----------
    simulation : Simulation instance
        Simulation simulating the network containing the two areas.
    target_area : Area instance
        Target area of the projection
    source_area : Area instance
        Source area of the projection
    """
    network = simulation.network
    cluster_params = network.params['cluster']
    connection_params = network.params['connection_params']
    cluster_cc_connections = connection_params['cluster_cc_connections'] # cluster connections across areas
    mini_cluster = connection_params['mini_cluster']
    connection_rule = connection_params['connection_rule']

    if connection_rule != 'fixed_total_number':
        assert not mini_cluster, 'mini_cluster is only supported with connection_rule fixed_total_number'
        # The NEST rules split source and target into the same number of clusters
        assert target_area.num_cluster == source_area.num_cluster, \
            f'{connection_rule} requires the same number of clusters in {target_area.name} and {source_area.name}'

    w_scale = {}
    if target_area.name == source_area.name:
        c = cluster_params[target_area.name]
        w_scale = {('E', True): c['J_E_plus'],  ('E', False): c['J_E_minus'], ('I', True): c['J_I_plus'],  ('I', False): c['J_I_minus']}
    elif cluster_cc_connections:
        c = connection_params
        w_scale = {('E', True): c['cc_J_E_plus'],  ('E', False): c['cc_J_E_minus'], ('I', True): c['cc_J_I_plus'],  ('I', False): c['cc_J_I_minus']} 
    
    for (layer_t, pop_t, c_t) in target_area.populations:
        for (layer_s, pop_s, c_s) in source_area.populations:

            # Number of synapses
            number_of_synapses = math.ceil(
                network.synapses[target_area.name][layer_t][pop_t]
                                [source_area.name][layer_s][pop_s] / 
                                (target_area.num_subpopulations * source_area.num_subpopulations)
            )

            if number_of_synapses > 0:
                conn_spec = {'rule': connection_rule,
                             'N': number_of_synapses}
                if connection_rule != 'fixed_total_number':
                    conn_spec['num_clusters'] = target_area.num_cluster

                if target_area == source_area:
                    if pop_s == 'E':
                        w_min = 0.
                        w_max = np.inf
                        mean_delay = network.params['delay_params']['delay_e']
                    elif pop_s == 'I':
                        w_min = -np.inf
                        w_max = 0.
                        mean_delay = network.params['delay_params']['delay_i']
                else:
                    w_min = 0.
                    w_max = np.inf
                    v = network.params['delay_params']['interarea_speed']
                    s = network.distances[target_area.name][source_area.name]
                    mean_delay = s / v

                # Mean synaptic weight
                mean_weight = network.W[target_area.name][layer_t][pop_t][source_area.name][layer_s][pop_s]
                # Standard deviation of weight
                std_weight = network.W_sd[target_area.name][layer_t][pop_t][source_area.name][layer_s][pop_s]

                def weight(mean):
                    return nest.math.redraw(
                        nest.random.normal(
                            mean=mean,
                            std=std_weight
                            ),
                        min=w_min,
                        max=w_max
                        )

                # Clustering strengths: index True = within cluster,
                # False = between clusters
                pop_key = 'E' if (pop_t == 'E' and pop_s == 'E') else 'I'

                if connection_rule == 'fixed_total_number':
                    # Apply clustering strength of this cluster pair
                    if w_scale and not (mini_cluster and (c_t == '0' or c_s == '0')):
                        mean_weight *= w_scale[(pop_key, c_t == c_s)]

                syn_spec = {
                    'synapse_model': 'static_synapse',
                    'weight': weight(mean_weight),
                    'delay': nest.math.redraw(
                        nest.random.normal(
                            mean=mean_delay,
                            std=mean_delay * network.params['delay_params']['delay_rel']
                            ),
                        min=0.5*simulation.params['dt'],
                        max=np.inf)}

                if connection_rule != 'fixed_total_number':
                    # The NEST rules expect two synapse specifications:
                    # index 0 = within cluster, index 1 = between clusters
                    w_plus = mean_weight * w_scale[(pop_key, True)] if w_scale else mean_weight
                    w_minus = mean_weight * w_scale[(pop_key, False)] if w_scale else mean_weight
                    syn_spec = nest.CollocatedSynapses({**syn_spec, 'weight': weight(w_plus)},
                                                       {**syn_spec, 'weight': weight(w_minus)})

                connect.call_counter += 1
                connect.synapse_counter += number_of_synapses
                if network.params['USING_NEST_3']:
                    nest.Connect(source_area.gids[(layer_s, pop_s, c_s)],
                                 target_area.gids[(layer_t, pop_t, c_t)],
                                 conn_spec,
                                 syn_spec)
                else:
                    nest.Connect(tuple(range(source_area.gids[(layer_s, pop_s, c_s)][0],
                                             source_area.gids[(layer_s, pop_s, c_s)][1] + 1)),
                                 tuple(range(target_area.gids[(layer_t, pop_t, c_t)][0],
                                             target_area.gids[(layer_t, pop_t, c_t)][1] + 1)),
                                 conn_spec,
                                 syn_spec)

connect.call_counter = 0
connect.synapse_counter = 0

