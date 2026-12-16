# Copyright 2022 The ipie Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Authors: Fionn Malone <fmalone@google.com>
#          Joonho Lee <linusjoonho@gmail.com>
#          Jinghong Zhang <jinghongzhang@fas.harvard.edu>
#

"""Driver to perform LAFQMC calculation with Poisson count propagation."""

import abc
import json
import time
import uuid
import math
from typing import Dict, Optional, Tuple
from functools import partial
import numpy

from ipie.config import config
from ipie.estimators.estimator_base import EstimatorBase
from ipie.qmc.options import QMCParams
from ipie.utils.backend import arraylib as xp
from ipie.utils.backend import to_host
from ipie.utils.backend import synchronize
from ipie.utils.mpi import MPIHandler
from ipie.walkers.pop_controller_custom import PopController
#from ipie.walkers.pop_controller import PopController
from ipie.qmc.lafqmc import LAFQMC 
   
class PLAFQMC(LAFQMC):
    """LAFQMC with Poisson-distributed event counts (continuous imaginary time).

    Each propagation interval of imaginary time tau draws a Poisson number of events per walker,
    with mean rate * norm * tau (norm = walkers.channels.norm, the sum of the channel weights); each
    event draws one channel from walkers.channels.prob and multiplies the weight by its ratio / rate,
    and the interval ends with exp(tau ((rate - 1) norm + E_shift)). With sum_i a_i U_i =
    Lambda - (H - E0) on the sector, the walk projects with exp(-tau (H - E0 - (Lambda - norm) - E_shift)):
    exact, up to the constant Lambda - norm (the shift constants mu.N + E_c), which only rescales all
    weights. Force bias off only (force-bias roadmap FB8: the walkers' FB4/FB5 interface).

    Parameters
    ----------
    system :
        System class. TODO Remove this?
    hamiltonian :
        Hamiltonian describing the system.
    trial :
        Trial wavefunction
    walkers :
        Walkers used for open ended random walk.
    propagator :
        Class describing how to propagate walkers.
    params :
        Parameters of simulation. See QMCParams for description.
    verbose : bool
        How much information to print.

    Attributes
    ----------
    _parallel_rng_seed : int
        Seed deduced from params.rng_seed which is generally different on each
            MPI process.
    """
    @staticmethod
    # TODO: wavefunction type, trial type, hamiltonian type
    def build(
        hamiltonian,
        trial_wavefunction,
        walkers,
        seed: Optional[int] = None,
        num_steps_per_block: int = 25,
        num_blocks: int = 100,
        stabilize_freq=5,
        eq_stabilize_freq=2,
        pop_control_method="pair_branch",
        pop_control_freq=5,
        eq_pop_control_freq=2,
        eq_num_steps_per_block=None,
        num_eq_blocks: int = 0,
        ene_bound_const: float = 2.0,
        fb_bound: float = 1.0,
        correlated_samp: bool = False,
        reference_run: bool = False,
        walkermap_filepath: Optional[str] = None,
        verbose=True,
        mpi_handler=None,
    ) -> "AFQMC":
        """Factory method to build AFQMC driver from hamiltonian and trial wavefunction.

        Parameters
        ----------
        num_elec: tuple(int, int)
            Number of alpha and beta electrons.
        hamiltonian :
            Hamiltonian describing the system.
        trial_wavefunction:
            Trial wavefunction
        num_walkers : int
            Number of walkers per MPI process used in the simulation. The TOTAL
                number of walkers is num_walkers * number of processes.
        num_steps_per_block : int
            Number of Monte Carlo steps before estimators are evaluatied.
                Default 25.
        num_blocks : int
            Number of blocks to perform. Total number of steps = num_blocks *
                num_steps_per_block.
        timestep : float
            Imaginary timestep. Default 0.005.
        stabilize_freq : int
            Frequency at which to perform QR factorization of walkers (in units
                of steps.) Default 5.
        eq_stabilize_freq : int
            Frequency at which to perform QR factorization of walkers during equilibration (in units
                of steps.) Default 2.
        pop_control_freq : int
            Frequency at which to perform population control (in units of
                steps.) Default 5.
        eq_pop_control_freq : int
            Frequency at which to perform population control during equilibration (in units of
                steps.) Default 2.
        eq_timestep : float
            Imaginary timestep to use during equilibration. Default None (use same as timestep).
        eq_num_steps_per_block : int
            Number of Monte Carlo steps before estimators are evaluatied during equilibration. Default None (use same as num_steps_per_block).
        num_eq_blocks : int
            Number of blocks to perform during equilibration. Total number of steps = num_eq_blocks * eq_num_steps_per_block. Default 50.
        ene_bound_const : float
            Constant to determine local energy bound.
        fb_bound : float
            Constant to determine force bias bound.
        correlated_samp : bool
            Whether to use correlated sampling for population control. Default False.
        reference_run : bool
            Whether this is a reference run (i.e. generating the reference population control decisions for the sample runs in correlated sampling). Default False.
        walkermap_filepath : str
            Filepath to write walkermap (the population control decisions) to. If None, do not write walkermap. Default None, only write walkermap if this is a reference run.
        verbose : bool
            Log verbosity. Default True i.e. print information to stdout.
        """
        if mpi_handler is None:
            mpi_handler = MPIHandler()
            comm = mpi_handler.comm
        else:
            comm = mpi_handler.comm
        num_walkers = walkers.nwalkers
        params = QMCParams(
            num_walkers=num_walkers,
            total_num_walkers=num_walkers * comm.size,
            num_blocks=num_blocks,
            num_steps_per_block=num_steps_per_block,
            timestep=None,
            num_stblz=stabilize_freq,
            pop_control_method=pop_control_method,
            num_eq_stblz=eq_stabilize_freq,
            pop_control_freq=pop_control_freq,
            eq_pop_control_freq=eq_pop_control_freq,
            rng_seed=seed,
            eq_timestep=None,
            eq_num_steps_per_block=eq_num_steps_per_block,
            num_eq_blocks=num_eq_blocks,
            fb_bound=fb_bound,
            ene_bound_const=ene_bound_const,
            correlated_samp=correlated_samp,
            reference_run=reference_run,
            walkermap_filepath=walkermap_filepath,
        )
        return PLAFQMC(
            None,
            hamiltonian,
            trial_wavefunction,
            walkers,
            None,
            mpi_handler,
            params,
            None,
            verbose=(verbose and comm.rank == 0),
        )

    def run(
        self,
        walkers=None,
        estimator_filename=None,
        verbose=True,
        discard_weights_aftereq=False,
        additional_estimators: Optional[Dict[str, EstimatorBase]] = None,
        constraint_path=True,
        importance_sample=False,
        prop_interval=5,
        poisson_rate=1.0,
        poisson_energy_shift=0.0,
        eps_sq=None,
        max_nprod=20,
        max_nsum=500,
        dirname='.',
        start_step=0,
        load_dirname=None,
    ):
        """Perform AFQMC simulation on state object using open-ended random walk.

        Parameters
        ----------
        walkers : :class:`ipie.walker.Walkers` object
            Initial wavefunction / distribution of walkers. Default None.
        estimator_filename : str
            File to write estimates to.
        additional_estimators : dict
            Dictionary of additional estimators to evaluate.
        poisson_rate : float
            Poisson process rate r. Bare sampling uses r = 1 by default.
        poisson_energy_shift : float
            Trial energy shift E_T used in the final Poisson weight factor.
        """
        comm = self.mpi_handler.comm
        if importance_sample:
            raise NotImplementedError("Poisson LAFQMC is only implemented for bare sampling.")
        # parsing propagation parameters.
        num_eqlb_steps = self.params.num_eq_blocks * self.params.eq_num_steps_per_block
        num_prod_steps = self.params.num_steps_per_block * self.params.num_blocks
        total_steps = num_prod_steps + num_eqlb_steps
        if self.params.pop_control_freq <= 0:
            raise ValueError("pop_control_freq must be positive.")
        if self.params.eq_pop_control_freq <= 0:
            raise ValueError("eq_pop_control_freq must be positive.")
        poisson_rate = float(poisson_rate)
        poisson_energy_shift = float(poisson_energy_shift)
        if poisson_rate <= 0.0:
            raise ValueError("poisson_rate must be positive.")
        self.eps_sq = eps_sq
        self.max_nprod = max_nprod
        self.max_nsum = max_nsum
        if comm.rank==0:
            print('num_eqlb_steps=',num_eqlb_steps)
            print('num_eq_stblz=',self.params.num_eq_stblz)
            print('num_stblz=',self.params.num_stblz)
            print('eq_pop_control_freq=',self.params.eq_pop_control_freq)
            print('pop_control_freq=',self.params.pop_control_freq)
            print('poisson_rate=',poisson_rate)
            print('poisson_energy_shift=',poisson_energy_shift)

        self.setup_timers()
        tzero_setup = time.time()
        if walkers is not None:
            self.walkers = walkers
        if start_step>0:
            self.walkers.load(comm,load_dirname)
        self.setup_timers()
        eshift = 0.0

        self.pcontrol_eq = PopController(
            self.params.num_walkers,
            self.params.eq_num_steps_per_block,
            self.mpi_handler,
            pop_control_method=self.params.pop_control_method,
            verbose=self.verbose,
        )

        self.pcontrol = PopController(
            self.params.num_walkers,
            self.params.num_steps_per_block,
            self.mpi_handler,
            pop_control_method=self.params.pop_control_method,
            verbose=self.verbose,
            correlated_samp=self.params.correlated_samp,
            reference_run=self.params.reference_run,
            walkermap_filepath=self.params.walkermap_filepath,
        )

        self.get_env_info()
        # self.distribute_hamiltonian()
        self.copy_to_gpu()

        start = time.time()
        iprint = 1 if comm.rank==0 else 0
        if self.force_bias is not None:
            raise NotImplementedError("Poisson LAFQMC is implemented for the force-bias-off walk only.")
        self.walkers.reortho(None)
        self.prepare(verbose=(comm.rank==0))          # trial.build, walkers.build, walk constants
        if comm.rank==0:
            print('preprocess time=',time.time()-start)

        self.setup_estimators(estimator_filename, additional_estimators=additional_estimators,start_step=start_step,load_dirname=load_dirname)

        synchronize()
        self.tsetup += time.time() - tzero_setup

        for step in range(1, total_steps + 1):
            synchronize()
            #start_step = time.time()
            if step <= num_eqlb_steps:
                if step % self.params.num_eq_stblz == 0:
                    start = time.time()
                    self.walkers.reortho(self.trial)
                    synchronize()
                    self.tortho += time.time() - start
            else:
                if step % self.params.num_stblz == 0:
                    start = time.time()
                    self.walkers.reortho(self.trial)
                    synchronize()
                    self.tortho += time.time() - start

            start = time.time()
            self.propagate_walkers(
                prop_interval,
                constraint_path=constraint_path,
                poisson_rate=poisson_rate,
                poisson_energy_shift=poisson_energy_shift,
            )
            self.tprop_update += time.time() - start 

            #start_clip = time.time()
            #if step > 1 and step <= num_eqlb_steps:
            #    wbound = self.pcontrol_eq.total_weight * 0.10
            #    xp.nan_to_num(self.walkers.weight, copy=False)
            #    xp.clip(
            #        self.walkers.weight, a_min=-wbound, a_max=wbound, out=self.walkers.weight
            #    )  # in-place clipping
            #elif step > num_eqlb_steps and step > 1:
            #    wbound = self.pcontrol.total_weight * 0.10
            #    xp.nan_to_num(self.walkers.weight, copy=False)
            #    xp.clip(
            #        self.walkers.weight, a_min=-wbound, a_max=wbound, out=self.walkers.weight
            #    )  # in-place clipping

            #synchronize()
            #self.tprop_clip += time.time() - start_clip

            start_barrier = time.time()
            if step % self.params.pop_control_freq == 0:
                comm.Barrier()
            self.tprop_barrier += time.time() - start_barrier

            self.tprop += time.time() - start
            if step <= num_eqlb_steps:
                if step % self.params.eq_pop_control_freq == 0:
                    start = time.time()
                    self.pop_ctr(comm,self.pcontrol_eq)
                    synchronize()
                    self.tpopc += time.time() - start
                    self.tpopc_send = self.pcontrol_eq.timer.send_time
                    self.tpopc_recv = self.pcontrol_eq.timer.recv_time
                    self.tpopc_comm = self.pcontrol_eq.timer.communication_time
                    self.tpopc_non_comm = self.pcontrol_eq.timer.non_communication_time
            else:
                if step % self.params.pop_control_freq == 0:
                    start = time.time()
                    self.pop_ctr(comm,self.pcontrol)
                    synchronize()
                    self.tpopc += time.time() - start
                    self.tpopc_send = self.pcontrol.timer.send_time
                    self.tpopc_recv = self.pcontrol.timer.recv_time
                    self.tpopc_comm = self.pcontrol.timer.communication_time
                    self.tpopc_non_comm = self.pcontrol.timer.non_communication_time

            # accumulate weight, hybrid energy etc. across block
            start = time.time()
            self.accumulators.update(self.walkers)
            synchronize()
            self.testim += time.time() - start  # we dump this time into estimator

            # calculate estimators
            start = time.time()
            if step > num_eqlb_steps:
                if step % self.params.num_steps_per_block == 0:
                    block = (step - num_eqlb_steps) // self.params.num_steps_per_block
                    #print(start_step)
                    self.estimate_energy(comm,block+start_step)
                    self.accumulators.zero()
                    self.save(comm,dirname)
                    self.print_stats(comm,self.pcontrol)
            else:
                if step % self.params.eq_num_steps_per_block == 0:
                    block = step // self.params.eq_num_steps_per_block
                    self.estimate_energy(comm,block+start_step)
                    self.accumulators.zero()
                    self.save(comm,dirname)
                    self.print_stats(comm,self.pcontrol_eq)
            synchronize()
            self.testim += time.time() - start

            ## restart write features disabled
            #if self.walkers.write_restart:
            #    if self.walkers.write_freq is not None:
            #        if step % self.walkers.write_freq == 0:
            #            self.walkers.write_walkers_batch(comm)
            #    else:
            #        assert self.walkers.write_time is not None
            #        if step == self.walkers.write_time:
            #            self.walkers.write_walkers_batch(comm)

            #if step < num_eqlb_steps:
            #    eshift = self.accumulators.eshift
            #else:
            #    eshift += self.accumulators.eshift - eshift
            #synchronize()
            #self.tstep += time.time() - start_step

    def poisson_tau_from_pop_control_freq(self, pop_control_freq):
        """Imaginary time of one propagation interval: pop_control_freq / norm, so that an
        interval holds pop_control_freq events on average at rate 1 (norm = sum of the channel
        weights, walkers.channels.norm)."""
        norm = float(self.walkers.channels.norm)
        if norm <= 0.0:
            raise ValueError("the channel weights must sum to a positive norm.")
        return float(pop_control_freq) / norm

    def propagate_walkers(
        self,
        prop_interval,
        constraint_path=True,
        poisson_rate=1.0,
        poisson_energy_shift=0.0,
    ):
        tau = self.poisson_tau_from_pop_control_freq(prop_interval)
        b,ixs = self.propagate_walkers_bare_poisson(
            tau,
            rate=poisson_rate,
            energy_shift=poisson_energy_shift,
        )
        synchronize()

        #bminus = xp.nonzero(b<0.)[0] 
        #nminus = bminus.size
        #if nminus>0: 
        #    print('nminus=',nminus)
        #    ixs = to_host(ixs)
        #    ixs = [ixs[i] for i in bminus]
        #    for ix in ixs:
        #        chol_ix,spin,p,d = self.hamiltonian.get_term(ix)
        #        print(f'chol_ix={chol_ix},spin={spin},p={p},d={d}')

        if constraint_path:
            xp.clip(b, a_min=0.0, a_max=None, out=b)  
        with numpy.errstate(over='ignore',invalid='ignore'):
            self.walkers.weight *= b
        overflow = numpy.flatnonzero(~numpy.isfinite(self.walkers.weight))
        if overflow.size:                          # as LAFQMC.propagate_walkers: remove, do not stop
            self.walkers.remove_nonfinite(overflow)
        #print(f'term_label={kixs[0]},weight multiplier={b[0]},accumulated weight={self.walkers.weight[0]},ovlp={1./self.walkers.Sa[0,0,0]}')
        synchronize()

    def propagate_walkers_bare_poisson(self, tau, rate=1.0, energy_shift=0.0):
        """One interval of imaginary time tau for every walker: (b, event counts). Walkers with
        weight 0 (removed) are not propagated and get b = 1 times the end factor."""
        channels = self.walkers.channels
        if channels.force_bias:
            raise NotImplementedError("Poisson LAFQMC is implemented for the force-bias-off walk only.")
        nterms = channels.n
        nw = self.walkers.nwalkers
        tau = float(tau)
        rate = float(rate)
        energy_shift = float(energy_shift)
        if tau < 0.0:
            raise ValueError("tau must be non-negative.")
        if rate <= 0.0:
            raise ValueError("rate must be positive.")

        p = numpy.asarray(channels.prob, dtype=numpy.float64)
        norm = float(channels.norm)
        # weight / (norm p): 1 for the draws a_i / sum a, kept general for other proposals.
        event_weight = numpy.asarray(channels.weight, dtype=numpy.float64) / (rate * norm * p)

        mean_count = rate * norm * tau
        counts = xp.random.poisson(mean_count, size=nw)
        max_count = int(to_host(counts).max()) if nw > 0 else 0
        live = numpy.asarray(to_host(self.walkers.weight)) != 0.0

        b = numpy.ones(nw, dtype=numpy.float64)
        for event in range(max_count):
            active = numpy.flatnonzero((numpy.asarray(to_host(counts)) > event) & live)
            if active.size == 0:
                continue
            ixs = numpy.asarray(to_host(xp.random.choice(nterms, size=active.size, p=p, replace=True)))
            b[active] = b[active] * event_weight[ixs]
            b[active] = b[active] * self.walkers.propagate(ixs, walkers=active)

        end_factor = math.exp(tau * ((rate - 1.0) * norm + energy_shift))
        #print('max count=',max_count,'end factor=',end_factor)
        b *= end_factor
        return b,counts
