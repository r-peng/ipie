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

"""Driver to perform LAFQMC calculation.

Force-bias roadmap, step FB5. Each step draws one channel per walker from walkers.channels (FB4:
the decomposition's table with the force bias off; its pair channels, each walker's one-body
channels and the identity with the force bias on), applies it (walkers.propagate), records the
step (StepCounters), applies the constrained-path clip (b < 0 removes the walker) and multiplies
the weights by b. Walkers with some |f| < f_min in the step are re-orthonormalized right away.
Removed walkers (weight 0) are not propagated; a walker whose state, b or weight stops being
finite is removed (walkers.nonfinite_failures): near the node the force-bias factors diverge
(KAPPA: b ~ d^2 rho_bar^2; identity: 1 - c(Phi)/c0 with c(Phi) unbounded).

Growth estimator. A step multiplies a walker's weight by b with E[b | Phi] = (Lambda - (E_L - E0))/norm
(norm = sum of the channel weights: sum a with the force bias off, Lambda with it on), so per block
    E_growth = E0 + Lambda - norm * sum_steps W_after / sum_steps W_before,
with W the total weight just before and just after each step (before population control rescales
it). Without the clip it equals the step-weighted mixed energy in expectation; with it, the
difference shows the weight the constraint removes.

Status of the force bias (roadmap FB6, FB8). force_bias=False, the default, is the production walk.
force_bias=True is exact in free projection (test_lafqmc_driver) but not usable with the
constrained path: on H2/cc-pVDZ (1000 walkers, c0 = 5% of the pair weight) every force-bias walk drew
KAPPA step factors above 1e30 within 2-3 units of imaginary time, up to 1e201. Walkers near the node
carry mixed densities far outside [0, 1]; a KAPPA factor 1 - d^2 rho (1 - rho) then grows like
d^2 rho^2, opposite-spin factors stay 1, and in ab_only only the identity channel (drawn with
probability c0/Lambda) can remove such a walker. A clipped rho_bar (roadmap FB7) would bound the
factors; it is parked. run() warns when the force bias is combined with the constraint.
"""

import abc
import json
import time
import warnings
import uuid
import math
from typing import Dict, Optional, Tuple
from functools import partial
import numpy
import numpy as np

from ipie.config import config
from ipie.estimators.estimator_base import EstimatorBase
from ipie.estimators.handler_custom import EstimatorHandler
from ipie.qmc.options import QMCParams
from ipie.utils.backend import arraylib as xp
from ipie.utils.backend import to_host
from ipie.utils.backend import synchronize
from ipie.utils.mpi import MPIHandler
from ipie.walkers.base_walkers import WalkerAccumulator
from ipie.walkers.pop_controller_custom import PopController
#from ipie.walkers.pop_controller import PopController
from ipie.qmc.afqmc import AFQMCBase
from ipie.config import MPI
from ipie.hamiltonians.force_bias import ForceBias
from ipie.hamiltonians.sor_base import ONE_BODY, SAME_SPIN, OPPOSITE_SPIN, KAPPA
from ipie.walkers.lafqmc_uhf_walkers import IDENTITY
from ipie.walkers.lafqmc_ghf_walkers import GHFWalkers

KIND_LABELS = {ONE_BODY:'one_body',SAME_SPIN:'same_spin',OPPOSITE_SPIN:'opposite_spin',KAPPA:'kappa',IDENTITY:'identity'}

class StepCounters:
    """Statistics of the steps since the last report (roadmap FB5), for live walkers (weight != 0
    before the step): moves and killed weight by kind, f < 0 and |f| < f_min among the moves that
    have an f (force bias on), max |d'|, the largest KAPPA and identity step factors, the smallest
    b, and the totals of the growth estimator."""

    def __init__(self,Lambda,norm,E0,f_min):
        self.Lambda,self.norm,self.E0,self.f_min = float(Lambda),float(norm),float(E0),float(f_min)
        self.reset()

    def reset(self):
        self.steps = 0
        self.moves = {k:0 for k in KIND_LABELS}
        self.killed = {k:0. for k in KIND_LABELS}
        self.weight_before = 0.
        self.weight_after = 0.
        self.f_moves = 0
        self.f_negative = 0
        self.f_small = 0
        self.small_f_reortho = 0
        self.max_amp = 0.
        self.max_b = {KAPPA:-np.inf,IDENTITY:-np.inf}
        self.min_b = np.inf

    def record(self,kind,b,f,amp,w_before,w_after,clipped):
        """kind, b (nw,); f, amp (nw, 2) with nan for legs without; weights before the step and
        after it (clip included); clipped: the clip was applied."""
        live = w_before!=0.
        self.steps += 1
        self.weight_before += float(np.sum(w_before))
        self.weight_after += float(np.sum(w_after))
        if not np.any(live):
            return
        k,bl = kind[live],b[live]
        for key in KIND_LABELS:
            sel = k==key
            self.moves[key] += int(np.count_nonzero(sel))
            if clipped:
                self.killed[key] += float(np.sum(np.abs(w_before[live][sel&(bl<0.)])))
        fl = f[live]
        has_f = np.any(np.isfinite(fl),axis=1)
        with np.errstate(invalid='ignore'):
            self.f_moves += int(np.count_nonzero(has_f))
            self.f_negative += int(np.count_nonzero(np.any(fl<0.,axis=1)))
            self.f_small += int(np.count_nonzero(np.any(np.abs(fl)<self.f_min,axis=1)))
        a = np.abs(amp[live])
        if np.any(np.isfinite(a)):
            self.max_amp = max(self.max_amp,float(np.nanmax(a)))
        for key in self.max_b:
            if np.any(k==key):
                self.max_b[key] = max(self.max_b[key],float(np.max(bl[k==key])))
        self.min_b = min(self.min_b,float(np.min(bl)))

    def report(self,comm):
        """Totals over the ranks; resets the counters."""
        sum_ = lambda x: comm.allreduce(x,op=MPI.SUM)
        max_ = lambda x: comm.allreduce(x,op=MPI.MAX)
        steps = self.steps
        moves = {KIND_LABELS[k]:sum_(v) for k,v in self.moves.items()}
        nmoves = sum(moves.values())
        W_before,W_after = sum_(self.weight_before),sum_(self.weight_after)
        tau = steps/self.Lambda
        out = {'steps':steps,'imaginary_time':tau,'moves':moves}
        out['killed_per_time'] = {KIND_LABELS[k]:(sum_(v)/(W_before/steps)/tau if steps and W_before else 0.)
                                  for k,v in self.killed.items()}
        out['E_growth'] = self.E0+self.Lambda-self.norm*W_after/W_before if W_before else np.nan
        f_moves = sum_(self.f_moves)
        out['f_moves'] = f_moves
        out['f_negative_fraction'] = sum_(self.f_negative)/f_moves if f_moves else 0.
        out['f_small_fraction'] = sum_(self.f_small)/f_moves if f_moves else 0.
        out['small_f_reortho'] = sum_(self.small_f_reortho)
        out['max_amp'] = max_(self.max_amp)
        out['max_b_kappa'] = max_(self.max_b[KAPPA])
        out['max_b_identity'] = max_(self.max_b[IDENTITY])
        out['min_b'] = -max_(-self.min_b)
        out['move_fraction'] = {key:v/nmoves for key,v in moves.items()} if nmoves else {}
        self.reset()
        return out
   
class LAFQMC(AFQMCBase):
    """AFQMC driver for zero temperature open ended random walk.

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
        force_bias=False,
        c0: Optional[float] = None,
        f_min: float = 1e-3,
        tie_mu: Optional[bool] = None,
        mean_field: str = 'auto',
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
        force_bias : bool or ForceBias
            Re-expand the decomposition around each walker's mixed densities (note eq. 35;
            roadmap FB0-FB5). True builds ForceBias(hamiltonian, c0, tie_mu); a ForceBias built on
            the same decomposition (with c0) is used as given. Default False: the decomposition
            as it is (the f0eda69 walk). Exact in free projection, but it diverged under the
            constrained path (FB6; see the module docstring): not for production runs.
        c0 : float
            The identity channel's constant (D2): Lambda = sum a + c0, the identity is drawn with
            probability c0/Lambda and multiplies the weight by 1 - c(Phi)/c0. Required, positive,
            with force_bias=True (D2b); the run prints c(Phi_T) and the spread of c(Phi) to help
            choose it.
        f_min : float
            Moves with some |f| < f_min are counted and their walkers re-orthonormalized right
            after the step (f = 1 - d rho_bar, the force-bias factor; remark 2 of the note).
        tie_mu : bool
            One one-body shift for both spins in the force-bias one-body channels. Default: True
            for GHF walkers (they are not S_z eigenstates), False otherwise.
        mean_field : str
            Force-bias mean fields: 'auto', 'generic' or 'closed' (ForceBias).
        """
        fb = LAFQMC.make_force_bias(hamiltonian,walkers,force_bias,c0,tie_mu,mean_field)
        f_min = float(f_min)
        if not np.isfinite(f_min) or f_min<=0.:
            raise ValueError(f'f_min must be finite and positive, not {f_min}')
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
        afqmc = LAFQMC(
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
        afqmc.force_bias = fb
        afqmc.f_min = f_min
        afqmc.mean_field = mean_field
        return afqmc

    # Force bias off by default (an LAFQMC made without build).
    force_bias = None
    f_min = 1e-3
    mean_field = 'auto'

    @staticmethod
    def make_force_bias(hamiltonian,walkers,force_bias,c0,tie_mu,mean_field):
        """The ForceBias of build's options (None with force_bias=False); checks c0 (D2b)."""
        if mean_field not in ('auto','generic','closed'):
            raise ValueError("mean_field must be 'auto', 'generic' or 'closed'")
        if isinstance(force_bias,ForceBias):
            if force_bias.ham is not hamiltonian:
                raise ValueError('the ForceBias must be built on the same decomposition')
            if force_bias.c0 is None:
                raise ValueError('a force-bias walk needs c0: ForceBias(ham, c0)')
            if c0 is not None and float(c0)!=force_bias.c0:
                raise ValueError('c0 is given twice, differently')
            fb = force_bias
        elif force_bias:
            if c0 is None:
                raise ValueError('force_bias=True needs c0, the identity constant (no default, roadmap D2b)')
            tie = isinstance(walkers,GHFWalkers) if tie_mu is None else bool(tie_mu)
            fb = ForceBias(hamiltonian,c0,tie_mu=tie)
        else:
            if c0 is not None:
                raise ValueError('c0 is used only with force_bias=True')
            return None
        fb.needs_mode_densities(mean_field)                    # checks mean_field against the table
        return fb

    def copy_to_gpu(self):
        comm = self.mpi_handler.comm
        if config.get_option("use_gpu"):
            ngpus = xp.cuda.runtime.getDeviceCount()
            _ = xp.cuda.runtime.getDeviceProperties(0)
            # xp.cuda.runtime.setDevice(self.shared_comm.rank % 4)
            xp.cuda.runtime.setDevice(comm.rank % ngpus)
            if comm.rank == 0:
                if ngpus > comm.size:
                    print(
                        f"# There are unused GPUs ({comm.size} MPI tasks but {ngpus} GPUs). "
                        " Check if this is really what you wanted."
                    )
            self.trial.cast_to_cupy(self.verbose and comm.rank == 0)
            self.walkers.cast_to_cupy(self.verbose and comm.rank == 0)

    def setup_estimators(
        self, filename, additional_estimators: Optional[Dict[str, EstimatorBase]] = None, start_step=0, load_dirname=None,
    ):
        self.accumulators = WalkerAccumulator(
            ["Weight", "WeightFactor", "HybridEnergy"], self.params.num_steps_per_block
        )
        comm = self.mpi_handler.comm
        self.estimators = EstimatorHandler(
            self.mpi_handler.comm,
            None,
            self.hamiltonian,
            self.trial,
            walker_state=self.accumulators,
            verbose=(comm.rank == 0 and self.verbose),
            filename=filename,
        )
        if additional_estimators is not None:
            for k, v in additional_estimators.items():
                self.estimators[k] = v
        ## TODO: Move this to estimator and log uuid etc in serialization
        #json.encoder.FLOAT_REPR = lambda o: format(o, ".6f")
        #json_string = to_json(self)
        #self.estimators.json_string = json_string

        self.estimators.initialize(comm)
        # Calculate estimates for initial distribution of walkers.
        self.accumulators.update(self.walkers)
        if start_step==0:
            self.estimators.compute_estimators(self.system, self.hamiltonian, self.trial, self.walkers)
            self.estimators.print_block(comm, 0, self.accumulators)
        else:
            if self.params.pop_control_method=='stochastic_reconfiguration':
                self.estimators.load(load_dirname,comm.rank)
            self.estimate_energy(comm,start_step)
        self.accumulators.zero()

    def run(
        self,
        walkers=None,
        estimator_filename=None,
        verbose=True,
        discard_weights_aftereq=False,
        additional_estimators: Optional[Dict[str, EstimatorBase]] = None,
        constraint_path=True,
        #importance_sample=True,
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
        """
        comm = self.mpi_handler.comm
        # parsing propagation parameters.
        num_eqlb_steps = self.params.num_eq_blocks * self.params.eq_num_steps_per_block
        total_steps = self.params.num_steps_per_block * self.params.num_blocks + num_eqlb_steps
        self.eps_sq = eps_sq
        self.max_nprod = max_nprod
        self.max_nsum = max_nsum
        if comm.rank==0:
            print('num_eqlb_steps=',num_eqlb_steps)
            print('num_eq_stblz=',self.params.num_eq_stblz)
            print('num_stblz=',self.params.num_stblz)
            print('eq_pop_control_freq=',self.params.eq_pop_control_freq)
            print('pop_control_freq=',self.params.pop_control_freq)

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
        self.walkers.reortho(None)
        if self.force_bias is not None and constraint_path:
            warnings.warn('force_bias=True is exact in free projection but diverged under the constrained '
                          'path (force-bias roadmap FB6: KAPPA step factors above 1e30 within a few units '
                          'of imaginary time); see the ipie.qmc.lafqmc module docstring.',RuntimeWarning,
                          stacklevel=2)
        self.prepare(verbose=(comm.rank==0))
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
            self.propagate_walkers(constraint_path=constraint_path)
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
            #self.accumulators.update(self.walkers)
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
                    self.report_steps(comm,block+start_step)
            else:
                if step % self.params.eq_num_steps_per_block == 0:
                    block = step // self.params.eq_num_steps_per_block
                    self.estimate_energy(comm,block+start_step)
                    self.accumulators.zero()
                    self.save(comm,dirname)
                    self.print_stats(comm,self.pcontrol_eq)
                    self.report_steps(comm,block+start_step)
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

    def prepare(self,verbose=True):
        """Build the trial and the walkers (with the force bias, if any), start the step counters
        and print the walk's constants: Lambda, the imaginary time per step 1/Lambda, the channel
        weights by kind, E_T and, with the force bias, c(Phi_T) and the identity factor there."""
        self.trial.build(self.hamiltonian,self.force_bias)
        self.walkers.build(self.trial,self.force_bias,self.mean_field)
        ch = self.walkers.channels
        self.counters = StepCounters(ch.Lambda,ch.norm,self.hamiltonian.E0,self.f_min)
        self._failures = (self.walkers.qr_failures,self.walkers.singular_failures,self.walkers.nonfinite_failures)
        self.block_stats = []
        info = {'force_bias':self.force_bias is not None,'Lambda':ch.Lambda,'tau_per_step':1./ch.Lambda,
                'norm':ch.norm,'weight_by_kind':ch.weight_by_kind(),'E_T':self.trial.energy}
        if self.force_bias is not None:
            info.update(c0=self.force_bias.c0,c_trial=self.trial.c_trial,
                        identity_factor_at_trial=1.-self.trial.c_trial/self.force_bias.c0,
                        tie_mu=self.force_bias.tie_mu,mean_field=self.mean_field,f_min=self.f_min)
        self.walk_info = info
        if verbose:
            print('# LAFQMC walk:',', '.join(f'{k}={v}' for k,v in info.items()))
        return info

    def propagate_walkers(self, constraint_path=True):
        """One step: draw, apply, record, clip (constraint_path), weight; then re-orthonormalize
        the walkers with some |f| < f_min."""
        walkers = self.walkers
        w_before = numpy.array(walkers.weight,copy=True)
        b,ixs = self.propagate_walkers_bare(active=numpy.flatnonzero(w_before!=0.))
        synchronize()
        raw = numpy.array(b,copy=True)
        if constraint_path:
            xp.clip(b, a_min=0.0, a_max=None, out=b)
        with numpy.errstate(over='ignore',invalid='ignore'):
            walkers.weight *= b
        overflow = numpy.flatnonzero(~numpy.isfinite(walkers.weight))
        if overflow.size:                          # a huge b (e.g. KAPPA near the node) overflowed the weight
            walkers.remove_nonfinite(overflow)
        counters = getattr(self,'counters',None)
        if counters is not None:
            counters.record(walkers.last_kind,raw,walkers.last_f,walkers.last_amp,w_before,
                            numpy.asarray(walkers.weight),constraint_path)
        if self.force_bias is not None:
            with numpy.errstate(invalid='ignore'):
                small = numpy.flatnonzero(numpy.any(numpy.abs(walkers.last_f)<self.f_min,axis=1))
            if small.size:
                walkers.reortho(walkers=small)
                if counters is not None:
                    counters.small_f_reortho += int(small.size)
        synchronize()

    def propagate_walkers_bare(self,active=None):
        """One channel per walker, drawn from walkers.channels (FB4); returns (b, channel indices).
        Channels are drawn for every walker (the same random stream either way) and applied to the
        active walkers only (default all); the others get b = 1. propagate_walkers passes the live
        walkers (weight != 0): a removed walker stays as it was until population control replaces it."""
        channels = self.walkers.channels
        nw = self.walkers.nwalkers
        ixs = xp.random.choice(channels.n,size=nw,p=channels.prob,replace=True)
        if active is None:
            b = self.walkers.propagate(to_host(ixs))
        else:
            active = numpy.asarray(active,dtype=numpy.int64)
            b = numpy.ones(nw)
            b[active] = self.walkers.propagate(to_host(ixs)[active],walkers=active)
        return b,ixs

    def report_steps(self,comm,block):
        """The step counters of the block (StepCounters.report), QR and singular-overlap failures
        and, with the force bias, the spread of c(Phi) over the live walkers; appended to
        block_stats and printed on rank 0."""
        stats = self.counters.report(comm)
        qr,singular = self.walkers.qr_failures,self.walkers.singular_failures
        stats['qr_failures'] = comm.allreduce(qr-self._failures[0],op=MPI.SUM)
        stats['singular_failures'] = comm.allreduce(singular-self._failures[1],op=MPI.SUM)
        stats['nonfinite_failures'] = comm.allreduce(self.walkers.nonfinite_failures-self._failures[2],op=MPI.SUM)
        self._failures = (qr,singular,self.walkers.nonfinite_failures)
        stats['block'] = block
        if self.force_bias is not None:
            live = numpy.flatnonzero(numpy.asarray(self.walkers.weight)!=0.)
            c = self.walkers.force_bias_constant(live) if live.size else numpy.zeros(0)
            c = numpy.concatenate(comm.allgather(numpy.asarray(c)))
            stats['c_min'],stats['c_median'],stats['c_max'] = ((float(c.min()),float(numpy.median(c)),float(c.max()))
                                                               if c.size else (numpy.nan,)*3)
        self.block_stats.append(stats)
        if comm.rank==0:
            kill = {k:v for k,v in stats['killed_per_time'].items() if v}
            line = (f"# block {block}: E_growth={stats['E_growth']:.10f} tau={stats['imaginary_time']:.6g} "
                    f"killed/tau={kill} qr={stats['qr_failures']} singular={stats['singular_failures']} "
                    f"nonfinite={stats['nonfinite_failures']}")
            if self.force_bias is not None:
                line += (f" f<0={stats['f_negative_fraction']:.3e} |f|<f_min={stats['f_small_fraction']:.3e}"
                         f" (reortho {stats['small_f_reortho']}) max|d'|={stats['max_amp']:.4g}"
                         f" max b kappa={stats['max_b_kappa']:.6g} identity={stats['max_b_identity']:.6g}"
                         f" c(Phi) min/median/max={stats['c_min']:.6g}/{stats['c_median']:.6g}/{stats['c_max']:.6g}")
            print(line)
        return stats

    def pop_ctr(self,comm,pcontrol,pre_estimate=True):
        if self.params.pop_control_method=='stochastic_reconfiguration':
            if pre_estimate: 
                self.estimators.compute_estimators(self.system, self.hamiltonian, self.trial, self.walkers)
        log_average_weight = pcontrol.pop_control(self.walkers, comm)
        if self.params.pop_control_method!='stochastic_reconfiguration':
            return
        if not pre_estimate:
            self.estimators.compute_estimators(self.system, self.hamiltonian, self.trial, self.walkers)
        self.estimators.post_sr(comm,self.accumulators,log_average_weight)

    def estimate_energy(self,comm,block):
        if self.params.pop_control_method=='stochastic_reconfiguration':
            self.estimators.print_block_sr(comm,block,self.accumulators,self.max_nprod,self.max_nsum)
        else:
            self.estimators.compute_estimators(self.system, self.hamiltonian, self.trial, self.walkers)
            self.estimators.print_block(comm, block, self.accumulators)

    def save(self,comm,dirname='.'):
        if dirname is None:
            return
        self.walkers.save(comm,dirname)
        if self.params.pop_control_method!='stochastic_reconfiguration':
            return
        if comm.rank>0:
            return
        self.estimators.save(dirname)

    def print_stats(self,comm,pcontrol):
        if comm.rank>0:
            return
        ttot = self.tortho + self.tprop_update + self.tprop_barrier + self.tpopc + self.testim
        print(f'total={ttot}, orth={self.tortho}, prop={self.tprop_update}, barrier={self.tprop_barrier}, pop ctr={self.tpopc}, estimate={self.testim}')
        if self.params.pop_control_method!='stochastic_reconfiguration':
            return
        Neff = pcontrol.Neff
        Neff = max(Neff),min(Neff)
        pcontrol.Neff = []
        Ndistinct = pcontrol.Ndistinct
        Ndistinct = max(Ndistinct),min(Ndistinct)
        pcontrol.Ndistinct = []
        w = self.estimators.log_average_weights
        w = max(w),min(w)
        w = float(numpy.exp(w[0])),float(numpy.exp(w[1]))
        print(f'wmean={w},Neff={Neff},Ndistinct={Ndistinct}')
