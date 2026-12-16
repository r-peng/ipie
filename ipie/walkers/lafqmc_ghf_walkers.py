"""GHF walkers for LAFQMC: orbitals phi (w, 2M, N) [up block; down block], with a GHF trial
(one shared frame). The kernels are those of lafqmc_uhf_walkers."""
import numpy as np

from ipie.walkers.lafqmc_uhf_walkers import UHFWalkers, qr, Channels, IDENTITY

class GHFWalkers(UHFWalkers):

    def spin_orbitals(self,s):
        """View of the rows of spin s (w, M, N)."""
        M = self.nbasis
        return self.phi[:,:M] if s==0 else self.phi[:,M:]

    def _spin_columns(self,s):
        return slice(None)

    def _orbital_blocks(self):
        return [self.phi]

    def _check_trial(self,trial):
        if trial.frame!='ghf':
            raise NotImplementedError('GHF walkers need a GHF trial')
        super()._check_trial(trial)

    def _load_phi(self,phi):
        self.phi = np.asarray(phi)
