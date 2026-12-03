import torch

from generative_lib.consistency_model.trainer.base import BaseConsistencyModelTrainer


class ImprovedConsistencyModelTrainer(BaseConsistencyModelTrainer):
    """Trainer for ``ImprovedConsistencyModel``.

    iCT's teacher is the online model itself (target EMA rate 0), so the target model carries no averaging; samples
    come from the separate EMA of the online weights (``ema_decay``) instead.
    """

    def get_sampling_model(self) -> torch.nn.Module:
        """Returns the EMA of the online model.

        Returns:
            The EMA model used for iCT sampling.
        """
        return self.ema_model
