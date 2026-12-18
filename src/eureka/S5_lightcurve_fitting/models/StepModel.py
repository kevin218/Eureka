import numpy as np

from ...lib.split_channels import split
from .Model import Model


class StepModel(Model):
    """Model for step-functions in time"""
    def __init__(self, **kwargs):
        """Initialize the step-function model.

        Parameters
        ----------
        **kwargs : dict
            Additional parameters to pass to
            eureka.S5_lightcurve_fitting.models.Model.__init__().
        """
        # Inherit from Model class
        super().__init__(**kwargs)
        self.name = 'step'

        # Define model type (physical, systematic, other)
        self.modeltype = 'systematic'

    @property
    def time(self):
        """A getter for the time."""
        return self._time

    @time.setter
    def time(self, time_array):
        """Set the evaluation time axis and mask nonfinite times.

        Parameters
        ----------
        time_array : array_like or None
            Stage 5 fit times after applying ``time_offset``. Their origin
            is preserved, and ``time_local`` aliases the resulting axis.
            None clears both axes.
        """
        self._time = (None if time_array is None else
                      np.ma.masked_invalid(time_array))
        self.time_local = self._time

    def _index_set_for_chan(self, chan):
        """Discover usable step indices for a given channel.

        Enumerate integer indices ``N`` present in any ``step{N}*`` or
        ``steptime{N}*`` key. For each candidate ``N``, use
        ``_get_param_value(..., default=None, chan=chan)`` to apply the
        standard precedence (``wl > ch > base``) and keep those where *both*
        a step and a steptime resolve to defined values.

        Parameters
        ----------
        chan : int
            Real channel id.

        Returns
        -------
        list of int
            Sorted indices where both step and steptime are defined after
            resolution for this (chan, wl).
        """
        if getattr(self, "parameters", None) is None:
            return []

        keys = list(self.parameters.dict.keys())

        # Collect every integer N appearing after 'step' or 'steptime'
        # and before any suffix (first non-digit).
        cand = set()
        for k in keys:
            if k.startswith('step'):
                rest = k[4:]
            elif k.startswith('steptime'):
                rest = k[8:]
            else:
                continue
            digits = []
            for ch_ in rest:
                if ch_.isdigit():
                    digits.append(ch_)
                else:
                    break
            if digits:
                cand.add(int(''.join(digits)))

        out = []
        for n in sorted(cand):
            has_step = self._get_param_value(f'step{n}', default=None,
                                             chan=chan) is not None
            has_time = self._get_param_value(f'steptime{n}', default=None,
                                             chan=chan) is not None
            if has_step and has_time:
                out.append(n)
        return out

    def _read_steps_for_chan(self, chan):
        """Read and sort step pairs for a given channel.

        For each index ``N`` discovered by ``_index_set_for_chan``,
        read values via ``_get_param_value`` using the same key rules
        as in ``_match_and_index``. Pairs with zero amplitude are
        skipped. The result is sorted by step time.

        Parameters
        ----------
        chan : int
            Real channel id.

        Returns
        -------
        list of tuple
            A list of ``(t_step, step)`` pairs sorted by ``t_step``.
        """
        idxs = self._index_set_for_chan(chan)
        pairs = []

        for n in idxs:
            # Resolve values for this channel (None if missing)
            step = self._get_param_value(f'step{n}', default=None,
                                         chan=chan)
            tstep = self._get_param_value(f'steptime{n}', default=None,
                                          chan=chan)
            if step is None or tstep is None or step == 0.0:
                continue
            pairs.append((tstep, step))

        # Ensure deterministic application order.
        pairs.sort(key=lambda x: x[0])
        return pairs

    def eval(self, channel=None, **kwargs):
        """Apply cumulative flux steps on the Stage 5 fit time axis.

        Each step changes the normalized flux at and after its ``steptime#``.
        Step times use the fit's time units and origin, including in
        multi-visit white-light fits.

        Parameters
        ----------
        channel : int or None, optional
            Channel ID to evaluate. None evaluates all fitted channels.
        **kwargs
            ``time`` supplies the fit time array when ``self.time`` is unset.

        Returns
        -------
        flux : numpy.ma.MaskedArray
            Model values with a baseline of one and the mask of the input
            times. Results for multiple channels are concatenated in fitted
            channel order.
        """
        nchan, channels = self._channels(channel)

        # Get the time
        if self.time is None:
            self.time = kwargs.get('time')

        pieces = []
        for chan in channels:
            t = self.time
            if self.multwhite:
                # Split the arrays that have lengths of the original time axis
                t = split([t], self.nints, chan)[0]

            lcpiece = np.ma.ones(t.shape)
            for tstep, step in self._read_steps_for_chan(chan):
                mask = t >= tstep
                lcpiece[mask] += step

            lcpiece = np.ma.masked_where(np.ma.getmaskarray(t), lcpiece)
            pieces.append(lcpiece)

        if len(pieces) == 1:
            return pieces[0]
        else:
            return np.ma.concatenate(pieces)
