#!/usr/bin/python
# -*- coding: latin-1 -*-
"""
Limb darkening profiles used by the Stage 5 light curve models.
"""
import inspect

import numpy as np


def ld_profile(name='quadratic', latex=False, use_gen_ld='batman'):
    """Define the function to fit the limb darkening profile.

    Parameters
    ----------
    name : str; optional
        The name of the limb darkening profile function to use,
        including 'uniform', 'linear', 'quadratic', 'kipping2013',
        'squareroot', 'logarithmic', 'exponential', '3-parameter',
        and '4-parameter'. Defaults to 'quadratic'.
    latex : bool; optional
        Return the function as a LaTeX formatted string. Defaults to False.
    use_gen_ld : str; optional
        Which tool will be doing the limb darkening modelling from
        ['batman', 'exotic-ld']. Defaults to 'batman'.

    Returns
    -------
    function
        The corresponding function for the given profile.
        Returned if latex==False.
    OR str
        A string representation of the corresponding function
        for the given profile. Returned if latex==True.

    References
    ----------
    https://www.cfa.harvard.edu/~lkreidberg/batman/tutorial.html#limb-darkening-options
    https://exotic-ld.readthedocs.io/en/latest/views/quick_start.html
    """
    # Supported profiles a la BATMAN and/or POET
    names = ['uniform', 'linear', 'quadratic', 'kipping2013', 'squareroot',
             'logarithmic', 'exponential', '3-parameter', '4-parameter']

    # Generated profiles by exotic-ld
    exotic_ld_names = ['linear', 'quadratic', '3-parameter', '4-parameter']
    if use_gen_ld == 'exotic-ld':
        names = exotic_ld_names

    # Check that the profile is supported
    if name in names:

        if name == 'uniform':
            profile = uniform
        elif name == 'linear':
            profile = linear
        elif name == 'quadratic':
            profile = quadratic
        elif name == 'kipping2013':
            profile = kipping2013
        elif name == 'squareroot':
            profile = square_root
        elif name == 'logarithmic':
            profile = logarithmic
        elif name == 'exponential':
            profile = exponential
        elif name == '3-parameter':
            profile = three_parameter
        elif name == '4-parameter':
            profile = four_parameter

        if latex:
            profile = inspect.getsource(profile).replace('\n', '')
            profile = profile.replace('\\', '').split('return ')[1]

            for i, j in [('**', '^'), ('m', r'\mu'), (' ', ''), ('np.', '\\'),
                         ('0.5', '{0.5}'), ('1.5', '{1.5}')]:
                profile = profile.replace(i, j)

        return profile
    else:
        raise Exception(f"'{name}' is not a supported profile by "
                        f"'{use_gen_ld}'. Try {names}")


def configure_limb_darkening(model, *, ld_from_S4=None, ld_from_file=None,
                             ld_coeffs=None, log=None):
    """Configure the limb-darkening law and apply supplied coefficients.

    Parameters
    ----------
    model : Model
        Transit model whose EPF specifies the limb-darkening law. When
        supplying coefficients, the model must also provide fitted channel
        indices, EPF parameter names, and the ``recenter_ld_prior`` setting.
    ld_from_S4 : str, optional
        Stage 4 coefficient source, such as ``'exotic-ld'``. When supplied,
        the law selects a coefficient array from ``ld_coeffs``.
    ld_from_file : str or os.PathLike, optional
        Path identifying a custom coefficient file. The caller loads the
        file into ``ld_coeffs``. Stage 4 coefficients take precedence when
        both sources are specified.
    ld_coeffs : ndarray or sequence of ndarray, optional
        For a custom file, a two-dimensional array with one row per
        wavelength channel and one column per coefficient. For Stage 4,
        supply the arrays for the available laws in order of coefficient
        count, starting with the linear law.
    log : Logedit, optional
        Logger that records the coefficient applied to each parameter.

    Notes
    -----
    Sets the model's coefficient names and source attributes in place.
    When a source is supplied, it also updates the EPF values for
    coefficients present in the model. If ``recenter_ld_prior`` is enabled,
    the mean of each associated normal prior is updated to the new value.
    """
    model.ld_from_S4 = ld_from_S4
    model.ld_from_file = ld_from_file
    profile = ld_profile(model.parameters.limb_dark.value,
                         use_gen_ld=ld_from_S4)
    ncoeffs = len(inspect.signature(profile).parameters) - 1
    model.coeffs = [f'u{index + 1}' for index in range(ncoeffs)]
    if not (ld_from_S4 or ld_from_file):
        return

    model.ld_array = ld_coeffs
    values = ld_coeffs[ncoeffs - 1] if ld_from_S4 else ld_coeffs
    parameter_indices = {name: index
                         for index, name in enumerate(model.paramtitles)}
    if log is not None:
        log.writelog('Using the following limb-darkening values:')
    for position, chan in enumerate(model.fitted_channels):
        for index, name in enumerate(model.coeffs):
            if name not in parameter_indices:
                continue
            key = model.longparamlist[position][parameter_indices[name]]
            value = values[chan][index]
            if log is not None:
                log.writelog(f'{key}: {value}')
            entry = model.parameters.dict[key]
            entry[0] = value
            if entry[-1] == 'N' and model.recenter_ld_prior:
                entry[-3] = value
            setattr(model.parameters, key, entry)


def uniform(m):
    """Uniform limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    return 1.


def linear(m, c1):
    """Linear limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.
    c1 : float
        The limb darkening coefficient.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    return 1. - c1*(1.-m)


def quadratic(m, c1, c2):
    """Quadratic limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.
    c1 : float
        The first limb darkening coefficient.
    c2 : float
        The second limb darkening coefficient.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    return 1. - c1*(1.-m) - c2*(1.-m)**2


def kipping2013(m, c1, c2):
    """Reparameterized Quadratic (Kipping 2013) limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.
    c1 : float
        The first limb darkening coefficient.
    c2 : float
        The second limb darkening coefficient.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    u1 = 2*np.sqrt(c1)*c2
    u2 = np.sqrt(c1)*(1-2*c2)
    return 1. - u1*(1.-m) - u2*(1.-m)**2


def square_root(m, c1, c2):
    """Squareroot limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.
    c1 : float
        The first limb darkening coefficient.
    c2 : float
        The second limb darkening coefficient.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    return 1. - c1*(1.-m) - c2*(1.-np.sqrt(m))


def logarithmic(m, c1, c2):
    """Logarithmic limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.
    c1 : float
        The first limb darkening coefficient.
    c2 : float
        The second limb darkening coefficient.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    return 1. - c1*(1.-m) - c2*m*np.log(m)


def exponential(m, c1, c2):
    """Exponential limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.
    c1 : float
        The first limb darkening coefficient.
    c2 : float
        The second limb darkening coefficient.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    return 1. - c1*(1.-m) - c2/(1.-np.e**m)


def three_parameter(m, c1, c2, c3):
    """3-parameter limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.
    c1 : float
        The first limb darkening coefficient.
    c2 : float
        The second limb darkening coefficient.
    c3 : float
        The third limb darkening coefficient.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    return 1. - c1*(1.-m) - c2*(1.-m**1.5) - c3*(1.-m**2)


def four_parameter(m, c1, c2, c3, c4):
    """4-parameter limb darkening.

    Parameters
    ----------
    m : ndarray, float
        The normalized radial coordinate.
    c1 : float
        The first limb darkening coefficient.
    c2 : float
        The second limb darkening coefficient.
    c3 : float
        The third limb darkening coefficient.
    c4 : float
        The fourth limb darkening coefficient.

    Returns
    -------
    ndarray, float
        The relative intensity of the star at each position m.
    """
    return (1. - c1*(1.-m**0.5) - c2*(1.-m)
            - c3*(1.-m**1.5) - c4*(1.-m**2))
