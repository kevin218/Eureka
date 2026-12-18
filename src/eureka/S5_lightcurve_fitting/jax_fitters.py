import sys
from copy import deepcopy
from io import StringIO
from time import perf_counter

import arviz
import numpy as np
from astropy import table

try:
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro_ext
    from numpyro.infer import MCMC, NUTS
    from numpyro.infer.util import log_density, log_likelihood

    from .jax_models.JaxModel import build_scatter_array_jax
except ModuleNotFoundError:
    # jax hasn't been installed
    pass

from ..lib.split_channels import get_trim
from . import plots_s5 as plots
from .fitters import group_variables, load_old_fitparams, save_fit
from .jax_models.JaxModel import make_numpyro_composite_model
from .likelihood import computeRedChiSq


def numpyro_lnprob(numpyro_model, lc, freenames, values):
    """Evaluate the fitted NumPyro log posterior density.

    Parameters
    ----------
    numpyro_model : callable
        Model returned by ``make_numpyro_composite_model``.
    lc : eureka.S5_lightcurve_fitting.lightcurve.LightCurve
        The lightcurve data object.
    freenames : iterable
        The names of the fitted parameters.
    values : array-like
        The fitted parameter values, ordered as ``freenames``.

    Returns
    -------
    float
        The unnormalized log posterior density, or ``-np.inf`` when a value
        lies outside its prior support or the density is not finite.
    """
    params = dict(zip(freenames, values))
    density, trace = log_density(
        numpyro_model, (lc.time, lc.flux, lc.unc), {}, params)
    # NumPyro does not apply support constraints when scoring fixed values.
    for site in trace.values():
        if (site['type'] == 'sample' and not site['is_observed'] and
                not np.all(np.asarray(site['fn'].support(site['value'])))):
            return -np.inf
    density = float(density)
    return density if np.isfinite(density) else -np.inf


def jaxnsfitter(lc, model, meta, log, **kwargs):
    """Fit a JAX composite model with nested sampling and save its posterior.

    JAXNS samples a unit cube, which is mapped into the same normalized
    parameter priors used by the NumPyro fitters. Only observation likelihood
    terms are evaluated inside the nested sampler.
    """
    try:
        from jaxns.core import NestedSampler
        from jaxns.depth_condition import DepthCondition
        from jaxns.model import Model
        from jaxns.priors import Prior
        from tensorflow_probability.substrates.jax.distributions import Uniform
    except ImportError as exc:
        raise ImportError(
            'The jaxns fitter requires JAXNS 3. Install the optional '
            "dependencies with `python -m pip install -e '.[jaxns]'`."
        ) from exc

    freenames = lc.freenames
    if not len(freenames):
        raise ValueError('jaxns requires at least one free parameter.')
    priors = []
    for name in freenames:
        parameter = getattr(model.parameters, name)
        if parameter.prior is None:
            raise ValueError(f'jaxns requires a proper EPF prior for {name}.')
        first, second = np.asarray(
            [parameter.priorpar1, parameter.priorpar2], dtype=float)
        minimum = first if parameter.prior in ('U', 'LU') else 0
        if not np.isfinite([first, second]).all() or second <= minimum:
            raise ValueError(f'Invalid jaxns prior parameters for {name}.')
        priors.append(model._prior_distribution(parameter, name))

    data = tuple(np.ma.filled(values, np.nan)
                 for values in (lc.time, lc.flux, lc.unc))
    numpyro_model = make_numpyro_composite_model(model, *data)
    cube = Prior(Uniform(jnp.zeros(len(priors)), jnp.ones(len(priors))),
                 name='unit_cube')

    def transform_prior(unit):
        # Keep inverse CDFs finite at the endpoints of unbounded priors.
        eps = jnp.finfo(unit.dtype).eps
        unit = jnp.clip(unit, eps, 1 - eps)
        return {name: prior.icdf(value)
                for name, prior, value in zip(freenames, priors, unit)}

    def nested_model(time, flux, unc):
        params = transform_prior(cube.realise())
        terms = log_likelihood(numpyro_model, params, time, flux, unc,
                               batch_ndims=0)
        density = sum(jnp.sum(value) for value in terms.values())
        return jnp.where(jnp.isfinite(density), density, -jnp.inf)

    sampler = NestedSampler(
        model=Model(prior_model=nested_model),
        root_allocation_degree=meta.jaxns_nlive,
        max_samples=meta.jaxns_max_samples,
        depth_condition=DepthCondition(dlogZ=meta.jaxns_remaining_evidence),
    )
    key = jax.random.PRNGKey(meta.jaxns_seed)
    run_key, posterior_key = jax.random.split(key)
    log.writelog('Running JAXNS nested sampler...')
    state = sampler.run(key=run_key, args=data)
    reason = int(state.termination_reason)
    if reason:
        raise RuntimeError(
            f'JAXNS stopped before reaching the requested evidence threshold '
            f'(termination code {reason}). '
            'If the sample limit was reached, increase jaxns_max_samples.')

    results = state.to_result().trim()
    evidence = float(results.log_Z_mean)
    evidence_uncertainty = float(results.log_Z_uncert)
    if not np.isfinite([evidence, evidence_uncertainty]).all():
        raise RuntimeError('JAXNS did not produce a finite evidence estimate.')
    posterior = results.resample(meta.jaxns_num_samples, key=posterior_key)
    draws = jax.vmap(transform_prior)(posterior.X_samples['unit_cube'])
    samples = np.column_stack([np.asarray(draws[name]) for name in freenames])
    if not np.isfinite(samples).all():
        raise RuntimeError('JAXNS returned non-finite posterior samples.')

    lower, fit_params, upper = np.percentile(samples, [16, 50, 84], axis=0)
    summary = table.Table(
        [freenames, samples.mean(axis=0), lower - fit_params,
         upper - fit_params, lower, fit_params, upper],
        names=('Parameter', 'Mean', '-1sigma', '+1sigma',
               '16th', '50th', '84th'),
    )
    best_model = deepcopy(model)
    best_model.update(fit_params)
    best_model.errs = dict(zip(freenames, samples.std(axis=0)))
    best_model.fitter = 'jaxns'
    best_model.fit_params = fit_params
    time, _, unc = data
    lc.unc_fit = np.asarray(build_scatter_array_jax(
        unc, time, lc.nints, best_model.fitted_channels,
        best_model.nchannel_fitted, best_model.multwhite,
        best_model._prepare_param_dict()))
    stats = {
        'log_evidence': evidence,
        'log_evidence_uncertainty': evidence_uncertainty,
        'posterior_ess': float(results.ess),
        'likelihood_evaluations': int(
            results.total_num_likelihood_evaluations),
    }
    save_fit(meta, lc, best_model, 'jaxns', summary, freenames, samples,
             sample_attrs=stats)
    log.writelog(f'JAXNS log evidence: {evidence:.6g} +/- '
                 f'{evidence_uncertainty:.6g}. Posterior ESS: '
                 f'{stats["posterior_ess"]:.1f}.')
    best_model.chi2red = computeRedChiSq(lc, log, best_model, meta, freenames)

    if meta.isplots_S5 >= 1:
        plots.plot_fit(lc, best_model, meta, fitter='jaxns')
        if best_model.GP:
            plots.plot_GP_components(lc, best_model, meta, fitter='jaxns')
    if meta.isplots_S5 >= 5:
        plots.plot_corner(samples, lc, meta, freenames, fitter='jaxns')
    return best_model


def jaxoptfitter(lc, model, meta, log, calling_function='jaxopt',
                 **kwargs):
    """Optimize the posterior using ``numpyro_ext.optim.optimize``.

    Parameters
    ----------
    lc: eureka.S5_lightcurve_fitting.lightcurve.LightCurve
        The lightcurve data object
    model: eureka.S5_lightcurve_fitting.jax_models.CompositeJaxModel
        The composite model to fit
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log: logedit.Logedit
        The open log in which notes from this step can be added.
    calling_function: str; optional
        The fitter that is being run (e.g., may be 'emcee' if running lsqfitter
        to initialize emcee walkers). Defaults to 'jaxopt'.
    **kwargs:
        Arbitrary keyword arguments.

    Returns
    -------
    best_model: eureka.S5_lightcurve_fitting.jax_models.CompositeJaxModel
        The composite model after fitting

    Raises
    ------
    RuntimeError
        If the optimizer returns no status, fails to converge, or returns
        a non-finite objective or parameter value.
    """
    # Group the different variable types
    freenames = lc.freenames
    freepars, _, _, _, indep_vars = group_variables(model)
    if meta.old_fitparams is not None:
        freepars = load_old_fitparams(lc, meta, log, freenames, 'jaxopt')

    start = {name: val for name, val in zip(freenames, freepars)}

    # Set the model parameters to their starting values
    model.update(freepars)

    # Build a functional numpyro model from the composite model
    numpyro_model = make_numpyro_composite_model(
        model, lc.time, lc.flux, lc.unc)

    start_lnprob = numpyro_lnprob(numpyro_model, lc, freenames, freepars)
    log.writelog(
        f'Starting lnprob: {start_lnprob}',
        mute=(not meta.verbose),
    )

    # Plot starting point
    if meta.isplots_S5 >= 1:
        plots.plot_fit(
            lc, model, meta,
            fitter=calling_function + 'StartingPoint',
        )
        if model.GP:
            plots.plot_GP_components(
                lc, model, meta,
                fitter=calling_function + 'StartingPoint',
            )

    # Plot star spots starting point
    if 'fleck_tr' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        plots.plot_fleck_star(
            lc, model, meta,
            fitter=calling_function + 'StartingPoint',
        )
    if 'starry' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        if 'spotrad' in model.longparamlist[0]:
            plots.plot_starry_star(
                lc, model, meta,
                fitter=calling_function + 'StartingPoint',
            )

    # Plot Harmonica string starting point
    if 'harmonica_tr' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        plots.plot_harmonica_string(
            lc, model, meta,
            fitter=calling_function + 'StartingPoint',
        )

    # Add some extra fitting controls
    optimizer = numpyro_ext.optim.JAXOptMinimize(
        method=meta.lsq_method,
        tol=meta.lsq_tol,
        maxiter=meta.lsq_maxiter,
    )
    # Initialize the optimizer
    run_optim = numpyro_ext.optim.optimize(
        numpyro_model,
        init_strategy=numpyro.infer.init_to_value(values=start),
        optimizer=optimizer,
        return_info=True,
    )

    log.writelog('Running jaxopt optimizer...')
    map_soln, info = run_optim(
        jax.random.PRNGKey(0),
        lc.time,
        lc.flux,
        lc.unc,
    )

    fit_params = np.array([map_soln[name] for name in freenames])
    if info is None:
        message = 'jaxopt failed: the optimizer did not return a status.'
        log.writelog(message)
        raise RuntimeError(message)
    termination = (f'{meta.lsq_method}: status {info.status}, '
                   f'{info.iter_num} iterations, objective {info.fun_val}')
    if (not info.success or not np.isfinite(info.fun_val)
            or not np.all(np.isfinite(fit_params))):
        message = ('jaxopt failed to find a finite, converged fit '
                   f'({termination}).')
        log.writelog(message)
        raise RuntimeError(message)
    log.writelog(f'jaxopt converged ({termination}).')

    model.update(fit_params)
    lc.unc_fit = np.asarray(build_scatter_array_jax(
        lc.unc, lc.time, lc.nints, model.fitted_channels,
        model.nchannel_fitted, model.multwhite, model._prepare_param_dict()))

    t_results = table.Table(
        [freenames, fit_params],
        names=('Parameter', 'Mean'),
    )

    # Save the fit ASAP
    save_fit(meta, lc, model, calling_function, t_results, freenames)

    end_lnprob = numpyro_lnprob(numpyro_model, lc, freenames, fit_params)
    log.writelog(
        f'Ending lnprob: {end_lnprob}',
        mute=(not meta.verbose),
    )

    # Compute reduced chi-squared
    chi2red = computeRedChiSq(lc, log, model, meta, freenames)

    log.writelog('\nJAXOPT RESULTS:')
    for i, name in enumerate(freenames):
        if 'scatter_mult' in name:
            chan = name.split('_ch')[-1].split('_')[0]
            if chan.isnumeric():
                chan = int(chan)
            else:
                chan = 0
            trim1, trim2 = get_trim(meta.nints, chan)
            unc = np.ma.median(lc.unc[trim1:trim2])
            scatter_ppm = 1e6 * fit_params[i] * unc
            log.writelog(f'{name}: {fit_params[i]}; {scatter_ppm} ppm')
        else:
            log.writelog(f'{name}: {fit_params[i]}')
    if meta.pixelsampling:
        log.writelog('\nSpherical Harmonic Basis:')

        for chan in range(model.nchannel_fitted):
            if chan == 0:
                chankey = ''
            else:
                chankey = f'_ch{chan}'
            if model.nchannel_fitted > 1:
                log.writelog(f'  Channel {chan + 1}:')
                padding = '    '
            else:
                padding = '  '
            log.writelog(f'{padding}fp: {map_soln["fp" + chankey]}')
            for ell in range(1, meta.ydeg + 1):
                for m in range(-ell, ell + 1):
                    name = f'Y{ell}{m}'
                    log.writelog(
                        f'{padding}{name}: '
                        f'{map_soln[name + chankey][0]}',
                    )
    log.writelog('')

    # Plot fit
    if meta.isplots_S5 >= 1:
        plots.plot_fit(lc, model, meta, fitter=calling_function)

    # Plot star spots
    if 'fleck_tr' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        plots.plot_fleck_star(lc, model, meta, fitter=calling_function)
    if 'starry' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        if 'spotrad' in model.longparamlist[0]:
            plots.plot_starry_star(lc, model, meta, fitter=calling_function)

    # Plot Harmonica string
    if 'harmonica_tr' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        plots.plot_harmonica_string(lc, model, meta, fitter=calling_function)

    # Plot GP fit + components
    if model.GP and meta.isplots_S5 >= 1:
        plots.plot_GP_components(lc, model, meta, fitter=calling_function)

    # Zoom in on phase variations
    if (
        meta.isplots_S5 >= 1
        and (
            'Y10' in freenames or 'Y10' in indep_vars
            or 'Y11' in freenames or 'Y11' in indep_vars
            or 'Y1-1' in freenames or 'Y1-1' in indep_vars
            or 'sinusoid_pc' in meta.run_myfuncs
            or 'quasilambert_pc' in meta.run_myfuncs
        )
    ):
        plots.plot_phase_variations(
            lc, model, meta, fitter=calling_function,
        )

    # FINDME: Not yet implemented
    # if meta.pixelsampling and meta.isplots_S5 >= 1:
    #     eclipse_maps = map_soln['map'][np.newaxis]
    #     plots.plot_eclipse_map(lc, eclipse_maps, meta,
    #                            fitter=calling_function)

    # Make RMS time-averaging plot
    if meta.isplots_S5 >= 3 and calling_function == 'jaxopt':
        # This plot is only really useful if you're actually using the
        # jaxopt fitter, otherwise don't make it
        plots.plot_rms(lc, model, meta, fitter=calling_function)

    # Plot residuals distribution
    if meta.isplots_S5 >= 3 and calling_function == 'jaxopt':
        plots.plot_res_distr(lc, model, meta, fitter=calling_function)

    model.chi2red = chi2red
    model.fit_params = fit_params

    return deepcopy(model)


def nutsfitter(lc, model, meta, log, **kwargs):
    """Perform sampling using numpyro's NUTS sampler.

    Parameters
    ----------
    lc : eureka.S5_lightcurve_fitting.lightcurve.LightCurve
        The lightcurve data object
    model : eureka.S5_lightcurve_fitting.models.CompositeModel
        The composite model to fit
    meta : eureka.lib.readECF.MetaClass
        The metadata object
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    **kwargs : dict
        Arbitrary keyword arguments.

    Returns
    -------
    best_model : eureka.S5_lightcurve_fitting.models.CompositeModel
        The composite model after fitting
    """
    # Group the different variable types
    freenames = lc.freenames
    freepars, _, _, _, indep_vars = group_variables(model)
    if meta.old_fitparams is not None:
        freepars = load_old_fitparams(lc, meta, log, freenames, 'jaxopt')
    ndim = len(freenames)

    # Set the model parameters to their starting values
    model.update(freepars)

    if meta.jaxopt_first:
        # Only call exoplanet fitter first if asked
        log.writelog('\nCalling jaxoptfitter first...')
        # RUN exoplanet optimizer
        exo_sol = jaxoptfitter(
            lc, model, meta, log,
            calling_function='nuts_jaxopt',
            **kwargs,
        )

        freepars = exo_sol.fit_params
        model.update(freepars)

    start = {name: val for name, val in zip(freenames, freepars)}

    # Build a functional numpyro model from the composite model
    numpyro_model = make_numpyro_composite_model(
        model, lc.time, lc.flux, lc.unc)

    start_lnprob = numpyro_lnprob(numpyro_model, lc, freenames, freepars)
    log.writelog(
        f'Starting lnprob: {start_lnprob}',
        mute=(not meta.verbose),
    )

    # Plot starting point
    if meta.isplots_S5 >= 1:
        plots.plot_fit(lc, model, meta, fitter='nutsStartingPoint')
        # Plot GP starting point
        if model.GP:
            plots.plot_GP_components(
                lc, model, meta,
                fitter='nutsStartingPoint',
            )

    # Plot star spots starting point
    if 'fleck_tr' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        plots.plot_fleck_star(lc, model, meta, fitter='nutsStartingPoint')
    if 'starry' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        if 'spotrad' in model.longparamlist[0]:
            plots.plot_starry_star(lc, model, meta, fitter='nutsStartingPoint')

    # Plot Harmonica string starting point
    if 'harmonica_tr' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        plots.plot_harmonica_string(
            lc, model, meta,
            fitter='nutsStartingPoint',
        )

    if meta.ncpu > 1:
        nhost = min([meta.ncpu, meta.chains])
        numpyro.set_host_device_count(nhost)
        chain_method = 'parallel'
    else:
        chain_method = 'sequential'

    kernel = NUTS(
        numpyro_model,
        dense_mass=meta.dense_mass,
        regularize_mass_matrix=meta.nuts_regularize_mass_matrix,
        init_strategy=numpyro.infer.init_to_value(values=start),
    )
    mcmc = MCMC(
        sampler=kernel,
        num_warmup=meta.run_nburn,
        num_samples=meta.run_nsteps,
        num_chains=meta.chains,
        chain_method=chain_method,
    )
    log.writelog(
        f"Running NumPyro's NUTS sampler ({meta.chains} chains, "
        f"{mcmc.chain_method}, {meta.run_nburn} warmup and "
        f"{meta.run_nsteps} draws per chain)...")
    log.writelog(f'NUTS mass matrix: dense_mass={meta.dense_mass!r}, '
                 'nuts_regularize_mass_matrix='
                 f'{meta.nuts_regularize_mass_matrix}.')
    sampling_start = perf_counter()
    mcmc.run(jax.random.PRNGKey(1), lc.time, lc.flux, lc.unc,
             extra_fields=('num_steps',))
    samples_dict = mcmc.get_samples()
    # Wait for multi-threaded execution to finish before continuing
    jax.block_until_ready(samples_dict)
    elapsed = perf_counter() - sampling_start
    steps = np.asarray(mcmc.get_extra_fields()['num_steps'])
    median, p90 = np.percentile(steps, [50, 90])
    log.writelog(
        f'NUTS warmup and sampling took {elapsed:.1f} s. '
        f'Leapfrog steps per posterior draw: median {median:.0f}, '
        f'90th percentile {p90:.0f}.')

    # Log detailed convergence and sampling statistics
    sys.stderr.flush()
    sys.stdout.flush()
    log.writelog(
        '\n\nNUTS sampling statistics:',
        mute=(not meta.verbose),
        end='',
    )
    # Need to temporarily redirect stdout since mcmc.print_summary() prints
    # to stdout rather than returning a string
    old_stdout = sys.stdout
    sys.stdout = mystdout = StringIO()
    mcmc.print_summary()
    sys.stdout = old_stdout
    log.writelog(mystdout.getvalue(), mute=(not meta.verbose))

    # FINDME: Currently unused code, but could be used to make some other
    # potentially helpful figures
    # (see https://python.arviz.org/en/latest/api/plots.html)
    # posterior_predictive = numpyro.infer.Predictive(model, samples)(
    #     jax.random.PRNGKey(2), lc.time, lc.flux, lc.unc, freepars)
    # prior = numpyro.infer.Predictive(model, num_samples=500)(
    #     jax.random.PRNGKey(3), lc.time, lc.flux, lc.unc, freepars)
    # trace_az = arviz.from_numpyro(
    #     mcmc, prior=prior, posterior_predictive=posterior_predictive)

    trace_az = arviz.from_numpyro(mcmc)
    samples = np.hstack(
        [samples_dict[name].reshape(-1, 1) for name in freenames],
    )

    # Record median + percentiles
    q = np.percentile(samples, [16, 50, 84], axis=0)
    fit_params = q[1]  # median
    mean_params = np.mean(samples, axis=0)
    errs = np.std(samples, axis=0)

    t_results = table.Table(
        [freenames, mean_params, q[0] - q[1], q[2] - q[1],
         q[0], fit_params, q[2]],
        names=('Parameter', 'Mean', '-1sigma', '+1sigma',
               '16th', '50th', '84th'),
    )
    upper_errs = q[2] - q[1]
    lower_errs = q[1] - q[0]

    model.update(fit_params)
    model.errs = dict(zip(freenames, errs))
    lc.unc_fit = np.asarray(build_scatter_array_jax(
        lc.unc, lc.time, lc.nints, model.fitted_channels,
        model.nchannel_fitted, model.multwhite, model._prepare_param_dict()))

    # Save the fit ASAP so plotting errors don't make you lose everything
    save_fit(meta, lc, model, 'nuts', t_results, freenames, samples)

    end_lnprob = numpyro_lnprob(numpyro_model, lc, freenames, fit_params)
    log.writelog(
        f'Ending lnprob: {end_lnprob}',
        mute=(not meta.verbose),
    )

    # Compute reduced chi-squared
    chi2red = computeRedChiSq(lc, log, model, meta, freenames)

    log.writelog('\nNUTS RESULTS:')
    for i in range(ndim):
        name = freenames[i]
        if 'scatter_mult' in name:
            chan = name.split('_ch')[-1].split('_')[0]
            if chan.isnumeric():
                chan = int(chan)
            else:
                chan = 0
            trim1, trim2 = get_trim(meta.nints, chan)
            unc = np.ma.median(lc.unc[trim1:trim2])
            scatter_ppm = 1e6 * fit_params[i] * unc
            scatter_ppm_upper = 1e6 * upper_errs[i] * unc
            scatter_ppm_lower = 1e6 * lower_errs[i] * unc
            log.writelog(
                f'{name}: {fit_params[i]} (+{upper_errs[i]}, '
                f'-{lower_errs[i]}); {scatter_ppm} '
                f'(+{scatter_ppm_upper}, -{scatter_ppm_lower}) ppm',
            )
        else:
            log.writelog(
                f'{name}: {fit_params[i]} '
                f'(+{upper_errs[i]}, -{lower_errs[i]})',
            )

    if meta.pixelsampling:
        log.writelog('\nSpherical Harmonic Basis:')

        for chan in range(model.nchannel_fitted):
            if chan == 0:
                chankey = ''
            else:
                chankey = f'_ch{chan}'
            if model.nchannel_fitted > 1:
                log.writelog(f'  Channel {chan + 1}:')
                padding = '    '
            else:
                padding = '  '

            othernames = ['fp']
            for ell in range(1, meta.ydeg + 1):
                for m in range(-ell, ell + 1):
                    othernames.append(f'Y{ell}{m}')

            for name in othernames:
                values = trace_az.posterior.stack(
                    sample=('chain', 'draw'),
                )[name + chankey][:]
                q = np.percentile(values, [16, 50, 84])
                medval = q[1]
                uppererr = q[2] - q[1]
                lowererr = q[1] - q[0]
                log.writelog(
                    f'{padding}{name}: {medval} '
                    f'(+{uppererr}, -{lowererr})',
                )
    log.writelog('')

    # Plot fit
    if meta.isplots_S5 >= 1:
        plots.plot_fit(lc, model, meta, fitter='nuts')

    # Plot star spots starting point
    if 'fleck_tr' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        plots.plot_fleck_star(lc, model, meta, fitter='nuts')
    if 'starry' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        if 'spotrad' in model.longparamlist[0]:
            plots.plot_starry_star(lc, model, meta, fitter='nuts')

    # Plot Harmonica string
    if 'harmonica_tr' in meta.run_myfuncs and meta.isplots_S5 >= 3:
        plots.plot_harmonica_string(lc, model, meta, fitter='nuts')

    # Plot GP fit + components
    if model.GP and meta.isplots_S5 >= 1:
        plots.plot_GP_components(lc, model, meta, fitter='nuts')

    # Zoom in on phase variations
    if (
        meta.isplots_S5 >= 1
        and (
            'Y10' in freenames or 'Y10' in indep_vars
            or 'Y11' in freenames or 'Y11' in indep_vars
            or 'Y1-1' in freenames or 'Y1-1' in indep_vars
            or 'sinusoid_pc' in meta.run_myfuncs
            or 'quasilambert_pc' in meta.run_myfuncs
        )
    ):
        plots.plot_phase_variations(lc, model, meta, fitter='nuts')

    # FINDME: Not yet implemented
    # Show the inferred planetary brightness map
    # if meta.pixelsampling and meta.isplots_S5 >= 1:
    #     eclipse_maps = np.transpose(trace_az.posterior.stack(
    #         sample=("chain", "draw"))['map'][:], [2, 0, 1])
    #     plots.plot_eclipse_map(lc, eclipse_maps, meta, fitter='nuts')

    # Make RMS time-averaging plot
    if meta.isplots_S5 >= 3:
        plots.plot_rms(lc, model, meta, fitter='nuts')

    if meta.isplots_S5 >= 3:
        # Plot residuals distribution
        plots.plot_res_distr(lc, model, meta, fitter='nuts')

        # Plot trace evolution
        plots.plot_trace(trace_az, model, lc, freenames, meta)

    if meta.isplots_S5 >= 5:
        plots.plot_corner(samples, lc, meta, freenames, fitter='nuts')

        if meta.pixelsampling:
            freenames_temp = np.copy(freenames)
            samples_temp = np.copy(samples)
            for chan in range(model.nchannel_fitted):
                if chan == 0:
                    chankey = ''
                else:
                    chankey = f'_ch{chan}'

                # Grab all the Ylm values
                ylm_names = []
                for ell in range(1, meta.ydeg + 1):
                    for m in range(-ell, ell + 1):
                        ylm_names.append(f'Y{ell}{m}{chankey}')
                ylms = []
                for name in ylm_names:
                    # Grab all the Ylm values from the trace
                    ylms.append(
                        trace_az.posterior.stack(
                            sample=('chain', 'draw'),
                        )[name][:].to_numpy().flatten(),
                    )

                # Replace pixel values with Ylms for a second corner plot
                freenames_ylm = []
                samples_ylm = []
                for i, freename in enumerate(freenames_temp):
                    if f'pixel{chankey}' == freename:
                        # Replace pixel values with Ylm values
                        freenames_ylm.extend(ylm_names)
                        samples_ylm.extend(ylms)
                    elif (
                        f'pixel{chankey}' not in freename
                        or (
                            chan == 0
                            and model.nchannel_fitted > 1
                            and 'pixel_ch' in freename
                        )
                    ):
                        # Keep non-pixel values (or pixel values from
                        # upcoming channels) as they were
                        freenames_ylm.append(freename)
                        samples_ylm.append(samples_temp[:, i])
                samples_ylm = np.array(samples_ylm).T

                # Update temp variables to prepare for next channel
                # (if relevant)
                freenames_temp = np.copy(freenames_ylm)
                samples_temp = np.copy(samples_ylm)

            plots.plot_corner(
                samples_ylm,
                lc,
                meta,
                freenames_ylm,
                fitter='Ylm_nuts',
            )

    model.chi2red = chi2red
    model.fit_params = fit_params

    return deepcopy(model)
