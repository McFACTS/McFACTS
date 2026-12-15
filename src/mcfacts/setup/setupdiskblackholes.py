"""Defines functions to set up initial conditions for black holes in the AGN disk."""

import numpy as np
from mcfast import generate_r

# below three imports added oct 19 2026 (happy halloween!!!) by miranda mccarthy
import pdb
import astropy.units as u
import astropy.constants as c

def setup_disk_blackholes_location_uniform(disk_bh_num, disk_outer_radius, disk_inner_stable_circ_orb, random):
    """Generates initial single BH orbital semi-major axes :math:`r_{g,SMBH}'

    BH semi-major axes are distributed randomly uniformly through disk of radial size :obj:`disk_outer_radius`

    Parameters
    ----------
    disk_bh_num : int
        Integer number of BH initially embedded in disk
    disk_outer_radius : float
        Outer radius of disk :math:`r_{g,SMBH}`
    disk_inner_stable_circ_orb : float
        Inner radius of disk :math:`r_{g,SMBH}`
    random: numpy.random.Generator
        Generator used to generate random numbers
    Returns
    -------
    bh_initial_locations : numpy.ndarray
        Initial BH locations in disk :math:`r_{g,SMBH}` with :obj:`float` type
    """
    #bh_initial_locations = disk_outer_radius * rng.uniform(size=disk_bh_num)
    #sma_too_small = np.where(bh_initial_locations < disk_inner_stable_circ_orb)
    #bh_initial_locations[sma_too_small] = disk_inner_stable_circ_orb
    bh_initial_locations = random.uniform(low=disk_inner_stable_circ_orb,
                                       high=disk_outer_radius,
                                       size=disk_bh_num,
                                       )
    return bh_initial_locations

def setup_disk_blackholes_location_NSC_powerlaw_optimized(disk_bh_num,
                                  disk_radius_outer,
                                  disk_inner_stable_circ_orb,
                                  smbh_mass,
                                  nsc_radius_crit,
                                  nsc_density_index_inner,
                                  nsc_density_index_outer,
                                  random,
                                  volume_scaling=True):
    """Draw initial single black hole orbital semi-major axes :math:`r_{g,SMBH}`
    from a nuclear star cluster with a broken powerlaw density distribution
    (i.e. two slopes).

    Uses a Rust function from mcfast to perform steps 2-5.

    Algorithm:
    1. convert all parsec units to gravitational radii
    2. create a radius array r with the bounds
        minimum = disk_inner_stable_circ_orb
        maximum = disk_radius_outer
    3. create y = f(r) using power law indices
            for r < nsc_radius_crit
            for r > nsc_radius_crit
    4. Optional: scale y by each radial shell's volume
    5. calculate pdf: p(r) = y / sum(y)
    6. draw locations from the pdf:
            `rng.choice(r, size=disk_bh_num, p=y_pdf)`

    Parameters
    ----------
    disk_bh_num : int
        Integer number of black holes in the disk that need locations
    disk_radius_outer : float
        Outer radius of disk :math:`r_{g,SMBH}` in gravitational radii
    disk_inner_stable_circ_orb :
        Inner radius of disk :math:`r_{g,SMBH}` in gravitational radii
    smbh_mass : float
        Mass of the supermassive black hole in solar masses
    nsc_radius_crit : float
        Radius at which the powerlaw index changes in parsecs
    nsc_density_index_inner : int
        Powerlaw index of the nuclear star cluster interior to `nsc_radius_crit`
    nsc_density_index_outer : ing
        Powerlaw index of the nuclear star cluster exterior to `nsc_radius_crit`
    volume_scaling=True : bool
        A switch to normalize by each radial shell's volume such that the total
        probability over the range is 1. When :obj`True`, each radial bin of the
        powerlaw function is multiplied by :math:`\pi r^2 dr`. Default :obj:`True`.

    Returns
    -------
    bh_initial_locations : numpy.ndarray
        Initial BH locations in disk :math:`r_{g,SMBH}` with :obj:`float` type
    """

    # Unit conversions from Parsec to Gravitational radii
    convert_1pc_to_rg_SMBH = 2.e5 * (smbh_mass / 1.e8)**(-1.0)
    # nsc_radius_outer_rg = nsc_radius_outer * convert_1pc_to_rg_SMBH
    nsc_radius_crit_rg = nsc_radius_crit * convert_1pc_to_rg_SMBH

    r, r_pdf = generate_r(disk_inner_stable_circ_orb, disk_radius_outer, 1000000, nsc_radius_crit_rg, nsc_density_index_inner, nsc_density_index_outer, volume_scaling)

    # Ensure the total probabiliy is 1.0 accounting for deviations at machine precision
    if not np.isclose(r_pdf.sum(), 1.0):
        raise ValueError(f"[Setup BH Locs] Sum of p(r) must be less than 1 but is {r_pdf.sum()}.")

    # Draw locations for all the black holes from the r array with the associated probabilities.
    bh_initial_locations = random.choice(r, size=disk_bh_num, p=r_pdf)

    return bh_initial_locations

def setup_disk_blackholes_location_NSC_powerlaw(disk_bh_num,
                                  disk_radius_outer,
                                  disk_inner_stable_circ_orb,
                                  smbh_mass,
                                  nsc_radius_crit,
                                  nsc_density_index_inner,
                                  nsc_density_index_outer,
                                  random,
                                  volume_scaling=True,):
    """Draw initial single black hole orbital semi-major axes :math:`r_{g,SMBH}`
    from a nuclear star cluster with a broken powerlaw density distribution
    (i.e. two slopes).

    Algorithm:
    1. convert all parsec units to gravitational radii
    2. create a radius array r with the bounds
        minimum = disk_inner_stable_circ_orb
        maximum = disk_radius_outer
    3. create y = f(r) using power law indices
            for r < nsc_radius_crit
            for r > nsc_radius_crit
    4. Optional: scale y by each radial shell's volume
    5. calculate pdf: p(r) = y / sum(y)
    6. draw locations from the pdf:
            `rng.choice(r, size=disk_bh_num, p=y_pdf)`

    Parameters
    ----------
    disk_bh_num : int
        Integer number of black holes in the disk that need locations
    disk_radius_outer : float
        Outer radius of disk :math:`r_{g,SMBH}` in gravitational radii
    disk_inner_stable_circ_orb :
        Inner radius of disk :math:`r_{g,SMBH}` in gravitational radii
    smbh_mass : float
        Mass of the supermassive black hole in solar masses
    nsc_radius_crit : float
        Radius at which the powerlaw index changes in parsecs
    nsc_density_index_inner : int
        Powerlaw index of the nuclear star cluster interior to `nsc_radius_crit`
    nsc_density_index_outer : ing
        Powerlaw index of the nuclear star cluster exterior to `nsc_radius_crit`
    random: numpy.random.Generator
        Generator used to generate random numbers
    volume_scaling=True : bool
        A switch to normalize by each radial shell's volume such that the total
        probability over the range is 1. When :obj`True`, each radial bin of the
        powerlaw function is multiplied by :math:`\pi r^2 dr`. Default :obj:`True`.

    Returns
    -------
    bh_initial_locations : numpy.ndarray
        Initial BH locations in disk :math:`r_{g,SMBH}` with :obj:`float` type
    """

    def continuous_broken_powerlaw(radius, crit_radius, index):
        """Construct each portion of a broken powerlaw function
        such that they're equal at the :obj:`crit_radius`"""
        return (radius / crit_radius) ** -index

    # Unit conversions from Parsec to Gravitational radii
    convert_1pc_to_rg_SMBH = 2.e5 * (smbh_mass / 1.e8)**(-1.0)
    # nsc_radius_outer_rg = nsc_radius_outer * convert_1pc_to_rg_SMBH
    nsc_radius_crit_rg = nsc_radius_crit * convert_1pc_to_rg_SMBH

    # Construct radial array and copy for building the probability distributions
    r = np.linspace(disk_inner_stable_circ_orb, disk_radius_outer, 1000000)
    y_unscaled = np.zeros_like(r)

    # Build NSC radial piece-wise function f(r) around the critical radius
    inner_bool = r <= nsc_radius_crit_rg
    y_unscaled[inner_bool] = continuous_broken_powerlaw(r[inner_bool], nsc_radius_crit_rg,
                                                     nsc_density_index_inner)
    outer_bool = r > nsc_radius_crit_rg
    y_unscaled[outer_bool] = continuous_broken_powerlaw(r[outer_bool], nsc_radius_crit_rg,
                                                     nsc_density_index_outer)

    # Scale y at each radius by the volume of the local spherical shell
    if volume_scaling:
        dr = np.gradient(r) # shell thickness
        shell_volume = np.pi * r**2 * dr
        y = y_unscaled * shell_volume
    else:
        y = y_unscaled

    # We neet to normalize y. That's done by dividing each point in y by the sum of
    # all the points. We can't divide by zero, so let's check that first.
    y_sum = y.sum()
    if y_sum == 0:
        raise ValueError(f"[Setup BH Locs] sum(y) = {y_sum}." +
                         "Must be non-zero for use as denominator during pdf normalization.")

    # Create the probability distribution: p(r) = f(r) / sum(f(r))
    r_pdf = y / y_sum

    # Ensure the total probabiliy is 1.0 accounting for deviations at machine precision
    if not np.isclose(r_pdf.sum(), 1.0):
        raise ValueError(f"[Setup BH Locs] Sum of p(r) must be less than 1 but is {r_pdf.sum()}.")

    # Draw locations for all the black holes from the r array with the associated probabilities.
    bh_initial_locations = random.choice(r, size=disk_bh_num, p=r_pdf)

    return bh_initial_locations

def setup_prior_blackholes_indices(prograde_n_bh, prior_bh_locations, random):
    """Generates indices which allow us to read prior BH properties & replace prograde BH with these.

    Parameters
    ----------
    prograde_n_bh : int
        Integer number of prograde BHs
    prior_bh_locations : numpy.ndarray
        Locations of BH in disk [r_{g,SMBH}] with :obj:`float` type
    random: numpy.random.Generator
        Generator used to generate random numbers

    Returns
    -------
    bh_indices : np.ndarray
        BH indices with :obj:`float` type
    """
    len_prior_locations = (prior_bh_locations.size)-1
    bh_indices = np.rint(len_prior_locations * random.uniform(size=prograde_n_bh))
    return bh_indices


def setup_disk_blackholes_masses(
        disk_bh_num, 
        nsc_bh_imf_mode, 
        nsc_bh_imf_max_mass, 
        nsc_bh_imf_powerlaw_index, 
        mass_pile_up,
        nsc_imf_bh_method,
        random
    ):
    """Generates disk BH initial masses [M_sun] of size disk_bh_num for user defined inputs.

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        nsc_bh_imf_mode : float
            Mode of nuclear star cluster BH initial mass function [M_sun]. User set (default = 10).
        nsc_bh_inf_max_mass : float
            Max mass of nuclear star cluster BH IMF [M_sun]. User set (default = 40).
        nsc_bh_imf_powerlaw_index : float
            Powerlaw index of nuclear star cluster BH IMF (e.g. M^-2) [unitless]. User set (default = 2).
        mass_pile_up : float
            Mass pile up term < nsc_bh_inf_max_mass [M_sun]. User set (default = 35.).
            Used to make a uniform pile up in mass between [mass_pile_up, nsc_bh_inf_max_mass] for masses selected
            from nsc_bh_imf_powerlaw_index beyond nsc_bh_inf_max_mass. E.g default [35,40] pile up of masses.
        nsc_imf_bh_method : str
            Method for IMF population
        random: numpy.random.Generator
            Generator used to generate random numbers

    Returns:
        disk_bh_initial_masses: numpy.ndarray
            Disk BH initial masses with :obj:`float` type
    """

    if nsc_imf_bh_method == "default":
        disk_bh_initial_masses = (random.pareto(nsc_bh_imf_powerlaw_index, size=disk_bh_num) + 1) * nsc_bh_imf_mode
        # Masses greater than max mass should be redrawn from a Gaussian set to recreate the mass pile up
        # mean is set to mass_pile_up (default is 35Msun) and sigma is 2.3, following LVK rates and populations
        # paper: 2023PhRvX..13a1048A, Section VI.B
        while (np.sum(disk_bh_initial_masses > nsc_bh_imf_max_mass) > 0):
            disk_bh_initial_masses[disk_bh_initial_masses > nsc_bh_imf_max_mass] = random.normal(loc=mass_pile_up, scale=2.3, size=np.sum(disk_bh_initial_masses > nsc_bh_imf_max_mass))
    elif nsc_imf_bh_method == "gaussian":
        # In this case, I'm going to interpret the mode as the sigma,
        # The pileup as mu, and I'm going to ignore everything else.
        disk_bh_initial_masses = random.normal(loc=mass_pile_up, scale=nsc_bh_imf_mode, size=disk_bh_num)
    elif nsc_imf_bh_method in ["uniform","linear"]:
        # Here, we're going from mode to max
        disk_bh_initial_masses = random.uniform(low=nsc_bh_imf_mode,high=nsc_bh_imf_max_mass, size=disk_bh_num)
    elif nsc_imf_bh_method == "power":
        uniform_samples = random.uniform(size=disk_bh_num)
        disk_bh_initial_masses = ( \
            (nsc_bh_imf_max_mass - nsc_bh_imf_mode) * \
            uniform_samples**(1/(1+nsc_bh_imf_powerlaw_index)) \
            ) + nsc_bh_imf_mode
    else:
        # Try to see if it's a file
        try:
            from os.path import isfile
        except:
            raise NotImplementedError("Using a sample-based IMF is not currently supported without os.path")
        # Check if it's a file
        if isfile(nsc_imf_bh_method):
            # Load samples
            nsc_imf_bh_sample_data = np.loadtxt(nsc_imf_bh_method)
            nsc_imf_bh_sample_data_mass = nsc_imf_bh_sample_data[:,0]
            nsc_imf_bh_sample_data_weights = nsc_imf_bh_sample_data[:,1]
            # Adjust weights
            # TODO figure out why there are other calls to pareto elsewhere in the code
            #nsc_imf_bh_sample_data_weights *= nsc_imf_bh_sample_data_mass**nsc_bh_imf_powerlaw_index
            nsc_imf_bh_sample_data_weights *= nsc_imf_bh_sample_data_mass**(0.5)
            nsc_imf_bh_sample_data_weights = nsc_imf_bh_sample_data_weights / np.sum(nsc_imf_bh_sample_data_weights)
            # Draw the samples
            disk_bh_initial_masses = random.choice(
                nsc_imf_bh_sample_data_mass,
                p=nsc_imf_bh_sample_data_weights,
                size=disk_bh_num,
            )
        else:
            raise RuntimeError(f"Unknown BH IMF method: {nsc_imf_bh_method}")
    #print(nsc_imf_bh_method, nsc_bh_imf_powerlaw_index)
    #print(np.percentile(disk_bh_initial_masses, [0,10,50,75,90,100]))
    #raise Exception
    return disk_bh_initial_masses


def setup_disk_blackholes_spins(disk_bh_num, nsc_bh_spin_dist_mu, nsc_bh_spin_dist_sigma, random):
    """Generates disk BH initial spins [unitless]

    Spins are calculated with user defined Gaussian spin distribution centered on mu (default = 0)
    and variance sigma(default = 0.2).

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        nsc_bh_spin_dist_mu : float
            Mu of BH spin distribution [unitless] (centroid of Gaussian)
        nsc_bh_spin_dist_sigma : float
            Sigma of BH spin distribution [unitless] (variance of Gaussian)

    Returns
    -------
        disk_bh_initial_spins : numpy.ndarray
            Initial BH spins with :obj:`float` type
    """

    disk_bh_initial_spins = random.normal(loc=nsc_bh_spin_dist_mu, scale=nsc_bh_spin_dist_sigma, size=disk_bh_num)
    return disk_bh_initial_spins


def setup_disk_blackholes_spin_angles(disk_bh_num, disk_bh_initial_spins, random):
    """Generates disk BH initial spin angles [radian]

    Spin angles are drawn from random uniform distribution.
    Positive (negative) spin magnitudes have spin angles [0,1.57]([1.5701,3.14])rads
    All BH spin angles are initially drawn from a uniform distribution of [0,1.57]rads.
    For BH with negative spins, we add +1.57rads.

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        disk_bh_initial_spins : numpy.ndarray
            Initial BH spins [unitless] with :obj:`float` type
        random: numpy.random.Generator
            Generator used to generate random numbers

    Returns
    -------
        disk_bh_initial_spin_angles : numpy.ndarray
            Initial BH spin angles [radian] with :obj:`float` type
    """

    bh_initial_spin_indices = np.array(disk_bh_initial_spins)
    negative_spin_indices = np.where(bh_initial_spin_indices < 0.)
    disk_bh_initial_spin_angles = random.uniform(low=0., high=1.57, size=disk_bh_num)
    disk_bh_initial_spin_angles[negative_spin_indices] = disk_bh_initial_spin_angles[negative_spin_indices] + 1.57
    return disk_bh_initial_spin_angles


def setup_disk_blackholes_orb_ang_mom(disk_bh_num, random):
    """Generates disk BH initial orbital angular momenta [unitless]

    Assume either initially fully prograde (+1) or retrograde (-1)

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        random: numpy.random.Generator
            Generator used to generate random numbers

    Returns
    -------
        disk_bh_initial_orb_ang_mom : numpy.ndarray
            Initial BH orb ang mom [unitless] with :obj:`float` type. No units because it is an on/off switch.
    """

    disk_bh_initial_orb_ang_mom = random.choice(a=[1.,-1.],size=disk_bh_num)
    return disk_bh_initial_orb_ang_mom


def setup_disk_blackholes_eccentricity_thermal(disk_bh_num, random):
    """Generates disk BH initial orbital eccentricities with a thermal distribution [unitless]

    Assumes a thermal distribution (uniform in e^2, i.e. e^2=[0,1] so median(e^2)=0.5 and so median(e)~0.7.
    This might be appropriate for e.g. a galactic nucleus that is very relaxed
    and has not had any nuclear activity for a long time.

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        random: numpy.random.Generator
            Generator used to generate random numbers

    Returns
    -------
        disk_bh_initial_orb_ecc : numpy.ndarray
            Initial BH orb eccentricity [unitless] with :obj:`float` type
    """

    random_uniform_number = random.uniform(size=disk_bh_num)
    disk_bh_initial_orb_ecc = np.sqrt(random_uniform_number)
    return disk_bh_initial_orb_ecc


def setup_disk_blackholes_eccentricity_uniform(disk_bh_num, disk_bh_orb_ecc_max_init, random):
    """Generates disk BH initial orbital eccentrities with a uniform distribution [unitless]

    Assumes a uniform distribution in orb_ecc, up to disk_bh_orb_ecc_max_init
    i.e. e=[0,disk_bh_orb_ecc_max_init] so median(e)=disk_bh_orb_ecc_max_init/2.
    This might be appropriate for e.g. a galactic nucleus that is recently post-AGN
    so not had much time to relax. Most real clusters/binaries lie between thermal & uniform
    (e.g. Geller et al. 2019, ApJ, 872, 165)
    Cap of max_initial_eccentricity allows for previous recent episode of AGN
    where the population is relaxating from previously circularized.

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        disk_bh_orb_ecc_max_init : float
            Maximum initial orb ecc assumed for embedded BH population in disk.
        random: numpy.random.Generator
            Generator used to generate random numbers
    Returns
    -------
        disk_bh_initial_orb_ecc : numpy.ndarray
            Initial BH orb eccentricity [unitless] with :obj:`float` type
    """

    random_uniform_number = random.uniform(size=disk_bh_num)
    bh_initial_orb_ecc = random_uniform_number * disk_bh_orb_ecc_max_init
    return bh_initial_orb_ecc


def setup_disk_blackholes_incl(disk_bh_num, disk_bh_locations, disk_bh_orb_ang_mom, disk_aspect_ratio, random):
    """Generates disk BH initial orbital inclinations [radian]

    Initializes inclinations with random draw with i < disk_aspect_ratio and then damp inclination.
    To do: calculate v_kick for each merger and then the (i,e) orbital elements for the newly merged BH.
    Then damp (i,e) as appropriate. Return an initial distribution of inclination angles that are 0 deg.

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        disk_bh_locations : numpy.ndarray
            BH semi-major axes in disk [r_{g,SMBH}] with :obj:`float` type
        disk_bh_orb_ang_mom : numpy.ndarray
            BH orb ang mom in the disk [unitless] with :obj:`float` type
        disk_aspect_ratio : numpy.ndarray
            Disk height as a function of disk radius [r_{g,SMBH}] with :obj:`float` type
        random: numpy.random.Generator
            Generator used to generate random numbers
    Returns
    -------
        disk_bh_orb_inc_init : numpy.ndarray
            Array of initial BH orb eccentricity [unitless] with :obj:`float` type
    """
    # Return an array of BH orbital inclinations
    # initial distribution is not 0.0
    # what is the max height at the orbiter location that keeps it in the disk?
    max_height = disk_bh_locations * disk_aspect_ratio(disk_bh_locations)
    # reflect that height to get the min
    min_height = -max_height
    random_uniform_number = random.uniform(size=disk_bh_num)
    # pick the actual height between the min and max, then reset zero point
    height_range = max_height - min_height
    actual_height_range = height_range * random_uniform_number
    actual_height = actual_height_range + min_height
    # inclination is arctan of height over radius, modulo pro or retrograde
    disk_bh_orb_inc_init = np.arctan(actual_height/disk_bh_locations)
    # for retrogrades, add 180 degrees
    disk_bh_orb_inc_init[disk_bh_orb_ang_mom < 0.0] = disk_bh_orb_inc_init[disk_bh_orb_ang_mom < 0.0] + np.pi

    return disk_bh_orb_inc_init


def setup_disk_blackholes_circularized(disk_bh_num, disk_bh_pro_orb_ecc_crit):
    """Generates disk BH initial orbital eccentricities assuming circularized distribution [unitless]

    Assumes a circularized distribution in orb_ecc. Right now set to orb_ecc=0.0

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        disk_bh_pro_orb_ecc_crit : float
            Disk BH orb ecc critical value below which orbits are assumed circularized.
    Returns
    -------
        disk_bh_orb_ecc_init : numpy.ndarray
            Initial BH orb eccentricity [unitless] with :obj:`float` type. Assumed circularized.
    """

    disk_bh_orb_ecc_init = disk_bh_pro_orb_ecc_crit*np.ones((disk_bh_num,), dtype=float)
    return disk_bh_orb_ecc_init


def setup_disk_blackholes_arg_periapse(disk_bh_num, random):
    """Generates disk BH initial orb arg periapse [radian]

    Assumes a orb arg. periapse either 0 or pi/2 radians.
    TO DO: Set between [0,2pi] uniformly.
    But issue with calculating retrograde capture when uniform to be fixed.

    Parameters
    ----------
        disk_bh_num : int
            Integer number of BH initially embedded in disk
        random: numpy.random.Generator
            Generator used to generate random numbers

    Returns
    -------
        bh_initial_orb_arg_periapse : numpy.ndarray
            Initial BH orb arg periapse [radian] with :obj:`float` type.
    """

    bh_initial_orb_arg_periapse = random.choice(a=[0., 0.5*np.pi],size=disk_bh_num)
    return bh_initial_orb_arg_periapse

# lines below modified oct 19th 2026, happy halloween!!! by MM
def printif(stringtoprint, printiftrue):
    if printiftrue:
        print(stringtoprint)

def setup_disk_nbh(
    nsc_mass, disk_radius_outer, nsc_radius_crit, nsc_radius_outer, nsc_ratio_bh_num_star_num, 
    smbh_mass, agn_disk,
    nsc_density_index_inner, nsc_density_index_outer, 
    num_points_diskvol_interp = int(1e6), m_bh = 10.0, m_star = 1.0, dar_min_rg = 12.5, 
    forceround = True, 
    debugprints = True
):

    """Calculates integer number of BH in the AGN disk as calculated from user inputs for NSC and disk. HEAVILY modified and rewritten from past versions on June 14th by MM (happy pride!) 

    Parameters
    ----------
        nsc_mass : float
            Mass of Nuclear Star Cluster [M_sun]. Set by user. Default is mass of Milky Way NSC = 3e7M_sun.
        disk_radius_outer : float
            Outer radius of disk [r_{g,SMBH}]. Set by user. Default is 5.e4r_g (or 0.25pc around a 10^8M_sun)
        nsc_radius_crit : float
            NSC critical radius [pc]. Set by user.
            Radius at which NSC density changes from inner powerlaw index to outer powerlaw index.
        nsc_radius_outer : float
            Outer radius of NSC [pc]. Set by user. Default is 5pc.
        nsc_ratio_bh_num_star_num : float
            Ratio of number of BH in NSC to number of stars [unitless]. Set by user. Default is 1.e-3.
        smbh_mass : float
            Mass of the SMBH [M_sun]. Set by user. Default is 1.e8M_sun.
        agn_disk : AGNDisk
            the agn_disk object, so that I can pull out values from agn_disk.disk_aspect_ratio. 

        REQUIRED, BUT NOT USED FOR ANYTHING BUT CHECKING THAT THIS FUNCTION IS VALID
        nsc_density_index_outer : float
            NSC density powerlaw index in outer regions. Set by user.
            NSC density n(r) is assumed to consist of a broken powerlaw distribution,
            with one powerlaw in inner regions (Bahcall-Wolf, r^{-7/4} usually) and one in the outer regions.
            This is the outer region NSC powerlaw density index. Default is :math:`n(r) \propto r^{-5/2}`.
            (MM: i will note, I'm leaving these in here - and forcing them to be passed as required args - just to ABSOLUTELY SUPER CHECK that these are set to 1.75 for inner and 2.5 for outer, because otherwise the analytic integral at the heart of this function doesn't apply!!!)
        nsc_density_index_inner : float
            NSC density powerlaw index in inner regions [unitless]. Set by user.
            Default is :math:`n(r) \propto r^{-7/4}` (Bahcall-Wolf)
            (MM: i will note, I'm leaving these in here - and forcing them to be passed as required args - just to ABSOLUTELY SUPER CHECK that these are set to 1.75 for inner and 2.5 for outer, because otherwise the analytic integral at the heart of this function doesn't apply!!!)

        OPTIONAL PARAMETERS
        num_points_diskvol_interp = int(1e6) : int
            the number of points to use when interpolating over the agn_disk.disk_aspect_ratio function
            to calculate the volume of the disk. must be an integer as it is used to set up a np.linspace(0, disk_outer_radius, num_points_diskvol_interp) array
        m_bh = 10.0 : float
            [M_sun] mass of a single black hole in the nsc. MM TO DO 06/14/2026: make this based on nsc_imf_bh_mode
        m_star = 1.0 : float
            [M_sun] mass of a single star in the nsc.
        dar_min_rg = 12.5 : float
            minimum R_g value to use when calculating the DAR from agn_disk.disk_aspect_ratio. Effectively means we're calculating  Currently (06/14/2026) pAGN gets sad and gives you nan when asking for DAR below this limit. I am optimistically hoping that at some point it doesn't do that, and we can set this equal to 0, but for now this function will calculate the aspect ratio from 12.5 out and then numpy interpolate to get the innermost values. 
        forceround = True : bool
            whether or not to force the output of setup_disk_nbh to be an integer (you want to do this almost certainly, but for debug purposes, left it as an option to not)
        debugprints = False : bool
            whether or not to print DRO, Nbh in NSC, Nbh in a sphere of the disk's radius, and disk-to-sphere volume ratio at the disk outer radius when calculating the number of black holes in the disk (you almost certainly DO NOT want to do this, but for debug purposes again, left it as an option to do so.)

    Returns
    -------
        disk_bh_num : int
            Number of BH in the AGN disk
    """
    
    # ensure that the density indices match what was used in the analytical calc part of this
    if nsc_density_index_inner != 1.75:
        raise ValueError('The current function being used to calculate the number of BH in the disk includes an analytically calculated integral that is ONLY APPLICABLE when the nsc_density_index_inner == 1.75 and nsc_density_index_outer == 2.5 .')
    if nsc_density_index_outer != 2.5:
        raise ValueError('The current function being used to calculate the number of BH in the disk includes an analytically calculated integral that is ONLY APPLICABLE when the nsc_density_index_inner == 1.75 and nsc_density_index_outer == 2.5 .')

    # lambda for converting rg to pc
    temp_rg_to_pc = lambda x, M_SMBH: (x*c.G*M_SMBH/(c.c**2)).to(u.pc).value
    # lambda for calculating the Nbh within a given radius based on an analytically calculated integral of the number density functions
    Nbh_analytic_no_units = lambda r, C, R_crit: (C*(16*np.pi/5)*(r**1.25)) if r < R_crit else (C*(16*np.pi/5)*(R_crit**1.25)) + (C*8*np.pi*(2/5)*(R_crit**0.75)*(np.sqrt(r) - np.sqrt(R_crit)))    

    # get DRO in parsec
    dro_pc = temp_rg_to_pc(disk_radius_outer, M_SMBH = smbh_mass*u.Msun)
    printif(f'Disk radius outer (DRO) in pc: {dro_pc}', debugprints)
    # get total NSC Nbh
    Nbh_nsc_tot = np.round(nsc_mass/( m_bh + ( (1/nsc_ratio_bh_num_star_num)*m_star ) ))
    printif(f'Nbh in NSC: {Nbh_nsc_tot}', debugprints)

    # calculate C
    C = Nbh_nsc_tot / ( ( (16*np.pi/5)*(nsc_radius_crit**1.25) )  +   (8*np.pi*(2/5)*(nsc_radius_crit**0.75)*( np.sqrt(nsc_radius_outer) - np.sqrt(nsc_radius_crit) ))  )
    
    # get number within a sphere of radius = DRO
    Nbh_in_sphere_at_DRO = Nbh_analytic_no_units(r = dro_pc, C = C, R_crit=nsc_radius_crit)
    printif(f'Nbh in sphere at DRO: {Nbh_in_sphere_at_DRO}', debugprints)

    # now, set up the agn_disk aspect ratio values, so we can calculate an integral. 
    # first you do this from 12.5 Rg (or whatever you manually set) out to disk_radius_outer because pagn gets sad inner to 12.5 Rg as of june 2026. 
    agn_disk_r_g_vals = np.linspace(dar_min_rg, disk_radius_outer, num_points_diskvol_interp)
    agn_disk_aspect_ratio_vals = agn_disk.disk_aspect_ratio(agn_disk_r_g_vals)
    
    # get volume ratio between numerically calculated disk volume and spherical volume at DRO
    # disk_vol = np.trapz(
    #     y = np.interp(x = np.linspace(0, disk_radius_outer, num_points_diskvol_interp), 
    #               xp = agn_disk_r_g_vals, fp = agn_disk_aspect_ratio_vals
    #              ), x = np.linspace(0, disk_radius_outer, num_points_diskvol_interp)
    # )*2*np.pi*(disk_radius_outer**2)

    agn_disk_r_g = np.exp(agn_disk._aspect_ratio_loglog.x_train.flatten())
    agn_disk_h = np.exp(agn_disk._aspect_ratio_loglog.y_train.flatten())
    in_disk = agn_disk_r_g < disk_radius_outer
    agn_disk_r_g = agn_disk_r_g[in_disk]
    agn_disk_h = agn_disk_h[in_disk]
    agn_disk_dVdr = 4.0 * np.pi * (agn_disk_r_g**2) * agn_disk_h
    # Trapezoid
    agn_disk_dV = 0.5 * (agn_disk_dVdr[1:] + agn_disk_dVdr[:-1]) * (agn_disk_r_g[1:] - agn_disk_r_g[:-1])
    disk_vol = np.sum(agn_disk_dV)

    sphere_vol = (4*np.pi*(disk_radius_outer**3))/3
    DtS_volrat_at_DRO = disk_vol/sphere_vol
    #pdb.set_trace()
    printif(f'Disk to sphere volume ratio at DRO: {DtS_volrat_at_DRO}', debugprints)
    
    # get their product, and voila!!
    # if forceround:
    #     # use np.round first, bc np.int64 will always round down!
    #     return(np.int64(np.round(DtS_volrat_at_DRO*Nbh_in_sphere_at_DRO)))
    # else:
    #     return(DtS_volrat_at_DRO*Nbh_in_sphere_at_DRO)

    # for some reason, in june 2026 happy pride, I had the below two lines instead of returning the actual bh number. 
    # it doesn't seem to have made a difference in the end, because I had the proper ~340 bh initialized into my disks when it actually ran. 
    # therefore i'm switching it back to returning the actual bh number, because IDK why it was ever set up differently.
    #print("THIS IS BROKEN ON PURPOSE AND RETORUNING 201")
    #return(201)
    printif(f'NON-rounded final Nbh: {DtS_volrat_at_DRO*Nbh_in_sphere_at_DRO}', debugprints)
    printif(f'Rounded final Nbh: {np.int64(np.round(DtS_volrat_at_DRO*Nbh_in_sphere_at_DRO))}', debugprints)
    
    if forceround:
        # use np.round first, bc np.int64 will always round down!
        output_nbh = np.int64(np.round(DtS_volrat_at_DRO*Nbh_in_sphere_at_DRO))
        #return(np.int64(np.round(DtS_volrat_at_DRO*Nbh_in_sphere_at_DRO)))
    else:
        output_nbh = DtS_volrat_at_DRO*Nbh_in_sphere_at_DRO

    outputs = {'disk_bh_num':output_nbh, 'nbh_in_sphere_at_dro':Nbh_in_sphere_at_DRO,
     'disk_radius_outer_pc':dro_pc, 'total_nbh_in_nsc':Nbh_nsc_tot, 'dts_volrat_at_dro':DtS_volrat_at_DRO }
    return(outputs)
# MM 11/03/2026 - adding the old version back in. 
def OG_setup_disk_nbh(nsc_mass, nsc_ratio_bh_num_star_num, nsc_ratio_mbh_mass_star_mass,
                   nsc_radius_outer, nsc_density_index_outer, smbh_mass, disk_radius_outer,
                   disk_aspect_ratio_avg, nsc_radius_crit, nsc_density_index_inner):
    """Calculates integer number of BH in the AGN disk as calculated from user inputs for NSC and disk

    Parameters
    ----------
        nsc_mass : float
            Mass of Nuclear Star Cluster [M_sun]. Set by user. Default is mass of Milky Way NSC = 3e7M_sun.
        nsc_ratio_bh_num_star_num : float
            Ratio of number of BH in NSC to number of stars [unitless]. Set by user. Default is 1.e-3.
        nsc_ratio_mbh_mass_star_mass : float
            Ratio of mass of typical BH in NSC to typical star in NSC [unitless]. Set by user. Default is 10 (BH=10M_sun,star=1M_sun)
        nsc_radius_outer : float
            Outer radius of NSC [pc]. Set by user. Default is 5pc.
        nsc_density_index_outer : float
            NSC density powerlaw index in outer regions. Set by user.
            NSC density n(r) is assumed to consist of a broken powerlaw distribution,
            with one powerlaw in inner regions (Bahcall-Wolf, r^{-7/4} usually) and one in the outer regions.
            This is the outer region NSC powerlaw density index. Default is :math:`n(r) \propto r^{-5/2}`
        smbh_mass : float
            Mass of the SMBH [M_sun]. Set by user. Default is 1.e8M_sun.
        disk_radius_outer : float
            Outer radius of disk [r_{g,SMBH}]. Set by user. Default is 5.e4r_g (or 0.25pc around a 10^8M_sun)
        disk_aspect_ratio_avg : float
            Average disk aspect ratio [unitless]. Set by user. Default is h=0.03.
        nsc_radius_crit : float
            NSC critical radius [pc]. Set by user.
            Radius at which NSC density changes from inner powerlaw index to outer powerlaw index.
        nsc_density_index_inner : float
            NSC density powerlaw index in inner regions [unitless]. Set by user.
            Default is :math:`n(r) \propto r^{-7/4}` (Bahcall-Wolf)

    Returns
    -------
        disk_bh_num : int
            Number of BH in the AGN disk
    """

    # Convert outer disk radius in r_g to units of pc.
    # 1r_g =1AU (M_smbh/10^8Msun) and
    # 1pc =2e5AU =2e5 r_g(M/10^8Msun)^-1
    convert_1pc_to_rg_SMBH = 2.e5*((smbh_mass/1.e8)**(-1.0))
    # Convert user defined outer disk radius to pc.
    disk_radius_outer_pc = disk_radius_outer/convert_1pc_to_rg_SMBH
    # Total mass of BH in NSC
    total_mass_bh_in_nsc = nsc_mass * nsc_ratio_bh_num_star_num * nsc_ratio_mbh_mass_star_mass
    # Total average number of BH in NSC
    nsc_bh_num = total_mass_bh_in_nsc / nsc_ratio_mbh_mass_star_mass

    # Relative volumes:
    #   of central 1 pc^3 to size of NSC
    relative_volumes_at1pc = (1.0/nsc_radius_outer)**(3.0)
    #   of r_nsc_crit^3 to size of NSC
    relative_volumes_at_nsc_radius_crit = (nsc_radius_crit/nsc_radius_outer)**(3.0)

    # Total number of BH
    #   at R<1pc (should be ~10^4 for Milky Way parameters; 3x10^7Msun, 5pc, r^-5/2 in outskirts)
    nsc_bh_num_inside_pc = nsc_bh_num * relative_volumes_at1pc * (1.0/nsc_radius_outer)**(-nsc_density_index_outer)
    #   at nsc_radius_crit
    nsc_bh_num_inside_radius_crit = nsc_bh_num_inside_pc * relative_volumes_at_nsc_radius_crit * (nsc_radius_crit/nsc_radius_outer)**(-nsc_density_index_outer)

    # Calculate Total number of BH in volume R < disk_outer_radius, assuming disk_outer_radius<=1pc.
    if disk_radius_outer_pc >= nsc_radius_crit:
        relative_volumes_at_disk_outer_radius = (disk_radius_outer_pc/1.0)**(3.0)
        nsc_bh_vol_disk_radius_outer = nsc_bh_num_inside_pc * relative_volumes_at_disk_outer_radius * ((disk_radius_outer_pc/1.0)**(-nsc_density_index_outer))
    else:
        relative_volumes_at_disk_outer_radius = (disk_radius_outer_pc/nsc_radius_crit)**(3.0)
        nsc_bh_vol_disk_radius_outer = nsc_bh_num_inside_radius_crit * relative_volumes_at_disk_outer_radius * ((disk_radius_outer_pc/nsc_radius_crit)**(-nsc_density_index_inner))

    # Total number of BH in disk
    disk_bh_num = np.rint(nsc_bh_vol_disk_radius_outer * disk_aspect_ratio_avg)

    return np.int64(disk_bh_num)