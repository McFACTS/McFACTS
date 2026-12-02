"""
Module for calculating change of mass, spin magnitude, and spin angle due to accretion.
"""

import astropy.constants as const
import astropy.units as u
import numpy as np
from numpy.random import Generator

import mcfacts.utilities.checks
import mcfacts.utilities.unit_conversion
from mcfacts.inputs.settings_manager import SettingsManager
from mcfacts.objects.agn_object_array import FilingCabinet, AGNBlackHoleArray, AGNBinaryBlackHoleArray
from mcfacts.objects.disk import AGNDisk
from mcfacts.objects.timeline import TimelineActor
from mcfacts.utilities import checks, unit_conversion
from mcfast import star_wind_mass_loss_helper, accrete_star_mass_helper


def star_wind_mass_loss(disk_star_pro_masses,
                        disk_star_pro_log_radius,
                        disk_star_pro_log_lum,
                        disk_star_pro_orbs_a,
                        disk_opacity_func,
                        timestep_duration_yr):
    """Removes mass according to the Cantiello+ 2021 prescription

    Takes initial star masses at the start of the timestep and removes mass according
    to Eqn. 16 in Cantiello+ 2021

    Parameters
    ----------
    disk_star_pro_masses : numpy.ndarray
        Initial masses [M_sun] of stars in prograde orbits around the SMBH with :obj:`float` type.
    disk_star_pro_log_radius : numpy.ndarray
        Radius (log R/R_sun) of stars in prograde orbits around the SMBH with :obj:`float` type.
    disk_star_pro_log_lum : numpy.ndarray
        Luminosity (log L/L_sun) of stars in prograde orbits around the SMBH with :obj:`float` type.
    disk_star_pro_orbs_a : numpy.narray
        Semi-major axes [R_{g,SMBH}] of stars in prograde orbits around the SMBH with :obj:`float` type.
    disk_opacity_func : function
        Disk opacity function
    timestep_duration_yr : float
        Length of timestep [yr]

    Returns
    -------
    star_new_masses : numpy.ndarray
        New masses [M_sun] after removing mass for one timestep at specified mass loss rate with :obj:`float` type.
    """

    # Get opacity for orb_a values and add SI units
    disk_opacity = disk_opacity_func(disk_star_pro_orbs_a) * (u.meter ** 2) / u.kg

    # First convert quantities to SI units
    star_radius = (10 ** disk_star_pro_log_radius) * u.Rsun
    star_lum = (10 ** disk_star_pro_log_lum) * u.Lsun
    star_mass = disk_star_pro_masses * u.Msun
    timestep_duration_yr_si = timestep_duration_yr * u.year

    # Calculate Eddington luminosity
    L_Edd = (4. * np.pi * const.G * const.c * star_mass / disk_opacity).to("Lsun")

    # Calculate escape speed
    v_esc = ((2. * const.G * star_mass / star_radius) ** 0.5).to("km/s")

    tanh_argument = (star_lum - L_Edd) / (0.1 * L_Edd)
    assert u.dimensionless_unscaled == tanh_argument.unit, "Units do not cancel out, error in luminosity calculations"

    mdot_Edd = (- (star_lum / (v_esc ** 2)) * (1 + np.tanh(tanh_argument.value))).to("Msun/yr")

    # This is already a negative number
    mass_lost = (mdot_Edd * timestep_duration_yr_si).to("Msun").value

    star_new_masses = ((star_mass + (mdot_Edd * timestep_duration_yr_si)).to("Msun")).value

    assert np.all(star_new_masses > 0), \
        "star_new_masses has values <= 0"

    return (star_new_masses, mass_lost.sum())


def star_wind_mass_loss_optimized(disk_star_pro_masses,
                        disk_star_pro_log_radius,
                        disk_star_pro_log_lum,
                        disk_star_pro_orbs_a,
                        disk_opacity_func,
                        timestep_duration_yr):
    """Removes mass according to the Cantiello+ 2021 prescription

    Takes initial star masses at the start of the timestep and removes mass according
    to Eqn. 16 in Cantiello+ 2021

    Parameters
    ----------
    disk_star_pro_masses : numpy.ndarray
        Initial masses [M_sun] of stars in prograde orbits around the SMBH with :obj:`float` type.
    disk_star_pro_log_radius : numpy.ndarray
        Radius (log R/R_sun) of stars in prograde orbits around the SMBH with :obj:`float` type.
    disk_star_pro_log_lum : numpy.ndarray
        Luminosity (log L/L_sun) of stars in prograde orbits around the SMBH with :obj:`float` type.
    disk_star_pro_orbs_a : numpy.narray
        Semi-major axes [R_{g,SMBH}] of stars in prograde orbits around the SMBH with :obj:`float` type.
    disk_opacity_func : function
        Disk opacity function
    timestep_duration_yr : float
        Length of timestep [yr]

    Returns
    -------
    star_new_masses : numpy.ndarray
        New masses [M_sun] after removing mass for one timestep at specified mass loss rate with :obj:`float` type.
    """

    # Get opacity for orb_a values and add SI units
    disk_opacity = disk_opacity_func(disk_star_pro_orbs_a) # * (u.meter ** 2) / u.kg

    (star_new_masses, mass_lost) = star_wind_mass_loss_helper(
        disk_star_pro_masses,
        disk_star_pro_log_radius,
        disk_star_pro_log_lum,
        disk_opacity,
        timestep_duration_yr
    )

    return (star_new_masses, mass_lost)


def accrete_star_mass(disk_star_pro_masses,
                      disk_star_pro_orbs_a,
                      disk_star_luminosity_factor,
                      disk_star_initial_mass_cutoff,
                      smbh_mass,
                      disk_sound_speed,
                      disk_density,
                      timestep_duration_yr,
                      r_g_in_meters):
    """Adds mass according to Fabj+2024 accretion rate

    Takes initial star masses at start of timestep and adds mass according to Fabj+2024.

    Parameters
    ----------
    disk_star_pro_masses : numpy.ndarray
        Initial masses [M_sun] of stars in prograde orbits around SMBH with :obj:`float` type.
    disk_star_eddington_ratio : float
        Accretion rate of fully embedded stars [Eddington accretion rate].
        1.0=embedded star accreting at Eddington.
        Super-Eddington accretion rates are permitted.
        User chosen input set by input file
    mdisk_star_eddington_mass_growth_rate : float
        Fractional rate of mass growth AT Eddington accretion rate per year (fixed at 2.3e-8 in mcfacts_sim) [yr^{-1}]
    timestep_duration_yr : float
        Length of timestep [yr]
    r_g_in_meters: float
        Gravitational radius of the SMBH in meters

    Returns
    -------
    disk_star_pro_new_masses : numpy.ndarray
        Masses [M_sun] of stars after accreting at prescribed rate for one timestep [M_sun] with :obj:`float` type

    Notes
    -----
    Calculate Bondi radius: R_B = (2 G M_*)/(c_s **2) and Hill radius: R_Hill \\approx a(1-e)(M_*/(3(M_* + M_SMBH)))^(1/3).
    Accretion rate is Mdot = (pi/f) * rho * c_s * min[R_B, R_Hill]**2
    with f ~ 4 as luminosity dependent factor that accounts for the decrease of the accretion rate onto the star as it
    approaches the Eddington luminosity (see Cantiello+2021), rho as the disk density, and c_s as the sound speed.
    """

    # Put things in SI units
    star_masses_si = disk_star_pro_masses * u.solMass
    disk_sound_speed_si = disk_sound_speed(disk_star_pro_orbs_a) * u.meter/u.second
    disk_density_si = disk_density(disk_star_pro_orbs_a) * (u.kg / (u.m ** 3))
    timestep_duration_yr_si = timestep_duration_yr * u.year

    # Calculate Bondi and Hill radii
    r_bondi = (2 * const.G * star_masses_si / (disk_sound_speed_si ** 2)).to(u.m)
    r_hill_rg = (disk_star_pro_orbs_a * ((disk_star_pro_masses / (3 * (disk_star_pro_masses + smbh_mass))) ** (1./3.)))
    # r_hill_m = si_from_r_g(smbh_mass, r_hill_rg, r_g_defined=r_g_in_meters)
    r_hill_m = unit_conversion.si_from_r_g_optimized(smbh_mass, r_hill_rg)

    # Determine which is smaller for each star
    min_radius = np.minimum(r_bondi, r_hill_m)

    # Calculate the mass accretion rate
    mdot = ((np.pi / disk_star_luminosity_factor) * disk_density_si * disk_sound_speed_si * (min_radius ** 2)).to(u.kg/u.yr)

    # Accrete mass onto stars
    disk_star_pro_new_masses = ((star_masses_si + mdot * timestep_duration_yr_si).to(u.Msun)).value

    # Stars can't accrete over disk_star_initial_mass_cutoff
    disk_star_pro_new_masses[disk_star_pro_new_masses > disk_star_initial_mass_cutoff] = disk_star_initial_mass_cutoff

    # Mass gained does not include the cutoff
    mass_gained = ((mdot * timestep_duration_yr_si).to("Msun")).value

    # Immortal stars don't enter this function as immortal because they lose a small amt of mass in star_wind_mass_loss
    # Get how much mass is req to make them immortal again
    immortal_mass_diff = disk_star_pro_new_masses[disk_star_pro_new_masses == disk_star_initial_mass_cutoff] - disk_star_pro_masses[disk_star_pro_new_masses == disk_star_initial_mass_cutoff]
    # Any extra mass over the immortal cutoff is blown off the star and back into the disk
    immortal_mass_lost = mass_gained[disk_star_pro_new_masses == disk_star_initial_mass_cutoff] - immortal_mass_diff

    assert np.all(disk_star_pro_new_masses > 0), \
        "disk_star_pro_new_masses has values <= 0"

    return disk_star_pro_new_masses, mass_gained.sum(), immortal_mass_lost.sum()


def accrete_star_mass_optimized(disk_star_pro_masses,
                      disk_star_pro_orbs_a,
                      disk_star_luminosity_factor,
                      disk_star_initial_mass_cutoff,
                      smbh_mass,
                      disk_sound_speed,
                      disk_density,
                      timestep_duration_yr,
                      r_g_in_meters):
    """Adds mass according to Fabj+2024 accretion rate

    Takes initial star masses at start of timestep and adds mass according to Fabj+2024.

    Parameters
    ----------
    disk_star_pro_masses : numpy.ndarray
        Initial masses [M_sun] of stars in prograde orbits around SMBH with :obj:`float` type.
    disk_star_eddington_ratio : float
        Accretion rate of fully embedded stars [Eddington accretion rate].
        1.0=embedded star accreting at Eddington.
        Super-Eddington accretion rates are permitted.
        User chosen input set by input file
    mdisk_star_eddington_mass_growth_rate : float
        Fractional rate of mass growth AT Eddington accretion rate per year (fixed at 2.3e-8 in mcfacts_sim) [yr^{-1}]
    timestep_duration_yr : float
        Length of timestep [yr]
    r_g_in_meters: float
        Gravitational radius of the SMBH in meters

    Returns
    -------
    disk_star_pro_new_masses : numpy.ndarray
        Masses [M_sun] of stars after accreting at prescribed rate for one timestep [M_sun] with :obj:`float` type

    Notes
    -----
    Calculate Bondi radius: R_B = (2 G M_*)/(c_s **2) and Hill radius: R_Hill \\approx a(1-e)(M_*/(3(M_* + M_SMBH)))^(1/3).
    Accretion rate is Mdot = (pi/f) * rho * c_s * min[R_B, R_Hill]**2
    with f ~ 4 as luminosity dependent factor that accounts for the decrease of the accretion rate onto the star as it
    approaches the Eddington luminosity (see Cantiello+2021), rho as the disk density, and c_s as the sound speed.
    """

    # Put things in SI units
    disk_sound_speed_si = disk_sound_speed(disk_star_pro_orbs_a) #* u.meter/u.second
    disk_density_si = disk_density(disk_star_pro_orbs_a) #* (u.kg / (u.m ** 3))

    (disk_star_pro_new_masses, mass_gained, immortal_mass_lost) = accrete_star_mass_helper(
        disk_star_pro_masses,
        disk_star_pro_orbs_a,
        disk_star_luminosity_factor,
        disk_star_initial_mass_cutoff,
        smbh_mass,
        disk_sound_speed_si,
        disk_density_si,
        timestep_duration_yr,
    )

    assert np.all(disk_star_pro_new_masses > 0), \
        "disk_star_pro_new_masses has values <= 0"

    return disk_star_pro_new_masses, mass_gained, immortal_mass_lost


def change_bh_mass(disk_bh_pro_masses, disk_bh_eddington_ratio, disk_bh_eddington_mass_growth_rate,
                   timestep_duration_yr, bh_orb_a, disk_aspect_ratio, disk_T, disk_density, disk_sound_speed, 
                   disk_alpha_viscosity, smbh_mass, r_g_in_meters, flag_bh_accretion_prescription):
    """Adds mass according to chosen BH mass accretion prescription

    Takes initial BH masses at start of timestep and adds mass according to
    chosen BH mass accretion prescription

    Parameters
    ----------
    disk_bh_pro_masses : numpy.ndarray
        Initial masses [M_sun] of black holes in prograde orbits around SMBH :obj:`float` type
    disk_bh_eddington_ratio : float
        Accretion rate of fully embedded stellar mass black holes [Eddington accretion rate].
        1.0 = the embedded black holes are accreting at 100% of their Eddington limit.
        Super-Eddington accretion rates are permitted.
        User chosen input set by input file
    mdisk_bh_eddington_mass_growth_rate : float
        Fractional rate of mass growth [yr^{-1}] AT Eddington accretion rate per year (fixed at 2.3e-8 in mcfacts_sim)
    timestep_duration_yr : float
        Length of timestep [yr]

    Returns
    -------
    disk_bh_pro_new_masses : numpy.ndarray
        Masses [M_sun] of black holes after accreting at prescribed rate for one timestep with :obj:`float` type
    """
    if flag_bh_accretion_prescription == 'marg':
        # Convert eddinton mass accretion rate to cgs
        m_sun_g = 1.98841e+33 
        yr_in_s = (1 * u.yr).to('s').value
        dm_edd = (disk_bh_eddington_mass_growth_rate * m_sun_g) / yr_in_s
        #print("m edd")
        #print(dm_edd)

        # Convert disk parameters to cgs units
        disk_density_cgs = disk_density(bh_orb_a) * 1e-3
        sound_speed_cgs = disk_sound_speed(bh_orb_a) * 1e2
        disk_bh_pro_masses_cgs = disk_bh_pro_masses * m_sun_g

        # Get height in rg from the aspect ratio, then convert to si
        disk_height_rg = disk_aspect_ratio(bh_orb_a) * bh_orb_a 
        disk_height_m = unit_conversion.si_from_r_g_optimized(smbh_mass, disk_height_rg, r_g_defined=r_g_in_meters)

        # Convert disk height to cm
        disk_height_cgs = disk_height_m.value * 1e2

        # Get the Hill radius in [R_g] and convert to [m]. note disk_bh_pro_masses needs to be in Msun to have
        # compatible units with smbh_mass
        r_hill_rg = bh_orb_a * ((disk_bh_pro_masses / smbh_mass) / 3)**(1 / 3)
        r_hill_m = unit_conversion.si_from_r_g_optimized(smbh_mass, r_hill_rg, r_g_defined=r_g_in_meters)

        # Convert r_hill to cm
        r_hill_cm = r_hill_m.value * 1e2

        # r bondi is in cm:
        r_bondi = (const.G.cgs.value * disk_bh_pro_masses_cgs) / sound_speed_cgs**2 

        # Radius BH can accrete from should be the minimum between Bondi sphere, Hill sphere, and disk height
        r = np.minimum(r_bondi, r_hill_cm, disk_height_cgs)

        # Get Msmbh in [g] for orbital frequency
        smbh_mass_g = smbh_mass * m_sun_g

        bh_orb_a_m = unit_conversion.si_from_r_g_optimized(smbh_mass, bh_orb_a, r_g_defined=r_g_in_meters)
        bh_orb_a_cm = bh_orb_a_m.value * 1e2
        # Get orbital frequency
        omega = np.sqrt((const.G.cgs.value * smbh_mass_g) / bh_orb_a_cm**3)

        # Get effective velocity
        V_eff = np.sqrt(sound_speed_cgs**2 + (omega * r_hill_cm)**2)

        # gas capture rate, which with bondi with some corrections
        dm_acc = np.e**(3/2) * np.pi * disk_density_cgs * V_eff * r**2 * np.minimum(1, (disk_height_cgs/r))
        # set jet velocity, [km]/[s]
        v_j = 1e4

        # dm_j and dm_feed given by Epstein-Martin+26
        # dm_j is in units that dm_bondi is in
        dm_j = 1e-4 * (v_j / 1e4)**(-1.5) * (disk_T(bh_orb_a) / 1741)**(1.09) * (disk_density_cgs / 2e-17)**(0.42) * dm_acc
        dm_feed = (1/4) * (np.sqrt((5/3)*dm_edd) + np.sqrt((5/3)*dm_edd + 4*dm_j))

        #print("dm feed")
        #print(dm_feed)
        #print(dm_j)
        #print("difference")
        #print(dm_feed - dm_j)

        # Time steps are in years, but t_v is in seconds, convert 
        #timestep_duration_s = timestep_duration_yr * yr_in_s

        if dm_feed == dm_acc:
            disk_bh_marg_mass_growth_rate = dm_acc
        else:
            # Mass growth rate defined by Epstein-Martin+26 is
            disk_bh_marg_mass_growth_rate = np.sqrt(5/3 * dm_edd * dm_feed) # in G / s
        rate_Msun_yr = disk_bh_marg_mass_growth_rate * yr_in_s / m_sun_g
        #m_accreted_g = disk_bh_marg_mass_growth_rate * timestep_duration_s
        #m_accreted = m_accreted_g / m_sun_g  # in Msun
        #print("marg rate")
        #print(rate_Msun_yr)
        #print("m accreted")
        #print(m_accreted)

        #print("ratio marg/edd")
        #print(rate_Msun_yr/dm_edd)

        # Calculate the total gas mass available to accrete from the annulus carved by BH's orbit:
        #m_gas_tot = 2*disk_density_cgs*np.pi*bh_orb_a_cm*(np.pi*r**2) # should r be r or r_b? THIS IS IN G!
        #print("m gas available")
        #print(m_gas_tot)

        # Calculate the viscous timescale t_v note, this is 400 [s] outfront, not [yr]
        # Maybe check B work at some point but I believe him
        #t_v = 400 * (disk_aspect_ratio(bh_orb_a) / 0.05)**(-2) * (disk_alpha_viscosity / 0.03)**(-1) * (disk_bh_pro_masses / 10) * (bh_orb_a / 150)**(3/2)
        
        #n_refill = timestep_duration_s / t_v

        # Mass grows exponentially for length of timestep:
        disk_bh_pro_new_masses = disk_bh_pro_masses * np.exp((rate_Msun_yr / timestep_duration_yr / disk_bh_pro_masses))
        #print(disk_bh_pro_new_masses)
    #if flag_bh_accretion_regime == 'chaotic':
     #   mdot = ...
        #print(disk_bh_pro_new_masses)

    if flag_bh_accretion_prescription == 'eddington' or flag_bh_accretion_prescription == 'chaotic':
        # Mass grows exponentially for length of timestep:
        disk_bh_pro_new_masses = disk_bh_pro_masses * np.exp(
            disk_bh_eddington_mass_growth_rate * disk_bh_eddington_ratio * timestep_duration_yr)

    assert np.all(disk_bh_pro_new_masses > 0), \
        "disk_bh_pro_new_masses has values <= 0"

    return disk_bh_pro_new_masses

def chaotic_bh_accretion_sign(disk_bh_pro_orbs_a,
                            disk_bh_pro_orbs_ecc,
                            disk_bh_pro_orbs_ecc_crit,
                            disk_bh_eddington_ratio,
                            smbh_mass,
                            timestep_duration_yr,
                            r_g_in_meters,
                            random):
    m_sun_g = 1.98841e+33 
    yr_s = (1 *u.yr).to('s').value
    smbh_mass_g = smbh_mass * m_sun_g

    disk_bh_pro_orbs_a_m = unit_conversion.si_from_r_g_optimized(smbh_mass, disk_bh_pro_orbs_a, r_g_defined=r_g_in_meters)

    # Convert orb_a to cm
    disk_bh_pro_orbs_a_cm = disk_bh_pro_orbs_a_m.value * 1e2

    # Convert orb_a to pc
    disk_bh_pro_orbs_a_pc = (disk_bh_pro_orbs_a_m).to(u.pc).value

    orb_t_s = 2.0 * np.pi * np.sqrt(disk_bh_pro_orbs_a_cm**3 / (const.G.cgs.value * smbh_mass_g))
    orb_t_yr = orb_t_s / yr_s

    # this is my og interpretation
    n_episodes = np.maximum(1, np.floor(timestep_duration_yr / orb_t_yr)).astype(int)
    # S is the number of episodes dfn in Chen+23
    #S = 3e4 * (disk_bh_eddington_ratio / 0.1) * (smbh_mass / 1e8)**0.5 * (disk_bh_pro_orbs_a_pc / 0.3)**-1.5
    #n_episodes = np.maximum(1, np.floor(S)).astype(int)
    #print(n_episodes)
    p_prograde = 0.503
    n_pro = random.binomial(n_episodes, p_prograde, size=len(disk_bh_pro_orbs_a))
    #print(n_pro)

    sign = (2.0 * n_pro - n_episodes) / n_episodes
    #print(direction)
    return sign

def change_bh_spin(disk_bh_pro_spins,
                   disk_bh_pro_spin_angles,
                   disk_bh_eddington_ratio,
                   disk_bh_torque_condition,
                   disk_bh_spin_minimum_resolution,
                   timestep_duration_yr,
                   disk_bh_pro_orbs_a,
                   disk_bh_pro_orbs_ecc,
                   disk_bh_pro_orbs_ecc_crit,
                   smbh_mass,
                   random,
                   r_g_in_meters,
                   flag_bh_accretion_prescription):
    """Updates the spin magnitude of the embedded black holes based on their accreted mass in this timestep.

    Parameters
    ----------
    disk_bh_pro_spins : numpy.ndarray
        Initial spins [unitless] of black holes in prograde orbits around SMBH
    disk_bh_pro_spin_angles : numpy.ndarray
        Initial spin angles [radian] of black holes in prograde orbits around SMBH with :obj:`float` type
    disk_bh_eddington_ratio : float
        Accretion rate of fully embedded stellar mass black hole [Eddington accretion rate].
        1.0=embedded BH accreting at Eddington.
        Super-Eddington accretion rates are permitted.
        User chosen input set by input file
    disk_bh_torque_condition : float
        Fraction of initial mass required to be accreted before BH spin is torqued fully into
        alignment with the AGN disk. We don't know for sure but (Bogdanovic et al. 2007) says
        between 0.01=1% and 0.1=10% is what is required
        User chosen input set by input file
    disk_bh_spin_minimum_resolution : float
        Minimum resolution of spin change followed by code [unitless]
    timestep_duration_yr : float
        Length of timestep [yr]
    disk_bh_pro_orbs_ecc : numpy.ndarray
        Orbital eccentricity [unitless] of BH in prograde orbits around SMBH with :obj:`float` type
    disk_bh_pro_orbs_ecc_crit : float
        Critical value of orbital eccentricity [unitless] below which prograde accretion
        (& migration & binary formation) occurs
    Returns
    -------
    disk_bh_pro_spins_new : numpy.ndarray
        Spin magnitudes [unitless] of black holes after accreting at prescribed rate for one timestep with :obj:`float` type
    disk_bh_pro_spin_new : numpy.ndarray
        Spin angles [radian] of black holes after accreting at prescribed rate for one timestep with :obj:`float` type
    """
    # A retrograde BH a=-1 will spin down to a=0 when it accretes a factor sqrt(3/2)=1.22 in mass (Bardeen 1970).
    # Since M_edd/t = 2.3 e-8 M0/yr or 2.3e-4M0/10kyr then M(t)=M0*exp((M_edd/t)*f_edd*time)
    # so M(t)~1.2=M0*exp(0.2) so in 10^7yr, spin should go a=-1 to a=0. Or delta a ~ 10^-3 every 10^4yr.
    
    normalized_Eddington_ratio = disk_bh_eddington_ratio / 1.0
    normalized_timestep = timestep_duration_yr / 1.e4
    normalized_spin_torque_condition = disk_bh_torque_condition / 0.1

    # Magnitude of spin iteration per normalized timestep
    spin_iteration = (1.e-3 * normalized_Eddington_ratio * normalized_spin_torque_condition * normalized_timestep)
    spin_torque_iteration = (
                6.98e-3 * normalized_Eddington_ratio * normalized_spin_torque_condition * normalized_timestep)

    # Assume same magnitudes and angles as before to start
    disk_bh_pro_spins_new = disk_bh_pro_spins
    disk_bh_spin_angles_new = disk_bh_pro_spin_angles

    # Setting random array of phi angles for each of the progenitors
    # This is allowed to be randomly set since the phi changes so much in between each timestep that the value is random across the entire run
    phi_rand = random.uniform(0, 2 * np.pi, len(disk_bh_pro_spin_angles))

    # Converting spin magnitudes using the spin_angles
    disk_bh_pro_spins_x = disk_bh_pro_spins * np.sin(disk_bh_pro_spin_angles) * np.cos(phi_rand)
    disk_bh_pro_spins_y = disk_bh_pro_spins * np.sin(disk_bh_pro_spin_angles) * np.sin(phi_rand)
    disk_bh_pro_spins_z = disk_bh_pro_spins * np.cos(disk_bh_pro_spin_angles)

    # Assume spin z-comp are the same as before to start
    disk_bh_pro_spins_new_z = disk_bh_pro_spins_z

    if flag_bh_accretion_prescription == 'chaotic':
        sign = chaotic_bh_accretion_sign(disk_bh_pro_orbs_a, 
                                              disk_bh_pro_orbs_ecc, 
                                              disk_bh_pro_orbs_ecc_crit, 
                                              disk_bh_eddington_ratio,
                                              smbh_mass,
                                              timestep_duration_yr,
                                              r_g_in_meters,
                                              random
                                              )
        
        ecc_retro = disk_bh_pro_orbs_ecc > disk_bh_pro_orbs_ecc_crit
        sign = np.where(ecc_retro, -1.0, sign)

        indices_bh_spin_up = np.asarray(sign > 0).nonzero()[0]
        indices_bh_spin_down = np.asarray(sign < 0).nonzero()[0]

        update_weight = np.abs(sign)
       # print(direction)

        # Updating the z-component of the black holes spins
        # disk_bh_pro_spins_new[prograde_orb_ang_mom_indices]=disk_bh_pro_spins_new[prograde_orb_ang_mom_indices]+(4.4e-3*normalized_Eddington_ratio*normalized_spin_torque_condition*normalized_timestep)
        disk_bh_pro_spins_new_z[indices_bh_spin_up] = disk_bh_pro_spins_z[indices_bh_spin_up] + spin_iteration * update_weight[indices_bh_spin_up]
        # Spin down BH with orb ecc > disk_bh_pro_orbs_ecc_crit
        disk_bh_pro_spins_new_z[indices_bh_spin_down] = disk_bh_pro_spins_z[indices_bh_spin_down] - spin_iteration * update_weight[indices_bh_spin_down]

        # Spin up BH are torqued towards zero (ie alignment with disk, so decrease mag of spin angle)
        disk_bh_spin_angles_new[indices_bh_spin_up] = disk_bh_pro_spin_angles[indices_bh_spin_up] - spin_torque_iteration * update_weight[indices_bh_spin_up]
        # Spin down BH with orb ecc > disk_bh_pro_orbs_ecc_crit are torqued toward anti-alignment with disk, incr mag of spin angle.
        disk_bh_spin_angles_new[indices_bh_spin_down] = disk_bh_pro_spin_angles[
                                                            indices_bh_spin_down] + spin_torque_iteration * update_weight[indices_bh_spin_down]

    elif flag_bh_accretion_prescription == 'eddington' or flag_bh_accretion_prescription == 'marg': 
        # Singleton BH with orb_ecc > orb_ecc_crit will spin down bc accrete retrograde
        indices_bh_spin_down = np.asarray(disk_bh_pro_orbs_ecc > disk_bh_pro_orbs_ecc_crit).nonzero()[0]
        # Singleton BH with orb ecc < disk_star_pro_orbs_ecc_crit will spin up b/c accrete prograde
        indices_bh_spin_up = np.asarray(disk_bh_pro_orbs_ecc <= disk_bh_pro_orbs_ecc_crit).nonzero()[0]

        # Updating the z-component of the black holes spins
        # disk_bh_pro_spins_new[prograde_orb_ang_mom_indices]=disk_bh_pro_spins_new[prograde_orb_ang_mom_indices]+(4.4e-3*normalized_Eddington_ratio*normalized_spin_torque_condition*normalized_timestep)
        disk_bh_pro_spins_new_z[indices_bh_spin_up] = disk_bh_pro_spins_z[indices_bh_spin_up] + spin_iteration
        # Spin down BH with orb ecc > disk_bh_pro_orbs_ecc_crit
        disk_bh_pro_spins_new_z[indices_bh_spin_down] = disk_bh_pro_spins_z[indices_bh_spin_down] - spin_iteration

        # Spin up BH are torqued towards zero (ie alignment with disk, so decrease mag of spin angle)
        disk_bh_spin_angles_new[indices_bh_spin_up] = disk_bh_pro_spin_angles[indices_bh_spin_up] - spin_torque_iteration
        # Spin down BH with orb ecc > disk_bh_pro_orbs_ecc_crit are torqued toward anti-alignment with disk, incr mag of spin angle.
        disk_bh_spin_angles_new[indices_bh_spin_down] = disk_bh_pro_spin_angles[
                                                            indices_bh_spin_down] + spin_torque_iteration

    disk_bh_pro_spins_new = np.sqrt(
        disk_bh_pro_spins_x ** 2. + disk_bh_pro_spins_y ** 2. + disk_bh_pro_spins_new_z ** 2.)

    # Housekeeping: Max possible spins. Do not spin above or below these values
    # Max bh spin angle in rads (pi rads = anti-alignment). Do not grow bh spin angle < 0 or > bh_max_spin_angle
    disk_bh_pro_spin_max = 0.98
    disk_bh_pro_spin_min = -0.98
    disk_bh_pro_spins_new[disk_bh_pro_spins_new > disk_bh_pro_spin_max] = disk_bh_pro_spin_max
    disk_bh_pro_spins_new[disk_bh_pro_spins_new < disk_bh_pro_spin_min] = disk_bh_pro_spin_min

    bh_max_spin_angle = 3.10
    disk_bh_spin_angles_new[disk_bh_spin_angles_new < disk_bh_spin_minimum_resolution] = 0.0
    disk_bh_spin_angles_new[disk_bh_spin_angles_new > bh_max_spin_angle] = bh_max_spin_angle
    # Now that the z-components are updated, we can convert the components back into the magnitude for further calculations

    assert np.isfinite(disk_bh_pro_spins_new).all(), \
        "Finite check failure: disk_bh_pro_spins_new"
    assert np.isfinite(disk_bh_spin_angles_new).all(), \
        "Finite check failure: disk_bh_spin_angles_new"

    return disk_bh_pro_spins_new, disk_bh_spin_angles_new


def change_bin_mass(binary_mass_1, binary_mass_2, binary_flag_merging, disk_bh_eddington_ratio,
                    disk_bh_eddington_mass_growth_rate, timestep_duration_yr):
    """Add mass to binary components according to chosen BH mass accretion prescription

    Parameters
    ----------
    blackholes_binary : AGNBinaryBlackHole
        Binary black holes in prograde orbits around SMBH
    disk_bh_eddington_ratio : float
        Accretion rate of fully embedded stellar mass black hole [Eddington accretion rate].
        1.0=embedded BH accreting at Eddington.
        Super-Eddington accretion rates are permitted.
        User chosen input set by input file
    mdisk_bh_eddington_mass_growth_rate : float
        Fractional rate of mass growth [yr^{-1}] AT Eddington accretion rate per year (fixed at 2.3e-8 in mcfacts_sim)
    timestep_duration_yr : float
        Length of timestep [yr]

    Returns
    -------
    blackholes_binary : AGNBinaryBlackHole
        Binary black holes with updated masses after accreting at prescribed rate for one timestep
    """

    # Only interested in BH that have not merged
    idx_non_mergers = np.where(binary_flag_merging >= 0)

    # If all BH have merged then nothing to do
    if (idx_non_mergers[0].shape[0] == 0):
        return (binary_mass_1, binary_mass_2)

    mass_growth_factor = np.exp(disk_bh_eddington_mass_growth_rate * disk_bh_eddington_ratio * timestep_duration_yr)

    mass_1_before = binary_mass_1[idx_non_mergers]
    mass_2_before = binary_mass_2[idx_non_mergers]

    binary_mass_1[idx_non_mergers] = mass_1_before * mass_growth_factor
    binary_mass_2[idx_non_mergers] = mass_2_before * mass_growth_factor

    assert np.all(binary_mass_1 > 0), \
        "binary_mass_1 has values <=0"
    assert np.all(binary_mass_2 > 0), \
        "binary_mass_2 has values <=0"

    return (binary_mass_1, binary_mass_2)


def change_bin_spin_magnitudes(bin_spin_1, bin_spin_2, bin_flag_merging, disk_bh_eddington_ratio,
                               disk_bh_torque_condition, timestep_duration_yr):
    """Add spin according to chosen BH torque prescription

    Given initial binary black hole spins at start of timestep_duration_yr, add spin according to
    chosen BH torque prescription. If spin is greater than max allowed spin, spin is set to max value.

    Parameters
    ----------
    blackholes_binary : AGNBinaryBlackHole
        Binary black holes in prograde orbits around SMBH
    disk_bh_eddington_ratio : float
        Accretion rate of fully embedded stellar mass black hole [Eddington accretion rate].
        1.0=embedded BH accreting at Eddington.
        Super-Eddington accretion rates are permitted.
        User chosen input set by input file
    disk_bh_torque_condition : float
        Fraction of initial mass required to be accreted before BH spin is torqued fully into
        alignment with the AGN disk. We don't know for sure but (Bogdanovic et al. 2007) says
        between 0.01=1% and 0.1=10% is what is required
        User chosen input set by input file
    timestep_duration_yr : float
        Length of timestep [yr]

    Returns
    -------
    blackholes_binary : AGNBinaryBlackHole
        Binary black holes with updated spins after spinning up at prescribed rate for one timestep
    """

    disk_bh_eddington_ratio_normalized = disk_bh_eddington_ratio/1.0  # does nothing?
    timestep_duration_yr_normalized = timestep_duration_yr/1.e4  # yrs to yr/10k?
    disk_bh_torque_condition_normalized = disk_bh_torque_condition/0.1  # what does this do?

    # Set max allowed spin
    max_allowed_spin = 0.98

    # Only interested in BH that have not merged
    idx_non_mergers = np.where(bin_flag_merging >= 0)

    # If all BH have merged then nothing to do
    if (idx_non_mergers[0].shape[0] == 0):
        return (bin_spin_1, bin_spin_2)

    spin_change_factor = 4.4e-3 * disk_bh_eddington_ratio_normalized * disk_bh_torque_condition_normalized * timestep_duration_yr_normalized

    spin_1_before = bin_spin_1[idx_non_mergers]
    spin_2_before = bin_spin_2[idx_non_mergers]

    spin_1_after = spin_1_before + spin_change_factor
    spin_2_after = spin_2_before + spin_change_factor

    spin_1_after[spin_1_after > max_allowed_spin] = max_allowed_spin
    spin_2_after[spin_2_after > max_allowed_spin] = max_allowed_spin

    bin_spin_1[idx_non_mergers] = spin_1_after
    bin_spin_2[idx_non_mergers] = spin_2_after

    return (bin_spin_1, bin_spin_2)


def change_bin_spin_angles(bin_spin_angle_1, bin_spin_angle_2, binary_flag_merging, disk_bh_eddington_ratio,
                           disk_bh_torque_condition, spin_minimum_resolution,
                           timestep_duration_yr):
    """Subtract spin angle according to chosen BH torque prescription

    Given initial binary black hole spin angles at start of timestep, subtract spin angle
    according to chosen BH torque prescription. If spin angle is less than spin minimum
    resolution, spin angle is set to 0.

    Parameters
    ----------
    blackholes_binary : AGNBinaryBlackHole
        binary black holes in prograde orbits around the SMBH
    disk_bh_eddington_ratio : float
        Accretion rate of fully embedded stellar mass black hole [Eddington accretion rate].
        1.0=embedded BH accreting at Eddington.
        Super-Eddington accretion rates are permitted.
        User chosen input set by input file
    disk_bh_torque_condition : float
        Fraction of initial mass required to be accreted before BH spin is torqued fully into
        alignment with the AGN disk. We don't know for sure but (Bogdanovic et al. 2007) says
        between 0.01=1% and 0.1=10% is what is required
        User chosen input set by input file
    timestep_duration_yr : float
        Length of timestep [yr]

    Returns
    -------
    blackholes_binary : AGNBinaryBlackHole
        Binary black holes with updated spin angles after subtracting angle at prescribed rate for one timestep
    """

    disk_bh_eddington_ratio_normalized = disk_bh_eddington_ratio / 1.0  # does nothing?
    timestep_duration_yr_normalized = timestep_duration_yr / 1.e4  # yrs to yr/10k?
    disk_bh_torque_condition_normalized = disk_bh_torque_condition / 0.1  # what does this do?

    # Only interested in BH that have not merged
    idx_non_mergers = np.where(binary_flag_merging >= 0)

    # If all BH have merged then nothing to do
    if (idx_non_mergers[0].shape[0] == 0):
        return (bin_spin_angle_1, bin_spin_angle_2)

    spin_angle_change_factor = 6.98e-3 * disk_bh_eddington_ratio_normalized * disk_bh_torque_condition_normalized * timestep_duration_yr_normalized

    spin_angle_1_before = bin_spin_angle_1[idx_non_mergers]
    spin_angle_2_before = bin_spin_angle_2[idx_non_mergers]

    spin_angle_1_after = spin_angle_1_before - spin_angle_change_factor
    spin_angle_2_after = spin_angle_2_before - spin_angle_change_factor

    spin_angle_1_after[spin_angle_1_after < spin_minimum_resolution] = 0.0
    spin_angle_2_after[spin_angle_2_after < spin_minimum_resolution] = 0.0

    bin_spin_angle_1[idx_non_mergers] = spin_angle_1_after
    bin_spin_angle_2[idx_non_mergers] = spin_angle_2_after

    bin_spin_angle_1[bin_spin_angle_1 < spin_minimum_resolution] = 0.0
    bin_spin_angle_2[bin_spin_angle_2 < spin_minimum_resolution] = 0.0

    return (bin_spin_angle_1, bin_spin_angle_2)


def prograde_bh_accretion_bondi(disk_bh_pro_masses, disk_bh_pro_orb_a, disk_bh_pro_spins, disk_bh_pro_spin_angle,
                                disk_sound_speed, disk_density, disk_aspect_ratio, migration_velocity,
                                disk_bh_torque_condition, disk_bh_spin_minimum_resolution, smbh_mass, timestep_duration_yr):
    smbh_kg = (smbh_mass * u.Msun).to(u.kg) # solar mass to kg
    sound_speed = disk_sound_speed(disk_bh_pro_orb_a) * (u.m / u.s) # m/s
    density = disk_density(disk_bh_pro_orb_a) * (u.kg / u.m**3) # kg/cm^3

    pro_orb_a = (disk_bh_pro_orb_a * const.G * smbh_kg) / (const.c ** 2)
    pro_orb_mass = (disk_bh_pro_masses * u.Msun).to(u.kg) # kg

    timestep = (timestep_duration_yr * u.yr).to(u.s) # seconds

    radius_schwarzschild = (2 * const.G * pro_orb_mass) / const.c ** 2 # m

    spin_component = disk_bh_pro_spins * (radius_schwarzschild / 2)

    comp_1_part_a = (1 - ((4 * (spin_component ** 2)) / (radius_schwarzschild ** 2))) ** (1 / 3)
    comp_1_part_b = (1 + ((2 * spin_component) / radius_schwarzschild)) ** (1 / 3)
    comp_1_part_c = (1 - ((2 * spin_component) / radius_schwarzschild)) ** (1 / 3)
    radius_comp_1 = 1 + (comp_1_part_a * (comp_1_part_b + comp_1_part_c))
    radius_comp_2 = ((3 * ((4 * (spin_component ** 2)) / (radius_schwarzschild ** 2))) + (radius_comp_1 ** 2)) ** (1 / 3)

    radius_isco = (radius_schwarzschild / 2) * (3 + radius_comp_2 - (((3 - radius_comp_1) * (3 + radius_comp_1 + (2 * radius_comp_2))) ** 0.5))
    radius_isco = radius_isco / ((radius_schwarzschild / 2)) # "Normalize"
    radii_bondi = (2 * const.G * pro_orb_mass) / (sound_speed ** 2) # Only using sound speed in this bondi radii approximation

    shear_velocity = radii_bondi * np.sqrt(const.G * smbh_kg / pro_orb_a ** 3) #  m/s

    radii_hill = pro_orb_a * (pro_orb_mass / (3 * smbh_kg)) ** (1/3)
    f_c = 10
    radii_c = np.minimum(radii_hill, radii_bondi)
    disk_height = disk_aspect_ratio(disk_bh_pro_orb_a) * pro_orb_a
    radii_h = np.minimum(radii_hill, disk_height)
    #sigma_gas =  (disk_sound_speed**2 + radii_hill**2 * mig_velocity**2 + (spin * r * mig_velocity)**2)**0.5

    #R_acc = const.G * pro_orb_mass / sigma_gas**2

    assert np.isfinite(sound_speed).all, \
        "sound_speed has non finite values"
    assert np.isfinite(migration_velocity).all, \
        "migration_velocity has non finite values"
    assert np.isfinite(shear_velocity).all, \
        "shear_velocity has non finite values"

    mdot = (f_c * radii_h * radii_c * density * (sound_speed**2 + migration_velocity**2 + shear_velocity**2)**0.5)

    mdot = np.where(~np.isfinite(mdot), 0, mdot)

    delta_m = mdot * timestep

    # According to Barry, eddington is ~2x10^-3 of unit spin per timestep
    spin_magnitude_change = (0.3849 * (1 / pro_orb_mass) * (
                (1 + (2 * np.sqrt((3 * radius_isco) - 2))) / np.sqrt(1 - (2 / (3 * radius_isco)))) - (
                                         (2 * disk_bh_pro_spins) / pro_orb_mass)) * delta_m

    spin_magnitude_change[~np.isfinite(spin_magnitude_change)] = 0

    final_mass = (disk_bh_pro_masses * u.Msun).to(u.kg) + delta_m  # kg
    final_mass = final_mass.to(u.Msun).value

    # Final spin = old spin + change in spin
    final_spin_magnitude = disk_bh_pro_spins + spin_magnitude_change

    eddington_ratio = delta_m / pro_orb_mass
    normalized_spin_torque_condition = disk_bh_torque_condition / 0.1
    spin_torque_iteration = (6.98e-3 * eddington_ratio.value * normalized_spin_torque_condition * (timestep_duration_yr * 1e4))

    final_spin_angle = disk_bh_pro_spin_angle + spin_torque_iteration

    disk_bh_pro_spin_max = 0.98
    disk_bh_pro_spin_min = -0.98
    final_spin_magnitude[final_spin_magnitude > disk_bh_pro_spin_max] = disk_bh_pro_spin_max
    final_spin_magnitude[final_spin_magnitude < disk_bh_pro_spin_min] = disk_bh_pro_spin_min
    final_spin_magnitude[~np.isfinite(final_spin_magnitude)] = disk_bh_pro_spin_max

    bh_max_spin_angle = 3.10
    final_spin_angle[final_spin_angle < disk_bh_spin_minimum_resolution] = 0.0
    final_spin_angle[final_spin_angle > bh_max_spin_angle] = bh_max_spin_angle
    final_spin_angle[~np.isfinite(final_spin_angle)] = bh_max_spin_angle

    assert np.isfinite(final_spin_magnitude).all(), \
        "final_spin_magnitude has non finite values"
    assert np.all(final_spin_magnitude < 1), \
        "final_spin_magnitude has values >= 0.98"
    assert np.all(final_mass >= 0), \
        "final_mass has values <= 0"
    assert np.isfinite(final_mass).all(), \
        "final_mass has non finite values"
    assert np.isfinite(final_spin_angle).all(), \
        "final_spin_angle has non finite values"

    return final_mass, final_spin_magnitude.value, final_spin_angle


class ProgradeBlackHoleBondi(TimelineActor):
    def __init__(self, name: str = None, settings: SettingsManager = None, target_array: str = ""):
        super().__init__("Prograde Black Hole Bondi Accretion" if name is None else name, settings)
        self.target_array = target_array

    def perform(self, timestep: int, timestep_length: float, time_passed: float, filing_cabinet: FilingCabinet,
                agn_disk: AGNDisk, random_generator: Generator):
        sm = self.settings

        if self.target_array not in filing_cabinet:
            return

        blackholes_array = filing_cabinet.get_array(self.target_array, AGNBlackHoleArray)

        mass_edd = change_bh_mass(
            blackholes_array.mass,
            sm.disk_bh_eddington_ratio,
            sm.disk_bh_eddington_mass_growth_rate,
            timestep_length
        )

        spin_edd, spin_angle_edd = change_bh_spin(
            blackholes_array.spin,
            blackholes_array.spin_angle,
            sm.disk_bh_eddington_ratio,
            sm.disk_bh_torque_condition,
            sm.disk_bh_spin_resolution_min,
            timestep_length,
            blackholes_array.orb_ecc,
            sm.disk_bh_pro_orb_ecc_crit,
            random_generator
        )

        mass_bondi, spin_bondi, spin_angle_bondi = prograde_bh_accretion_bondi(
            blackholes_array.mass,
            blackholes_array.orb_a,
            blackholes_array.spin,
            blackholes_array.spin_angle,
            agn_disk.disk_sound_speed,
            agn_disk.disk_density,
            agn_disk.disk_aspect_ratio,
            blackholes_array.migration_velocity,
            sm.disk_bh_torque_condition,
            sm.disk_bh_spin_resolution_min,
            sm.smbh_mass,
            timestep_length
        )

        blackholes_array.mass = mass_edd + (mass_bondi * sm.bondi_fraction)
        blackholes_array.spin = spin_edd + (spin_bondi * sm.bondi_fraction)
        blackholes_array.spin_angle = spin_angle_edd + (spin_angle_bondi * sm.bondi_fraction)

        blackholes_array.consistency_check()


class ProgradeBlackHoleAccretion(TimelineActor):
    def __init__(self, name: str = None, settings: SettingsManager = None, target_array: str = ""):
        super().__init__("Prograde Black Hole Accretion" if name is None else name, settings)
        self.target_array = target_array

    def perform(self, timestep: int, timestep_length: float, time_passed: float, filing_cabinet: FilingCabinet,
                agn_disk: AGNDisk, random_generator: Generator):
        sm = self.settings

        if self.target_array not in filing_cabinet:
            return

        blackholes_array = filing_cabinet.get_array(self.target_array, AGNBlackHoleArray)

        blackholes_array.mass = change_bh_mass(
            blackholes_array.mass,
            sm.disk_bh_eddington_ratio,
            sm.disk_bh_eddington_mass_growth_rate,
            timestep_length,
            blackholes_array.orb_a,
            agn_disk.disk_aspect_ratio,
            agn_disk.temp_func, 
            agn_disk.disk_density, 
            agn_disk.disk_sound_speed,
            sm.disk_alpha_viscosity,
            agn_disk.smbh_mass,
            sm.r_g_in_meters,
            sm.flag_bh_accretion_prescription
        )

        blackholes_array.spin, blackholes_array.spin_angle = change_bh_spin(
            blackholes_array.spin,
            blackholes_array.spin_angle,
            sm.disk_bh_eddington_ratio,
            sm.disk_bh_torque_condition,
            sm.disk_bh_spin_resolution_min,
            timestep_length,
            blackholes_array.orb_a,
            blackholes_array.orb_ecc,
            sm.disk_bh_pro_orb_ecc_crit,
            agn_disk.smbh_mass,
            random_generator,
            sm.r_g_in_meters,
            sm.flag_bh_accretion_prescription
        )

        blackholes_array.consistency_check()

        # TODO: Stars


class BinaryBlackHoleAccretion(TimelineActor):
    def __init__(self, name: str = None, settings: SettingsManager = None, reality_merge_checks: bool = False):
        super().__init__("Binary Black Hole Accretion" if name is None else name, settings)

        self.reality_merge_checks = reality_merge_checks

    def perform(self, timestep: int, timestep_length: float, time_passed: float, filing_cabinet: FilingCabinet,
                agn_disk: AGNDisk, random_generator: Generator):
        sm = self.settings

        if sm.bbh_array_name not in filing_cabinet:
            return

        blackholes_binary = filing_cabinet.get_array(sm.bbh_array_name, AGNBinaryBlackHoleArray)

        blackholes_binary.mass, blackholes_binary.mass_2 = change_bin_mass(
            blackholes_binary.mass,
            blackholes_binary.mass_2,
            blackholes_binary.flag_merging,
            sm.disk_bh_eddington_ratio,
            sm.disk_bh_eddington_mass_growth_rate,
            timestep_length,
        )

        blackholes_binary.spin, blackholes_binary.spin_2 = change_bin_spin_magnitudes(
            blackholes_binary.spin,
            blackholes_binary.spin_2,
            blackholes_binary.flag_merging,
            sm.disk_bh_eddington_ratio,
            sm.disk_bh_torque_condition,
            timestep_length,
        )

        blackholes_binary.spin_angle, blackholes_binary.spin_angle_2 = change_bin_spin_angles(
            blackholes_binary.spin_angle,
            blackholes_binary.spin_angle_2,
            blackholes_binary.flag_merging,
            sm.disk_bh_eddington_ratio,
            sm.disk_bh_torque_condition,
            sm.disk_bh_spin_resolution_min,
            timestep_length,
        )

        blackholes_binary.consistency_check()

        if not self.reality_merge_checks:
            return

        checks.binary_reality_check(sm, filing_cabinet, self.log)
        checks.flag_binary_mergers(sm, filing_cabinet)
