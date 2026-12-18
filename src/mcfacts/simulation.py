"""
simulation.py contains the canonical simulation supported by the McFACTS collaboration.
"""
######## Imports ########
#### Standard library ####
import os
import shutil
import time
#### Third Party ####
from tqdm.auto import tqdm

#### Local ####
from mcfacts.inputs.settings_manager import SettingsManager
from mcfacts.modules.accretion import ProgradeBlackHoleAccretion, BinaryBlackHoleAccretion, ProgradeBlackHoleBondi
from mcfacts.modules.damping import ProgradeBlackHoleDamping, BinaryBlackHoleDamping
from mcfacts.modules.disk_capture import EvolveRetrogradeBlackHoles, RecaptureBinaryBlackHoles, \
    CaptureNSCProgradeBlackHoles
from mcfacts.modules.dynamics import SingleBlackHoleDynamics, BinaryBlackHoleDynamics, BinaryBlackHoleIonization, \
    BinaryBlackHoleSpheroidDynamics, BinaryBlackHoleEccDynamics
from mcfacts.modules.formation import BinaryBlackHoleFormation
from mcfacts.modules.gas_hardening import BinaryBlackHoleGasHardening
from mcfacts.modules.gw import BinaryBlackHoleEvolveGW, InnerBlackHoleDynamics
from mcfacts.modules.merge import ProcessBinaryBlackHoleMergers, ProcessEMRIMergers
from mcfacts.modules.migration import ProgradeBlackHoleMigration, BinaryBlackHoleMigration
from mcfacts.objects.actors import InitialBlackHoleReclassification, InnerDiskFilter, FlipRetroProFilter, \
    InitialStarReclassification
from mcfacts.objects.actors.reality_checks import SingleBlackHoleRealityCheck, BinaryBlackHoleRealityCheck
from mcfacts.objects.agn_object_array import *
from mcfacts.objects.disk import AGNDisk
from mcfacts.objects.galaxy import Galaxy
from mcfacts.objects.populators import SingleBlackHolePopulator, SingleStarPopulator
from mcfacts.objects.snapshot import SnapshotHandler, TxtSnapshotHandler
from mcfacts.objects.snapshot import IniSnapshotHandler
from mcfacts.objects.snapshot import HDF5SnapshotHandler
from mcfacts.objects.timeline import SimulationTimeline
# MM MOD 10 27 2026
from mcfacts.setup.setupdiskblackholes import setup_disk_nbh
import pdb
from mcfacts.utilities import PostFACTS_Conversions as pq


#### Methods
def run_galaxy(
        settings    : SettingsManager,
        galaxy      : Galaxy,
        agn_disk    : AGNDisk = None,
    ):
    """Run an individual galaxy which has already been initialized"""

    # Hard checks on types
    if not isinstance(settings, SettingsManager):
        raise TypeError(
            f"settings is type {type(settings)}; "
            "should be SettingsManager."
        )
    if not isinstance(galaxy, Galaxy):
        raise TypeError(
            f"galaxy is type {type(galaxy)}; "
            "should be Galaxy."
        )

    # Check disk; VD: this could be useful for stuff I have planned
    if agn_disk is None:
        agn_disk = AGNDisk(settings)

    # Create timeline to classify objects created during population
    pre_timeline = SimulationTimeline("Reclassification", timesteps=1, timestep_length=0)

    # Run stars reclassification first, since it can convert stars to bh under certain conditions
    pre_timeline.add_timeline_actor(InitialStarReclassification())
    pre_timeline.add_timeline_actor(InitialBlackHoleReclassification())
    pre_timeline.add_timeline_actor(SingleBlackHoleRealityCheck())

    galaxy.run(pre_timeline, agn_disk)

    # Create timeline to run main simulation
    active_phase_timeline = SimulationTimeline(
        "Active Timeline",
        timesteps=settings.active_timestep_num,
        timestep_length=galaxy.settings.active_timestep_duration_yr,
    )

    # Initial check to make sure our single black holes are real
    active_phase_timeline.add_timeline_actor(SingleBlackHoleRealityCheck())

    # Get names of different singleton arrays we run through the same module
    # Single retrograde evolution is currently handled separately and not passed as a target array.git
    prograde_array = galaxy.settings.bh_prograde_array_name
    innerdisk_array = galaxy.settings.bh_inner_disk_array_name
    inner_gw_only_array = galaxy.settings.bh_inner_gw_array_name

    # Single Object Physics
    active_phase_timeline.add_timeline_actors([
        ProgradeBlackHoleMigration(target_array=innerdisk_array),
        ProgradeBlackHoleMigration(target_array=prograde_array),
        SingleBlackHoleRealityCheck(),

        ProgradeBlackHoleAccretion(target_array=innerdisk_array),
        ProgradeBlackHoleAccretion(target_array=prograde_array),
        ProgradeBlackHoleDamping(target_array=innerdisk_array),
        ProgradeBlackHoleDamping(target_array=prograde_array),

        EvolveRetrogradeBlackHoles(),
        SingleBlackHoleRealityCheck(),

        InnerBlackHoleDynamics(target_array=innerdisk_array),
        InnerBlackHoleDynamics(target_array=inner_gw_only_array),
        SingleBlackHoleDynamics(target_array=innerdisk_array),
        SingleBlackHoleDynamics(target_array=prograde_array),
    ])

    # Binary Object Physics
    active_phase_timeline.add_timeline_actors([
        BinaryBlackHoleDamping(),

        BinaryBlackHoleDynamics(reality_merge_checks=False),
        ProcessBinaryBlackHoleMergers(),

        BinaryBlackHoleEccDynamics(reality_merge_checks=False),
        ProcessBinaryBlackHoleMergers(),

        BinaryBlackHoleGasHardening(reality_merge_checks=False),
        ProcessBinaryBlackHoleMergers(),

        BinaryBlackHoleAccretion(reality_merge_checks=False),
        ProcessBinaryBlackHoleMergers(),

        BinaryBlackHoleSpheroidDynamics(reality_merge_checks=False),
        ProcessBinaryBlackHoleMergers(),

        RecaptureBinaryBlackHoles(),
        BinaryBlackHoleMigration(),
        BinaryBlackHoleRealityCheck(),

        BinaryBlackHoleEvolveGW(),

        BinaryBlackHoleIonization(),
        ProcessBinaryBlackHoleMergers(),

        BinaryBlackHoleFormation()
    ])

    # Create new prograde black holes
    active_phase_timeline.add_timeline_actor(CaptureNSCProgradeBlackHoles())

    # Population Filters
    active_phase_timeline.add_timeline_actor(InnerDiskFilter())
    active_phase_timeline.add_timeline_actor(FlipRetroProFilter())

    # Handle EMRI Dynamics
    active_phase_timeline.add_timeline_actor(ProcessEMRIMergers())

    # Rub the active timeline
    galaxy.run(active_phase_timeline, agn_disk)

def main(settings: SettingsManager):

    tic = time.perf_counter()
    ## Setup the filesystem for a run ##
    # Check for existing output files and overwrite flags
    # TODO: These checks probably should be done via the snapshot handler
    if settings.overwrite_files == False and os.path.isdir(settings.output_dir):
        raise FileExistsError(
            f"Output directory {settings.output_dir} already exist. "
            "Set --overwrite_files=True to clear the directory."
        )

    if settings.overwrite_files and os.path.isdir(settings.output_dir):
        shutil.rmtree(settings.output_dir)

    # Create the IO handlers and save the current settings
    cabinet_snapshot_handler = settings.new_cabinet_snapshot()
    settings_snapshot_handler = settings.new_settings_snapshot()

    if isinstance(settings_snapshot_handler, TxtSnapshotHandler):
        settings_snapshot_handler.save_settings(
            settings.output_dir,
            "settings",
            settings,
        )
    elif isinstance(settings_snapshot_handler, IniSnapshotHandler):
        settings_snapshot_handler.save_settings(
            settings.output_dir,
            "settings",
            settings,
        )
    elif isinstance(settings_snapshot_handler, HDF5SnapshotHandler):
        settings_snapshot_handler.save_settings(
            settings.output_dir,
            settings.hdf5_snapshot_file,
            settings,
        )
    else:
        raise NotImplementedError(
            "I don't know how to save settings using "
            f"{settings_snapshot_handler}"
        )

    ## Initialize objects that should persist across galaxies ##

    # Load disk model and setup empty filing cabinet for result populations
    agn_disk = AGNDisk(settings)
    population_cabinet = FilingCabinet()

    # print the settings bc im so tired
    print(settings.autocalc_pericenter_lim)

    # Initialize progress bar
    pbar = tqdm(total=settings.galaxy_num, position=0, leave=True)


    for galaxy_id in range(settings.galaxy_num):
        # Update progress bar with information
        pbar.set_description(f"Running Galaxy {galaxy_id}")
        pbar.update(1)

        ## Define the galaxy object ##
        # The Galaxy class creates a random generated based on this seed,
        # Philox output for n and n+-1 seeds are uncorrelated
        galaxy_seed = settings.seed - galaxy_id

        # Create instance of galaxy
        galaxy = Galaxy(
            seed=galaxy_seed,
            runs_folder=settings.output_dir,
            galaxy_id=str(galaxy_id),
            settings=settings,
        )

        ## Populate galaxy with a new population ##
        # Create instance of populators
        single_bh_populator = SingleBlackHolePopulator()
        single_star_populator = SingleStarPopulator()
        galaxy.populate([single_bh_populator, single_star_populator], agn_disk)
        

        ## Run the galaxy ##
        run_galaxy(settings, galaxy, agn_disk=agn_disk)

        ## Manage simulation outputs ##
        # Ignore consistency checks on these arrays since they are allowed to have duplicates
        population_cabinet.ignore_consistency_check("blackholes_merged")
        population_cabinet.ignore_consistency_check("blackholes_lvk")

        population_arrays = {
            "blackholes_merged": [settings.bbh_merged_array_name],
            "blackholes_lvk": [settings.bbh_gw_array_name],
            "blackholes_ejected": [settings.bh_ejected_array_name],
            "blackholes_emri": [settings.bh_inner_disk_array_name, settings.bh_inner_gw_array_name, settings.emri_array_name],
            # edited for MM final project
            "blackholes_fell_in_pro":['blackholes_fell_in_pro'],
            "blackholes_fell_in_bin":['blackholes_fell_in_bin'],
            "blackholes_fell_in_retro":['blackholes_fell_in_retro'],
            "blackholes_hyperbolic_pro":['blackholes_hyperbolic_pro'],
            "blackholes_hyperbolic_bin":['blackholes_hyperbolic_bin'],
            "blackholes_hyperbolic_retro":['blackholes_hyperbolic_retro'],
        }

        for key, value in population_arrays.items():
            for object_array_name in value:
                if object_array_name not in galaxy.filing_cabinet:
                    continue

                object_array = galaxy.filing_cabinet.get_array(object_array_name)
                object_array.galaxy_id = np.full(len(object_array.unique_id), galaxy_id)

                population_cabinet.create_or_append_array(key, object_array)

    pbar.close()

    #pdb.set_trace()

    if settings.disk_nbh_fully_calc:
        ## MM MOD 10 27 2026 - if on the very LAST galaxy, print NBH and all intermediary calculations. 
        ## must be done on the last one to not interfere w the loading bar. 
        dbhnum_mbh = settings.nsc_imf_bh_mode # w defaults as I expect them to be at time of writing, this would be 10
        dbhnum_mstar = settings.nsc_imf_bh_mode/settings.nsc_ratio_bh_mass_star_mass # w defaults as I expect them to be at time of writing, this would be 10/10 = 1
    
        final_disk_nbh = setup_disk_nbh(nsc_mass = settings.nsc_mass, disk_radius_outer = settings.disk_radius_outer, 
        nsc_radius_crit = settings.nsc_radius_crit, nsc_radius_outer = settings.nsc_radius_outer, 
        nsc_ratio_bh_num_star_num = settings.nsc_ratio_bh_num_star_num, 
        smbh_mass = settings.smbh_mass, agn_disk = agn_disk, 
        nsc_density_index_inner = settings.nsc_density_index_inner, nsc_density_index_outer = settings.nsc_density_index_outer, 
        num_points_diskvol_interp = settings.disk_nbh_num_points_diskvol_interp, m_bh = dbhnum_mbh, m_star = dbhnum_mstar, forceround = True, dar_min_rg = settings.disk_nbh_dar_min_rg,
    debugprints = settings.disk_nbh_debugprints)
        print(f"setup_disk_nbh results: {final_disk_nbh}")
        #print(f"Note that initial Nbh may vary by one between different galaxies.") # removing this comment because it does not seem to be true at this stage of the simulation. For some reason I occasionally got slight variations when running for 4 Myr on a much older version of this and I still don't know why; may have been sth that got fixed by a different commit for a different fix between then and now. 
    
    # Save the entire population cabinet
    if isinstance(cabinet_snapshot_handler, TxtSnapshotHandler):
        cabinet_snapshot_handler.save_cabinet(
            settings.output_dir,
            "population",
            population_cabinet,
        )
    elif isinstance(cabinet_snapshot_handler, HDF5SnapshotHandler):
        cabinet_snapshot_handler.save_cabinet(
            settings.output_dir,
            settings.hdf5_snapshot_file,
            population_cabinet,
        )
    else:
        NotImplementedError(
            "I don't know how to save the population using "
            f"{cabinet_snapshot_handler}"
        )
    toc = time.perf_counter()
    # just for MM final project - confirm settings in re pericenter. 
    print(f"Pericenter settings: autocalc = {settings.autocalc_pericenter_lim}, hard limit if autocalc is False = {settings.pericenter_lim}")
    # IF settings allow, convert output from HDF5 to PostFACTS-interfaceable parquet tables. 
    if settings.convert_to_parquet:
        # check that cabinet / settings are being saved in such a way that PostFACTS can read them.
        
        if [settings.cabinet_snapshot, settings.hdf5_snapshot_compression, settings.settings_snapshot] == ['hdf5', 'none', 'txt']:
            print(f"Converting output files to PostFACTS-compatible parquet format.")
            if settings.output_dir[-1] == '/':
                print(f"Files will be saved to {settings.output_dir[:-1]}_HDF5_PQed")
            else:
                print(f"Files will be saved to {settings.output_dir}_HDF5_PQed")
            pq.convert_HDF5_to_parquet(settings.output_dir)
        else:
            print(f"Cannot convert outputs to parquet -- [settings.cabinet_snapshot, settings.hdf5_snapshot_compression, settings.settings_snapshot] must equal ['hdf5', None, 'txt']; instead equal {[settings.cabinet_snapshot, settings.hdf5_snapshot_compression, settings.settings_snapshot]}")
            
    
    print(f"Time: {toc-tic:.6f} seconds!")
    

if __name__ == "__main__":
    main(SettingsManager())
