from numpy.random import Generator

from mcfacts.inputs.settings_manager import SettingsManager
from mcfacts.objects.agn_object_array import FilingCabinet, AGNBlackHoleArray
from mcfacts.objects.disk import AGNDisk
from mcfacts.objects.timeline import TimelineActor
from mcfacts.utilities.checks import binary_reality_check
# add debugger
import pdb
import numpy as np

def perigee_radius(a, e):
    """calculate perigee radius according to orbital semi-major axis (a) and eccentrity (e)."""
    return(a*(1-e))
def full_Rms_in_Rg(spin, isprograde):
    """From https://en.wikipedia.org/wiki/Innermost_stable_circular_orbit:
    Calculate the exact R_ISCO (or R_ms as they call it -- minimum stable? ) for a spinning black hole. 
    Since right now the central SMBH doesn't have any spin, we don't actually need to worry about this.
    """
    z1 = 1 + ( (1-(spin**2))**(1/3) )*(  ((1+(spin))**(1/3)) + ((1-spin)**(1/3))  )
    z2 = np.sqrt( 3*(spin**2) + (z1**2) )
    if isprograde:
        factor = (3+z2    +   np.sqrt(  (3-z1)*(3+z1+(2*z2))  ))
    else:
        factor = (3+z2    -   np.sqrt(  (3-z1)*(3+z1+(2*z2))  ))
    return(factor)

class SingleBlackHoleRealityCheck(TimelineActor):
    def __init__(self, name: str = None, settings: SettingsManager = None):
        super().__init__("Single Black Hole Reality Check" if name is None else name, settings)

    def perform(self, timestep: int, timestep_length: float, time_passed: float, filing_cabinet: FilingCabinet,
                agn_disk: AGNDisk, random_generator: Generator):
        sm = self.settings

        # Prograde black hole hyperbolic check
        if sm.bh_prograde_array_name in filing_cabinet:
            blackholes_pro = filing_cabinet.get_array(sm.bh_prograde_array_name, AGNBlackHoleArray)

            bh_pro_id_ecc_hyperbolic = blackholes_pro.unique_id[blackholes_pro.orb_ecc >= 1.]
            if len(bh_pro_id_ecc_hyperbolic) > 0:
                self.log(f"{len(bh_pro_id_ecc_hyperbolic)} prograde bh have an orb_ecc > 1.0 and will be removed.")
                
                hyperbolic_pro = blackholes_pro.copy()
                hyperbolic_pro.keep_only(bh_pro_id_ecc_hyperbolic)
                blackholes_pro.remove_all(bh_pro_id_ecc_hyperbolic)
                filing_cabinet.create_or_append_array('blackholes_hyperbolic_pro', hyperbolic_pro)
                

            # MM note: interesting that we don't add those to the ejected list. they just vanish. hmmmmmmm.
            # Check that perigee is greater than limit TO DO: add arg for what that limit is MM
            if sm.autocalc_pericenter_lim:
                raise TypeError("help you werent supposed to run this code.")
                perigee_check_fails_pro = [blackholes_pro.unique_id[ind] for ind, itm in 
                                  enumerate(blackholes_pro.unique_id) 
                                       if perigee_radius(blackholes_pro.orb_a[ind], blackholes_pro.orb_ecc[ind])
                                           < full_Rms_in_Rg(blackholes_pro.spin[ind], isprograde = True)]
            else:
                perigee_check_fails_pro = [blackholes_pro.unique_id[ind] for ind, itm in 
                                  enumerate(blackholes_pro.unique_id) 
                                       if perigee_radius(blackholes_pro.orb_a[ind], blackholes_pro.orb_ecc[ind]) < sm.pericenter_lim]

            if len(perigee_check_fails_pro) > 0:
                self.log(f"{len(perigee_check_fails_pro)} prograde bh have a perigee radius < {sm.pericenter_lim} Rg and will be eaten by the SMBH!")
                fell_in_pro = blackholes_pro.copy()
                fell_in_pro.keep_only(perigee_check_fails_pro)
                blackholes_pro.remove_all(perigee_check_fails_pro)

                filing_cabinet.create_or_append_array('blackholes_fell_in_pro', fell_in_pro)


            ejected_ids = blackholes_pro.unique_id[blackholes_pro.orb_a >= sm.disk_radius_outer]
            if len(ejected_ids) > 0:
                self.log(f"{len(ejected_ids)} prograde bh have an orb_a > disk_outer_radius and will be ejected.")

                ejected = blackholes_pro.copy()
                ejected.keep_only(ejected_ids)

                blackholes_pro.remove_all(ejected_ids)

                filing_cabinet.create_or_append_array(sm.bh_ejected_array_name, ejected)

            blackholes_pro.consistency_check()

        # Retrograde black hole hyperbolic check
        if sm.bh_retrograde_array_name in filing_cabinet:
            blackholes_retro = filing_cabinet.get_array(sm.bh_retrograde_array_name, AGNBlackHoleArray)
            bh_retro_id_ecc_hyperbolic = blackholes_retro.unique_id[blackholes_retro.orb_ecc >= 1.]

            if len(bh_retro_id_ecc_hyperbolic) > 0:
                self.log(f"{len(bh_retro_id_ecc_hyperbolic)} retrograde bh have an orb_ecc > 1.0 and will be removed.")
                
                hyperbolic_retro = blackholes_retro.copy()
                hyperbolic_retro.keep_only(bh_retro_id_ecc_hyperbolic)
                blackholes_retro.remove_all(bh_retro_id_ecc_hyperbolic)
                filing_cabinet.create_or_append_array('blackholes_hyperbolic_retro', hyperbolic_retro)

            # Check that perigee is greater than limit TO DO: add arg for what that limit is MM
            if sm.autocalc_pericenter_lim:
                perigee_check_fails_retro = [blackholes_retro.unique_id[ind] for ind, itm in 
                                  enumerate(blackholes_retro.unique_id) 
                                       if perigee_radius(blackholes_retro.orb_a[ind], blackholes_retro.orb_ecc[ind])
                                           < full_Rms_in_Rg(blackholes_retro.spin[ind], isprograde= False)]
            else:
                perigee_check_fails_retro = [blackholes_retro.unique_id[ind] for ind, itm in 
                                  enumerate(blackholes_retro.unique_id) 
                                       if perigee_radius(blackholes_retro.orb_a[ind], blackholes_retro.orb_ecc[ind]) < sm.pericenter_lim]


            if len(perigee_check_fails_retro) > 0:
                self.log(f"{len(perigee_check_fails_retro)} retrograde bh have a perigee radius < {sm.pericenter_lim} Rg and will be eaten by the SMBH!")
                fell_in_retro = blackholes_retro.copy()
                fell_in_retro.keep_only(perigee_check_fails_retro)
                
                blackholes_retro.remove_all(perigee_check_fails_retro)

                filing_cabinet.create_or_append_array('blackholes_fell_in_retro', fell_in_retro)
                if full_Rms_in_Rg(fell_in_retro.spin, False).max() > sm.pericenter_lim:
                    pdb.set_trace()

        # Check that perigee is less than limit TO DO: add arg for what that limit is MM
        
       


class BinaryBlackHoleRealityCheck(TimelineActor):
    def __init__(self, name: str = None, settings: SettingsManager = None):
        super().__init__("Binary Black Hole Reality Check" if name is None else name, settings)

    def perform(self, timestep: int, timestep_length: float, time_passed: float, filing_cabinet: FilingCabinet,
                agn_disk: AGNDisk, random_generator: Generator):
        sm = self.settings

        binary_reality_check(sm, filing_cabinet, self.log)
