import uuid
from collections import Counter
from abc import ABC, abstractmethod
import copy
from typing import Any, TypeVar, Type

import numpy as np
import numpy.typing as npt
from typing_extensions import override


class AGNObjectArray(ABC):
    """
    AGNObjectArray is an abstract base class for managing arrays of AGN (Active Galactic Nuclei) objects with specific properties.

    Attributes:
        unique_id (npt.NDArray[uuid.UUID]): Array of unique identifiers for each AGN object.
        mass (npt.NDArray[np.float64]): Array of masses for the AGN objects.
        spin (npt.NDArray[np.float64]): Array of spin magnitudes for the AGN objects.
        spin_angle (npt.NDArray[np.float64]): Array of spin angles for the AGN objects.
        orb_a (npt.NDArray[np.float64]): Array of orbital semi-major axes.
        orb_inc (npt.NDArray[np.float64]): Array of orbital inclinations.
        orb_ecc (npt.NDArray[np.float64]): Array of orbital eccentricities.
        orb_ang_mom (npt.NDArray[np.float64]): Array of orbital angular momenta.
        orb_arg_periapse (npt.NDArray[np.float64]): Array of arguments of periapsis.
        migration_velocity (npt.NDArray[np.float64]): Array of migration velocity.
        gen (npt.NDArray[np.float64]): Array of generation numbers.
        parent_unique_id (npt.NDArray[uuid.UUID]): Array of unique identifiers for the first parent AGN object.
        parent_unique_id_2 (npt.NDArray[uuid.UUID]): Array of unique identifiers for the second parent AGN object.
        skip_consistency_check (bool): Flag for disabling internal consistency checks, useful for creating empty arrays.

    Methods:
        __len__(): Returns the number of AGN objects in the array.
        consistency_check(): Method for verifying the consistency of the internal array and preventing duplicates.
        get_super_dict(): Abstract method returning the internal arrays of the object as a dictionary.
        add_objects(agnObjectArray: 'AGNObjectArray'): Abstract method to concatenate properties of another AGNObjectArray into this one. Must be implemented by a subclass.
    """

    def __init__(self,
                 unique_id: npt.NDArray[uuid.UUID] = np.array([], dtype=uuid.UUID),
                 galaxy_id: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 mass: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin_angle: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 orb_a: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 orb_inc: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 orb_ecc: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 orb_ang_mom: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 orb_arg_periapse: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 migration_velocity: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 gen: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 parent_unique_id: npt.NDArray[uuid.UUID] = np.array([], dtype=uuid.UUID),
                 parent_unique_id_2: npt.NDArray[uuid.UUID] = np.array([], dtype=uuid.UUID),
                 time: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 skip_consistency_check: bool = False,
                 **kwargs):

        if len(mass) > 0 and len(unique_id) == 0:
            raise ValueError("AGNObjectArray must be initialized with unique_id filled.")

        # Size of id is 16 bytes. In 1 GB of memory, you can store 62,500,000 ids.
        # Since its not raw byte, that number is a bit smaller, but it should not cause any space issues.
        self.unique_id = unique_id

        self.galaxy_id = np.full(len(unique_id), int(0), dtype=np.int64) if len(galaxy_id) == 0 else galaxy_id

        self.mass = mass # Mass is required, if this is missing the consistency check with throw an error.
        self.spin = np.full(len(unique_id), 0., dtype=np.float64) if len(spin) == 0 else spin
        self.spin_angle = np.full(len(unique_id), 0., dtype=np.float64) if len(spin_angle) == 0 else spin_angle
        self.orb_a = np.full(len(unique_id), 0., dtype=np.float64) if len(orb_a) == 0 else orb_a
        self.orb_inc = np.full(len(unique_id), 0., dtype=np.float64) if len(orb_inc) == 0 else orb_inc
        self.orb_ecc = np.full(len(unique_id), 0., dtype=np.float64) if len(orb_ecc) == 0 else orb_ecc
        self.orb_ang_mom = np.full(len(unique_id), 0., dtype=np.float64) if len(orb_ang_mom) == 0 else orb_ang_mom
        self.orb_arg_periapse = np.full(len(unique_id), 0., dtype=np.float64) if len(orb_arg_periapse) == 0 else orb_arg_periapse
        self.migration_velocity = np.full(len(unique_id), 0., dtype=np.float64) if len(migration_velocity) == 0 else migration_velocity
        self.parent_unique_id = np.full(len(unique_id), uuid.UUID(int=0), dtype=uuid.UUID) if len(parent_unique_id) == 0 else parent_unique_id
        self.parent_unique_id_2 = np.full(len(unique_id), uuid.UUID(int=0), dtype=uuid.UUID) if len(parent_unique_id_2) == 0 else parent_unique_id_2

        # TODO: One of our modules is passing a float for this value, it should be int. Not game-breaking, but we should ensure type sameness
        self.gen: npt.NDArray[np.int64] = np.full(len(unique_id), int(1), dtype=np.int64) if len(gen) == 0 else gen

        self.time = np.full(len(unique_id), 0., dtype=np.float64) if len(time) == 0 else time

        self.skip_consistency_check = skip_consistency_check

        if skip_consistency_check:
            return

        self.consistency_mirror = type(self)(unique_id=np.array([uuid.UUID(int=0)], dtype=uuid.UUID), skip_consistency_check=True).get_super_dict()
        self.consistency_check()

    # Legacy reference to id_num
    @property
    def id_num(self):
        return self.unique_id

    @id_num.setter
    def id_num(self, new_value):
        self.unique_id = new_value

    # Legacy reference to num
    @property
    def num(self):
        return len(self.unique_id)

    def consistency_check(self):
        """
        Verifies the consistency of object attributes by comparing the lengths of arrays in the superclass to the length of the unique ID list.

        This method checks if the length of the `unique_id` list matches the lengths of the corresponding arrays in the superclass.
        If any inconsistency is found, it raises an exception indicating whether an object ID or attribute is missing.

        Raises:
            Exception: If the lengths of the `unique_id` list and any attribute array do not match, an exception is raised.
                      The error message specifies whether the object ID or attribute is missing and the expected vs found lengths.
        """
        if self.skip_consistency_check:
            return

        id_len = len(self.unique_id)

        for name, attribute in self.get_super_dict().items():
            list_length = len(attribute)

            if list_length != id_len:
                if id_len < list_length:
                    raise RuntimeError(f"Missing object id entries for {name} array in {type(self).__name__}. Expected: {list_length}, Found: {id_len}")
                else:
                    raise RuntimeError(f"Missing attribute entries for {name} array in {type(self).__name__}. Expected: {id_len}, Found: {list_length}")

            if not hasattr(attribute, 'dtype'):
                raise RuntimeError(f"Incorrect attribute type set for {name} array in {type(self).__name__}. Attribute arrays must be of type numpy.ndarray")

            if attribute.dtype != self.consistency_mirror[name].dtype:
                raise RuntimeError(f"Attribute type mismatch for {name} array in {type(self).__name__}. Expected: {self.consistency_mirror[name].dtype}, Found: {attribute.dtype}")

    # Legacy method for at_id_num()
    def at_id_num(self, unique_id: npt.NDArray[uuid.UUID], attribute_name: str):
        return self.get_attribute(attribute_name, unique_id)

    def get_attribute(self, attribute_name: str, unique_id: npt.NDArray[uuid.UUID]) -> npt.NDArray[Any]:
        """
        Retrieves a masked copy of an array of attribute values corresponding to a given attribute name and a selection of unique IDs.

        Args:
            attribute_name (str): The name of the attribute to retrieve.
            unique_id (npt.ArrayLike[uuid.UUID]): A list or array of unique IDs to filter the attribute values.

        Returns:
            npt.NDArray[Any]: An array containing the values of the specified attribute for the given unique IDs.

        Raises:
            AttributeError: If the specified attribute name does not exist in the superclass attribute list.

        Notes:
            - The method uses a selection mask to filter the attribute array based on the provided unique IDs.
            - Assumes that the `unique_id` attribute of the class contains a list of IDs matching those in the superclass.
        """
        # if unique_id is empty, then we can skip this rigmarole and 
        # return an empty array directly
        if unique_id.size == 0:
            # instead of constructing an empty array with no dtype,
            # we make sure to return an empty array of the right dtype
            return self.get_super_dict()[attribute_name][:0]

        super_list = self.get_super_dict()

        if attribute_name not in super_list.keys():
            raise AttributeError(f"{attribute_name} is not an attribute of {type(self).__name__}.")

        # The right side of this condition is a vertical vector, so condition_mat is a matrix where the ids are equal
        condition_mat = self.unique_id == unique_id[:, None]

        # Returns the row and column numbers of where the matrix of conditions is true.
        _, column_indices = np.where(condition_mat)

        # We use the column_indices to make our final selection since it retains the original order of the input ids.
        return super_list[attribute_name][column_indices]

    def remove_all(self, unique_id: npt.NDArray[uuid.UUID]) -> bool:
        """
        Removes all entries from the object's attributes that match the given unique IDs.

        Args:
            unique_id (npt.ArrayLike[uuid.UUID]): A list or array of unique IDs to remove.

        Returns:
            bool: True if any entries were removed; False otherwise.

        Notes:
            - Uses a mask to exclude entries matching the specified `unique_id` values.
            - Updates all attributes in the superclass attribute list to reflect the removed entries.
            - If no entries match the given unique IDs, no changes are made, and the method returns `False`.
        """
        remove_mask = ~np.isin(self.unique_id, unique_id)

        if len(remove_mask) == 0:
            return False

        for attribute_name, attribute_value in self.get_super_dict().items():
            setattr(self, attribute_name, attribute_value[remove_mask])

        self.consistency_check()

        return True

    def keep_only(self, unique_id: npt.NDArray[uuid.UUID]) -> bool:
        """
        Keeps only the entries in the object's attributes that match the given unique IDs.

        Args:
            unique_id (npt.ArrayLike[uuid.UUID]): A list or array of unique IDs to retain.

        Returns:
            bool: True if any entries were retained; False otherwise.

        Notes:
            - Uses a mask to include only entries matching the specified `unique_id` values.
            - Updates all attributes in the superclass attribute list to reflect the retained entries.
            - If no entries match the given unique IDs, no changes are made, and the method returns `False`.
        """
        keep_mask = np.isin(self.unique_id, unique_id)

        if len(keep_mask) == 0:
            return False

        for attribute_name, attribute_value in self.get_super_dict().items():
            setattr(self, attribute_name, attribute_value[keep_mask])

        self.consistency_check()

        return True

    def copy(self):
        new = copy.copy(self)

        for attribute_name, attribute_value in self.get_super_dict().items():
            if isinstance(attribute_value, np.ndarray):
                setattr(new, attribute_name, attribute_value.copy())

        return new

    @abstractmethod
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        return {
            "unique_id": self.unique_id,
            "galaxy_id": self.galaxy_id,
            "mass": self.mass,
            "spin": self.spin,
            "spin_angle": self.spin_angle,
            "orb_a": self.orb_a,
            "orb_inc": self.orb_inc,
            "orb_ecc": self.orb_ecc,
            "orb_ang_mom": self.orb_ang_mom,
            "orb_arg_periapse": self.orb_arg_periapse,
            "migration_velocity": self.migration_velocity,
            "parent_unique_id": self.parent_unique_id,
            "parent_unique_id_2": self.parent_unique_id_2,
            "gen": self.gen,
            "time": self.time
        }

    @abstractmethod
    def add_objects(self, agn_object_array: 'AGNObjectArray'):
        if not isinstance(agn_object_array, AGNObjectArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNObjectArray.")

        self.unique_id = np.concatenate((self.unique_id, agn_object_array.unique_id))
        self.galaxy_id = np.concatenate((self.galaxy_id, agn_object_array.galaxy_id))
        self.gen = np.concatenate((self.gen, agn_object_array.gen))
        self.mass = np.concatenate((self.mass, agn_object_array.mass))
        self.spin = np.concatenate((self.spin, agn_object_array.spin))
        self.spin_angle = np.concatenate((self.spin_angle, agn_object_array.spin_angle))
        self.orb_a = np.concatenate((self.orb_a, agn_object_array.orb_a))
        self.orb_inc = np.concatenate((self.orb_inc, agn_object_array.orb_inc))
        self.orb_ecc = np.concatenate((self.orb_ecc, agn_object_array.orb_ecc))
        self.orb_ang_mom = np.concatenate((self.orb_ang_mom, agn_object_array.orb_ang_mom))
        self.orb_arg_periapse = np.concatenate((self.orb_arg_periapse, agn_object_array.orb_arg_periapse))
        self.migration_velocity = np.concatenate((self.migration_velocity, agn_object_array.migration_velocity))
        self.parent_unique_id = np.concatenate((self.parent_unique_id, agn_object_array.parent_unique_id))
        self.parent_unique_id_2 = np.concatenate((self.parent_unique_id_2, agn_object_array.parent_unique_id_2))
        self.time = np.concatenate((self.time, agn_object_array.time))

    def __len__(self):
        return len(self.unique_id)


class AGNBlackHoleArray(AGNObjectArray):
    """
    AGNBlackHoleArray is an agn object array for tracking single back holes.

    Attributes:
        gw_freq (npt.NDArray[np.float64]): Array of gw frequencies for black holes around the SMBH.
        gw_strain (npt.NDArray[np.float64]): Array of gw strain for black holes around the SMBH.
    """
    def __init__(self,
                 progenitor_unique_id: npt.NDArray[uuid.UUID] = np.array([], dtype=uuid.UUID),
                 gw_freq: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 gw_strain: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 gw_char_strain: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 **kwargs):


        self.progenitor_unique_id =  np.full(len(kwargs.get("unique_id")), uuid.UUID(int=0), dtype=uuid.UUID) if len(progenitor_unique_id) == 0 else progenitor_unique_id

        self.gw_freq: npt.NDArray[np.float64] = gw_freq if len(gw_freq) > 0 else np.full(len(kwargs.get("unique_id")), -1., dtype=np.float64)
        self.gw_strain: npt.NDArray[np.float64] = gw_strain if len(gw_strain) > 0 else np.full(len(kwargs.get("unique_id")), -1., dtype=np.float64)
        self.gw_char_strain: npt.NDArray[np.float64] = gw_char_strain if len(gw_char_strain) > 0 else np.full(len(kwargs.get("unique_id")), -1., dtype=np.float64)

        # Call init last so consistency check passes.
        super().__init__(**kwargs)

    @override
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        super_list = super().get_super_dict()

        super_list["progenitor_unique_id"] = self.progenitor_unique_id
        super_list["gw_freq"] = self.gw_freq
        super_list["gw_strain"] = self.gw_strain
        super_list["gw_char_strain"] = self.gw_char_strain

        return super_list

    @override
    def add_objects(self, agn_object_array: 'AGNBlackHoleArray'):
        super().add_objects(agn_object_array)

        if not isinstance(agn_object_array, AGNBlackHoleArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNBlackHoleArray.")

        self.progenitor_unique_id = np.concatenate((self.progenitor_unique_id, agn_object_array.progenitor_unique_id))
        self.gw_freq = np.concatenate((self.gw_freq, agn_object_array.gw_freq))
        self.gw_strain = np.concatenate((self.gw_strain, agn_object_array.gw_strain))
        self.gw_char_strain = np.concatenate((self.gw_char_strain, agn_object_array.gw_char_strain))


class AGNBinaryBlackHoleArray(AGNBlackHoleArray):
    """
    AGNBinaryBlackHoleArray is an agn object array for tracking binary back holes.

    Attributes:
        mass_2 (npt.NDArray[np.float64]): Array of masses for the secondary component.
        spin_2 (npt.NDArray[np.float64]): Array of spin magnitudes for the secondary component.
        spin_angle (npt.NDArray[np.float64]): Array of spin angles for the secondary component.
        orb_a_2 (npt.NDArray[np.float64]): Array of orbital semi-major axes for the secondary component.
        gen_2 (npt.NDArray[np.int64]): Array of generation numbers for the secondary component.
        bin_sep (npt.NDArray[np.float64]): Array of binary separations.
        bin_ecc (npt.NDArray[np.float64]): Array of binary eccentricities.
        bin_orb_a (npt.NDArray[np.float64]): Array of orbital semi-major axes.
        bin_orb_ang_mom (npt.NDArray[np.float64]): Array of binary orbital semi-major axes.
        bin_orb_inc (npt.NDArray[np.float64]): Array of binary orbital inclinations.
        bin_orb_ecc (npt.NDArray[np.float64]): Array of binary orbital eccentricities.
        time_to_merger_gw (npt.NDArray[np.float64]): Array of times until merger for the binary.
        flag_merging (npt.NDArray[np.int64]): Array of merging flags for the binary (2=merging).
        time_merged (npt.NDArray[np.int64]): Array of merger times for the binary.
    """
    def __init__(self,
                 mass_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin_angle_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 orb_a_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 gen_2: npt.NDArray[np.int64] = np.array([], dtype=np.int64),

                 bin_sep: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 bin_ecc: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 bin_orb_a: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 bin_orb_ang_mom: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 bin_orb_inc: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 bin_orb_ecc: npt.NDArray[np.float64] = np.array([], dtype=np.float64),

                 time_to_merger_gw: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 flag_merging: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 time_merged: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 **kwargs
                 ):

        self.mass_2 = mass_2
        self.orb_a_2 = orb_a_2
        self.spin_2 = spin_2
        self.spin_angle_2 = spin_angle_2
        self.gen_2 = gen_2

        self.bin_sep = bin_sep
        self.bin_orb_a = bin_orb_a
        self.bin_ecc = bin_ecc
        self.bin_orb_ang_mom = bin_orb_ang_mom
        self.bin_orb_inc = bin_orb_inc
        self.bin_orb_ecc = bin_orb_ecc

        self.time_to_merger_gw = time_to_merger_gw
        self.flag_merging = flag_merging
        self.time_merged = time_merged


        unused_arguments = {}

        if "orb_inc" not in kwargs:
            unused_arguments["orb_inc"] = np.full(len(kwargs.get("unique_id")), 0., dtype=np.float64)
        if "orb_ecc" not in kwargs:
            unused_arguments["orb_ecc"] = np.full(len(kwargs.get("unique_id")), 0., dtype=np.float64)
        if "orb_ang_mom" not in kwargs:
            unused_arguments["orb_ang_mom"] = np.full(len(kwargs.get("unique_id")), 0., dtype=np.float64)
        if "orb_arg_periapse" not in kwargs:
            unused_arguments["orb_arg_periapse"] = np.full(len(kwargs.get("unique_id")), 0., dtype=np.float64)


        # Since we use the parent class variables for the primary component, we need to call the super init last so our consistency check passes.
        super().__init__(
            **unused_arguments,
            **kwargs
        )

    @property
    def mass_total(self):
        return self.mass_1 + self.mass_2

    @override
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        super_list = super().get_super_dict()

        # Redundancy for legacy purposes
        # super_list["mass_1"] = self.mass_1
        # super_list["orb_a_1"] = self.orb_a_1
        # super_list["spin_1"] = self.spin_1
        # super_list["spin_angle_1"] = self.spin_angle_1
        # super_list["gen_1"] = self.gen_1

        super_list["mass_2"] = self.mass_2
        super_list["orb_a_2"] = self.orb_a_2
        super_list["spin_2"] = self.spin_2
        super_list["spin_angle_2"] = self.spin_angle_2
        super_list["gen_2"] = self.gen_2

        super_list["bin_sep"] = self.bin_sep
        super_list["bin_ecc"] = self.bin_ecc
        super_list["bin_orb_a"] = self.bin_orb_a
        super_list["bin_orb_ang_mom"] = self.bin_orb_ang_mom
        super_list["bin_orb_inc"] = self.bin_orb_inc
        super_list["bin_orb_ecc"] = self.bin_orb_ecc

        super_list["time_to_merger_gw"] = self.time_to_merger_gw
        super_list["flag_merging"] = self.flag_merging
        super_list["time_merged"] = self.time_merged

        return super_list

    @override
    def add_objects(self, agn_object_array: 'AGNBinaryBlackHoleArray'):
        super().add_objects(agn_object_array)

        if not isinstance(agn_object_array, AGNBinaryBlackHoleArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNBinaryBlackHoleArray.")

        self.mass_2 = np.concatenate((self.mass_2, agn_object_array.mass_2))
        self.orb_a_2 = np.concatenate((self.orb_a_2, agn_object_array.orb_a_2))
        self.spin_2 = np.concatenate((self.spin_2, agn_object_array.spin_2))
        self.spin_angle_2 = np.concatenate((self.spin_angle_2, agn_object_array.spin_angle_2))
        self.gen_2 = np.concatenate((self.gen_2, agn_object_array.gen_2))

        self.bin_sep = np.concatenate((self.bin_sep, agn_object_array.bin_sep))
        self.bin_orb_a = np.concatenate((self.bin_orb_a, agn_object_array.bin_orb_a))
        self.bin_ecc = np.concatenate((self.bin_ecc, agn_object_array.bin_ecc))
        self.bin_orb_ang_mom = np.concatenate((self.bin_orb_ang_mom, agn_object_array.bin_orb_ang_mom))
        self.bin_orb_inc = np.concatenate((self.bin_orb_inc, agn_object_array.bin_orb_inc))
        self.bin_orb_ecc = np.concatenate((self.bin_orb_ecc, agn_object_array.bin_orb_ecc))

        self.time_to_merger_gw = np.concatenate((self.time_to_merger_gw, agn_object_array.time_to_merger_gw))
        self.flag_merging = np.concatenate((self.flag_merging, agn_object_array.flag_merging))
        self.time_merged = np.concatenate((self.time_merged, agn_object_array.time_merged))


class AGNMergedBlackHoleArray(AGNBinaryBlackHoleArray):
    def __init__(self,
                 unique_id_final: npt.NDArray[uuid.UUID] = np.array([], dtype=uuid.UUID),
                 mass_final: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin_final: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin_angle_final: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 gen_final: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 chi_eff: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 chi_p: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 v_kick: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 lum_shock: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 lum_jet: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 mass_1_20hz: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 mass_2_20hz: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin_1_20hz: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin_2_20hz: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 **kwargs):

        self.unique_id_final = unique_id_final
        self.mass_final = mass_final
        self.spin_final = spin_final
        self.spin_angle_final = spin_angle_final
        self.gen_final = gen_final
        self.chi_eff = chi_eff
        self.chi_p = chi_p
        self.v_kick = v_kick
        self.lum_shock = lum_shock
        self.lum_jet = lum_jet
        self.mass_1_20hz = mass_1_20hz
        self.mass_2_20hz = mass_2_20hz
        self.spin_1_20hz = spin_1_20hz
        self.spin_2_20hz = spin_2_20hz

        super().__init__(**kwargs)

    @override
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        super_list = super().get_super_dict()

        super_list["unique_id_final"] = self.unique_id_final
        super_list["mass_final"] = self.mass_final
        super_list["spin_final"] = self.spin_final
        super_list["spin_angle_final"] = self.spin_angle_final
        super_list["gen_final"] = self.gen_final
        super_list["chi_eff"] = self.chi_eff
        super_list["chi_p"] = self.chi_p
        super_list["v_kick"] = self.v_kick
        super_list["lum_shock"] = self.lum_shock
        super_list["lum_jet"] = self.lum_jet
        super_list["mass_1_20hz"] = self.mass_1_20hz
        super_list["mass_2_20hz"] = self.mass_2_20hz
        super_list["spin_1_20hz"] = self.spin_1_20hz
        super_list["spin_2_20hz"] = self.spin_2_20hz

        return super_list

    @override
    def add_objects(self, agn_object_array: 'AGNMergedBlackHoleArray'):
        super().add_objects(agn_object_array)

        if not isinstance(agn_object_array, AGNMergedBlackHoleArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNMergedBlackHoleArray.")

        self.unique_id_final = np.concatenate((self.unique_id_final, agn_object_array.unique_id_final))
        self.mass_final = np.concatenate((self.mass_final, agn_object_array.mass_final))
        self.spin_final = np.concatenate((self.spin_final, agn_object_array.spin_final))
        self.spin_angle_final = np.concatenate((self.spin_angle_final, agn_object_array.spin_angle_final))
        self.gen_final = np.concatenate((self.gen_final, agn_object_array.gen_final))
        self.chi_eff = np.concatenate((self.chi_eff, agn_object_array.chi_eff))
        self.chi_p = np.concatenate((self.chi_p, agn_object_array.chi_p))
        self.v_kick = np.concatenate((self.v_kick, agn_object_array.v_kick))
        self.lum_shock = np.concatenate((self.lum_shock, agn_object_array.lum_shock))
        self.lum_jet = np.concatenate((self.lum_jet, agn_object_array.lum_jet))
        self.mass_1_20hz = np.concatenate((self.mass_1_20hz, agn_object_array.mass_1_20hz))
        self.mass_2_20hz = np.concatenate((self.mass_2_20hz, agn_object_array.mass_2_20hz))
        self.spin_1_20hz = np.concatenate((self.spin_1_20hz, agn_object_array.spin_1_20hz))
        self.spin_2_20hz = np.concatenate((self.spin_2_20hz, agn_object_array.spin_2_20hz))


class AGNStarArray(AGNObjectArray):
    def __init__(self,
                 star_x: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 star_y: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 star_z: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 log_radius: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 log_teff: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 log_luminosity: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 **kwargs):

        self.star_x = star_x
        self.star_y = star_y
        self.star_z = star_z
        self.log_radius = log_radius
        self.log_teff = log_teff
        self.log_luminosity = log_luminosity

        # Call init last so consistency check passes.
        super().__init__(**kwargs)

    @override
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        super_list = super().get_super_dict()

        super_list["star_x"] = self.star_x
        super_list["star_y"] = self.star_y
        super_list["star_z"] = self.star_z
        super_list["log_radius"] = self.log_radius
        super_list["log_teff"] = self.log_teff
        super_list["log_luminosity"] = self.log_luminosity

        return super_list

    @override
    def add_objects(self, agn_object_array: 'AGNStarArray'):
        super().add_objects(agn_object_array)

        if not isinstance(agn_object_array, AGNStarArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNStarArray.")

        self.star_x = np.concatenate((self.star_x, agn_object_array.star_x))
        self.star_y = np.concatenate((self.star_y, agn_object_array.star_y))
        self.star_z = np.concatenate((self.star_z, agn_object_array.star_z))
        self.log_radius = np.concatenate((self.log_radius, agn_object_array.log_radius))
        self.log_teff = np.concatenate((self.log_teff, agn_object_array.log_teff))
        self.log_luminosity = np.concatenate((self.log_luminosity, agn_object_array.log_luminosity))


class AGNBinaryStarArray(AGNStarArray):
    def __init__(self,
                 mass_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 star_x_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 star_y_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 star_z_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 spin_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 gen_2: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 spin_angle_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 log_radius_2: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 bin_ecc: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 bin_orb_a: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 **kwargs):

        self.mass_2 = mass_2
        self.star_x_2 = star_x_2
        self.star_y_2 = star_y_2
        self.star_z_2 = star_z_2,
        self.spin_2 = spin_2
        self.gen_2 = gen_2
        self.spin_angle_2 = spin_angle_2
        self.log_radius_2 = log_radius_2
        self.bin_ecc = bin_ecc
        self.bin_orb_a = bin_orb_a

        # Call init last so consistency check passes.
        super().__init__(**kwargs)

    @override
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        super_list = super().get_super_dict()

        super_list["mass_2"] = self.mass_2
        super_list["star_x_2"] = self.star_x_2
        super_list["star_y_2"] = self.star_y_2
        super_list["star_z_2"] = self.star_z_2
        super_list["spin_2"] = self.spin_2
        super_list["gen_2"] = self.gen_2
        super_list["spin_angle_2"] = self.spin_angle_2
        super_list["log_radius_2"] = self.log_radius_2

        return super_list

    @override
    def add_objects(self, agn_object_array: 'AGNBinaryStarArray'):
        super().add_objects(agn_object_array)

        if not isinstance(agn_object_array, AGNBinaryStarArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNBinaryStarArray.")

        self.mass_2 = np.concatenate((self.mass_2, agn_object_array.mass_2))
        self.star_x_2 = np.concatenate((self.star_x_2, agn_object_array.star_x_2))
        self.star_y_2 = np.concatenate((self.star_y_2, agn_object_array.star_y_2))
        self.star_z_2 = np.concatenate((self.star_z_2, agn_object_array.star_z_2))
        self.spin_2 = np.concatenate((self.spin_2, agn_object_array.spin_2))
        self.gen_2 = np.concatenate((self.gen_2, agn_object_array.gen_2))
        self.spin_angle_2 = np.concatenate((self.spin_angle_2, agn_object_array.spin_angle_2))
        self.log_radius = np.concatenate((self.log_radius, agn_object_array.log_radius))


class AGNMergedBinaryStarArray(AGNBinaryStarArray):
    def __init__(self,
                 gen_final: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 mass_final: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 time_merged: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 **kwargs):

        self.gen_final = gen_final
        self.mass_final = mass_final
        self.time_merged = time_merged

        # Call init last so consistency check passes.
        super().__init__(**kwargs)

    @override
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        super_list = super().get_super_dict()

        super_list["gen_final"] = self.gen_final
        super_list["mass_final"] = self.mass_final
        super_list["time_merged"] = self.time_merged

        return super_list

    @override
    def add_objects(self, agn_object_array: 'AGNMergedBinaryStarArray'):
        super().add_objects(agn_object_array)

        if not isinstance(agn_object_array, AGNMergedBinaryStarArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNMergedBinaryStarArray.")

        self.gen_final = np.concatenate((self.gen_final, agn_object_array.gen_final))
        self.mass_final = np.concatenate((self.mass_final, agn_object_array.mass_final))
        self.time_merged = np.concatenate((self.time_merged, agn_object_array.time_merged))


class AGNDisruptedStarArray(AGNStarArray):
    def __init__(self,
                 bh_orb_a: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 bh_mass: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 bh_gen: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 bh_orb_inc: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 bh_orb_ecc: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 time_disrupted: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 **kwargs):

        self.bh_orb_a = bh_orb_a
        self.bh_mass = bh_mass
        self.bh_gen = bh_gen
        self.bh_orb_inc = bh_orb_inc
        self.bh_orb_ecc = bh_orb_ecc
        self.time_disrupted = time_disrupted

        super().__init__(**kwargs)

    @override
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        super_list = super().get_super_dict()

        super_list["bh_orb_a"] = self.bh_orb_a
        super_list["bh_mass"] = self.bh_mass
        super_list["bh_gen"] = self.bh_gen
        super_list["bh_orb_inc"] = self.bh_orb_inc
        super_list["bh_orb_ecc"] = self.bh_orb_ecc
        super_list["time_disrupted"] = self.time_disrupted

        return super_list

    @override
    def add_objects(self, agn_object_array: 'AGNDisruptedStarArray'):
        super().add_objects(agn_object_array)

        if not isinstance(agn_object_array, AGNDisruptedStarArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNDisruptedStarArray.")

        self.bh_orb_a = np.concatenate((self.bh_orb_a, agn_object_array.bh_orb_a))
        self.bh_mass = np.concatenate((self.bh_mass, agn_object_array.bh_mass))
        self.bh_gen = np.concatenate((self.bh_gen, agn_object_array.bh_gen))
        self.bh_orb_inc = np.concatenate((self.bh_orb_inc, agn_object_array.bh_orb_inc))
        self.bh_orb_ecc = np.concatenate((self.bh_orb_ecc, agn_object_array.bh_orb_ecc))
        self.time_disrupted = np.concatenate((self.time_disrupted, agn_object_array.time_disrupted))


class AGNImmortalStarArray(AGNStarArray):
    def __init__(self,
                 mass_initial: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 orb_a_initial: npt.NDArray[np.float64] = np.array([], dtype=np.float64),
                 source: npt.NDArray[np.int64] = np.array([], dtype=np.int64),
                 **kwargs):

        self.mass_initial = mass_initial
        self.orb_a_initial = orb_a_initial
        self.source = source

        # Call init last so consistency check passes.
        super().__init__(**kwargs)

    @override
    def get_super_dict(self) -> dict[str, npt.NDArray[Any]]:
        super_list = super().get_super_dict()

        super_list["mass_initial"] = self.mass_initial
        super_list["orb_a_initial"] = self.orb_a_initial
        super_list["source"] = self.source

        return super_list

    @override
    def add_objects(self, agn_object_array: 'AGNImmortalStarArray'):
        super().add_objects(agn_object_array)

        if not isinstance(agn_object_array, AGNImmortalStarArray):
            raise Exception(f"Type Error: Unable to add {type(agn_object_array)} objects to AGNImmortalStarArray.")

        self.mass_initial = np.concatenate((self.mass_initial, agn_object_array.mass_initial))
        self.orb_a_initial = np.concatenate((self.orb_a_initial, agn_object_array.orb_a_initial))
        self.source = np.concatenate((self.source, agn_object_array.source))


class FilingCabinet:
    def __init__(self):
        self.agn_objects: dict[str, AGNObjectArray] = dict()
        self.everything_else: dict[str, Any] = dict()
        self.ignore_check: list[str] = list()
        self.ignore_time: list[str] = list()


    def list_occurrence(self, unique_id: uuid.UUID) -> list[str]:
        occurrence: list[str] = list()

        for key, arr in self.agn_objects.items():
            if key in self.ignore_check:
                continue

            for entry in arr.unique_id:
                if unique_id == entry:
                    occurrence.append(key)

        return occurrence


    def consistency_check(self):
        arrs = [(k, a.unique_id) for k, a in self.agn_objects.items() if k not in self.ignore_check]

        total = 0
        merged = set()

        for _, arr in arrs:
            total += len(arr)
            merged.update(arr)

        if len(merged) == total:
            # early return, no duplicates
            return

        # a duplicate, let's look for it
        seen: dict[uuid.UUID, str] = {}

        for key, arr in arrs:
            ids = set(arr)

            if len(ids) != len(arr):
                counts = Counter(arr)
                dupes = [uid for uid, n in counts.items() if n > 1]
                raise RuntimeError(
                    f"A duplicate entry has been found in the filing cabinet. {dupes} appears more than once in: {key}")

            for uid in ids:
                if uid in seen:
                    raise RuntimeError(
                        f"A duplicate entry has been found in the filing cabinet. {uid} Found in: {self.list_occurrence(uid)}")
                seen[uid] = key


    def update_time(self, new_time: float):
        for key, value in self.agn_objects.items():
            if key in self.ignore_time:
                continue

            value.time = np.full(len(value.unique_id), new_time, dtype=np.float64)


    def ignore_consistency_check(self, name: str):
        if name in self.ignore_check:
            return

        self.ignore_check.append(name)

    def unignore_consistency_check(self, name: str):
        if name in self.ignore_check:
            self.ignore_check.remove(name)


    def ignore_time_update(self, name: str):
        if name in self.ignore_time:
            return

        self.ignore_time.append(name)


    def unignore_time_update(self, name: str):
        if name in self.ignore_time:
            self.ignore_time.remove(name)


    def create_or_append_array(self, name: str, agn_object_array: AGNObjectArray):
        if len(agn_object_array) == 0:
            return

        if not isinstance(agn_object_array, AGNObjectArray):
            raise TypeError(f"The filing cabinet does not except type of f{type(agn_object_array).__name__}")

        if name in self.agn_objects.keys():
            self.agn_objects[name].add_objects(agn_object_array)
        else:
            self.set_array(name, agn_object_array)


    def set_array(self, name: str, agn_object_array: AGNObjectArray):
        if not isinstance(agn_object_array, AGNObjectArray):
            raise TypeError(f"The filing cabinet does not except type of f{type(agn_object_array).__name__}")

        self.agn_objects[name] = agn_object_array


    T = TypeVar("T", bound=AGNObjectArray)
    def get_array(self, name: str, agn_object_array_class: Type[T] = AGNObjectArray, create_empty_if_missing=False) -> T:
        if create_empty_if_missing and name not in self.agn_objects.keys():
            empty_agn_object = agn_object_array_class()
            self.set_array(name, empty_agn_object)

        if name not in self.agn_objects.keys():
            raise AttributeError(f"{name} does not exist in the filing cabinet.")

        attribute_array = self.agn_objects[name]

        if not isinstance(attribute_array, agn_object_array_class):
            raise TypeError(f"{name} is not an instance of {agn_object_array_class}")

        return attribute_array


    U = TypeVar("U")
    def get_value(self, name: str, default_value: U = None) -> U:
        if default_value is not None:
            self.set_value(name, default_value)

        if name not in self.everything_else.keys():
            raise AttributeError(f"{name} does not exist in the filing cabinet.")

        value = self.everything_else[name]

        return value


    def set_value(self, name: str, value: Any):
        self.everything_else[name] = value


    def __contains__(self, item):
        return item in self.agn_objects.keys() or item in self.everything_else.keys()


    def __len__(self):
        return len(self.agn_objects) + len(self.everything_else)

    @staticmethod
    def from_dicts(
            settings,
            agn_object_dict: dict,
            everything_else_dict: dict,
        ):
        """Instantiate a new FilingCabinet object from dictionaries

        Parameters
        ----------
        settings : SettingsManager object
            The settings where 'bh_array_name' and the like are stored
        agn_object_dict : dict
            A dictionary containing the data to be included
        everything_else_dict : dict
            A dictionary containing things to be added to the everything_else
            attribute of the FilingCabinet object

        Returns
        -------
        FilingCabinet object
            A filled filing cabinet
        """
        from mcfacts.inputs.settings_manager import SettingsManager
        # Check inputs
        if not isinstance(settings, SettingsManager):
            raise TypeError(
                "Settings must be type SettingsManager "
                f"(is type {type(settings)})"
            )
        # Initialize output
        out = FilingCabinet()
        ### Handle AGNObjectArrays ###
        # Loop agn_object_dict
        for item, arr in agn_object_dict.items():
            # Case 0: EZ
            if isinstance(arr, AGNObjectArray):
                out.set_array(item, arr)
            # Case 1: We have to be smart
            elif isinstance(arr, dict):
                # Initialize match
                match = None
                for _skey, _svalue in settings.settings_finals.items():
                    if (item == _svalue) and ("_array_name" in _skey):
                        match = _skey
                        break
                if match is None:
                    if item == "blackholes_lvk":
                        match = "bbh_gw_array_name"
                    else:
                        raise ValueError(
                            f"Cannot identify AGNObjectArray type: {item}"
                        )
                ## Know a priori what kind of array each of these is ##
                match_class = None
                if match in [
                    "bh_array_name",
                    "bh_inner_disk_array_name",
                    "bh_inner_gw_array_name",
                    "bh_prograde_array_name",
                    "bh_retrograde_array_name",
                    "bh_ejected_array_name",
                    "emri_array_name",
                    # added for pericenter checks. Note that the binary tables have to be put under the AGNBinaryBlackHoleArray group.
                    "bh_fell_in_pro_array_name",
                    "bh_fell_in_retro_array_name",
                    "bh_hyperbolic_pro_array_name",
                    "bh_hyperbolic_retro_array_name",                    
                ]:
                    match_class = AGNBlackHoleArray
                elif match in [
                    "bbh_array_name",
                    "bbh_gw_array_name",
                    "bbh_inter_array_name",
                    "bbh_fell_in_bin_array_name", 
                    "bbh_hyperbolic_bin_array_name",
                ]:
                    match_class = AGNBinaryBlackHoleArray
                elif match in [
                    "bbh_merged_array_name",

                ]:
                    match_class = AGNMergedBlackHoleArray
                elif match in [
                    "star_array_name",
                    "stars_prograde_array_name",
                    "stars_retrograde_array_name",
                    "stars_merged_array_name",
                ]:
                    match_class = AGNStarArray
                # Placeholders
                elif match in []:
                    match_class = AGNBinaryStarArray
                elif match in []:
                    match_class = AGNMergedBinaryStarArray
                elif match in []:
                    match_class = AGNDisruptedStarArray
                elif match in []:
                    match_class = AGNImmortalStarArray
                else:
                    match_class = AGNObjectArray
                # Common sense check
                if match_class is None:
                    raise RuntimeError(f"Faulty logic")
                ## Instantiate object ##
                obj = match_class(**arr)
                out.set_array(item, obj)

            else:
                raise TypeError(
                    f"agn_object_dict[item] has type {type(arr)}. "
                    f"Should be AGNObjectArray or dict."
                )

        ### Handle everything else ###
        for item, value in everything_else_dict.items():
            out.set_value(item, value)

        return out
