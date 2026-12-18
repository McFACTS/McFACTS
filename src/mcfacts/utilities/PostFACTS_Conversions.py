"""Two functions from PostFACTS: a function that converts HDF5 outputs to parquet files that can then be read in with parquet, and a function that allows you to read in parquet tables to a pandas DataFrame (after which you can save them however you like.)"""

import pandas as pd
import numpy as np
import glob
import copy
import time
import pdb

import pyarrow.parquet as parqt
import uuid

from xdata import Database
import h5py
import os
import shutil

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
reds = mpl.colormaps['Reds']
halfreds = reds(np.linspace(0.5, 1, 128))

import builtins

import mcfacts.vis.LISA as li
lisa = li.LISA()

def updateandreturndict(ogdict, updatewith, changeoriginal = True):
    """A really, really simple function that basically runs dict.update() without returning None, but rather the updated dictionary. made this to make custom kwarg variables dictionaries for nested functions less annoying, ages ago, and now i use it a lot. might be a better alternative out there?
    Args:
        ogdict - dict to update
        updatewith - dict to update ogdict with
        changeoriginal = True - change the original dictionary bool (set False to return a copy)
    Runs:
        ogdict.update(updatewith)
        return(ogdict)
    """
    if changeoriginal == False:
        ogdict = copy.deepcopy(ogdict)
    ogdict.update(updatewith)
    return(ogdict)
def add_lisa_curve(inp_freqs, logscale = False):
    """Calculate LISA sensitivity curve."""
    if logscale:
        return(
            np.sqrt(10.0**inp_freqs * lisa.Sn(10.0**inp_freqs))
        )
    return(np.sqrt(inp_freqs*lisa.Sn(inp_freqs)))

def printif(thingtoprint, printit = True):
    """A simple space saving fn - conditional print that only prints the first argument given if the second argument == True.
       I use this for debug messages and as an easy way to set verbosity in long functions!
       Args:
           thingtoprint - the object to actually print
           printit = True - if True, print thingtoprint, if False, don't print it. Default True so it doesn't throw an error when nothing is given as the second argument."""
    if printit:
        print(thingtoprint)

# for reading in settings from the settings.txt files mcfacts generates - added may 8 2026
def read_settings_to_dict(inpsettingsfile, delimiter = '\\s+'):
    """ Read in settings from the input file and - assuming it's set up as usual McFACTS settings.txt files that appear in runfolders are with restructure, ie three columns \\s+ delimitered and with cols 'key', 'value', 'type' - turns that into a dictionary."""
    ttab = pd.read_csv(inpsettingsfile, delimiter = delimiter)
    # the return was originally the below line (pre 10/01/2026) but then to account for new main-dev setup of settings.txt I have adjusted it to handle when there's a NoneType in the table read from the settings file (which happens because some of the "rows" in the table as pandas reads it are basically sub-headers for the different subcategories of settings.)
    #return({rw['key']:getattr(builtins, rw['type'])(rw['value']) for ind, rw in ttab.iterrows()})
    td = {rw['key']:getattr(builtins, rw['type'])(rw['value']) for ind, rw in ttab.iterrows() 
 if rw['type'] != 'NoneType'} # note, this won't work for bools, so we need the below line to account for that. 
    td.update({rw['key']:{'False':False, 'True':True}[(rw['value'])] for ind, rw in ttab.iterrows() 
 if rw['type'] == 'bool'}) 
    return(td)
        
def convert_HDF5_to_parquet(run_basedir, modelname = 'model.hdf5', settingsname = 'settings.txt',
                            outdir_suffix = f'_HDF5_PQed',
    add_extra_cols = True, bonusprints = False,
    posstables = ['blackholes_binary', 'blackholes_binary_gw', 'blackholes_emri', 'blackholes_inner_disk',
                  'blackholes_inner_gw_only', 'blackholes_merged', 'blackholes_prograde', 'blackholes_retrograde',
                  'blackholes_unsort', 'lower_disk_function_bound', 'stars_unsort', 
                  'blackholes_fell_in_pro', 'blackholes_fell_in_bin', 'blackholes_fell_in_retro', 
                  'blackholes_hyperbolic_pro', 'blackholes_hyperbolic_bin', 'blackholes_hyperbolic_retro', ]
):
    """
    Converts HDF5 files to PostFACTS-friendly parquet files. As of 12/15/2026 model outputs MUST be in hdf5 format and settings in .txt format. So, run mcfacts with the following optional settings:

    
    Args:
        run_basedir - where McFACTS outputs are stored
        modelname = 'model.hdf5' - name of McFACTS model output
        settingsname = 'settings.txt' - name of McFACTS settings file
        outdir_suffix = '_HDF5_PQed' - suffix that will be added onto run_basedir to make the name of the folder parquet files will save to.
        add_extra_cols = True - whether or not to add certain extra columns to generated table that are useful for post-facto analysis, such as timestep, original table key type (e.g. 'blackholes_binary', 'blackholes_merged'), and the original path to table from which a row is taken.
        bonusprints = False - whether to print debugging messages. 
        posstables = ['blackholes_binary', 'blackholes_binary_gw', 'blackholes_emri', 'blackholes_inner_disk',
                  'blackholes_inner_gw_only', 'blackholes_merged', 'blackholes_prograde', 'blackholes_retrograde',
                  'blackholes_unsort', 'lower_disk_function_bound', 'stars_unsort', 
                  'blackholes_fell_in_pro', 'blackholes_fell_in_bin', 'blackholes_fell_in_retro', 
                  'blackholes_hyperbolic_pro', 'blackholes_hyperbolic_bin', 'blackholes_hyperbolic_retro'] - possible arrays that exist in the filing cabinet to search for when attempting to make parquet tables. Not all necessarily exist for a given run.
    """
    
    printif('making the tables', bonusprints)
    if run_basedir[-1]!='/':
        run_basedir+='/'
    basedir = run_basedir+modelname
    settingsdir = run_basedir+settingsname
    outdir_name = run_basedir[:-1]+outdir_suffix
    if outdir_name[-1] != '/':
        outdir_name+='/'
    printif(f"I plan to save to {outdir_name}", bonusprints)
    cell_db = Database(basedir)
    cell_tempf = h5py.File(basedir, 'r')
    bytes_version_tabdict_s00_to_s01 = { gal:{'s00_to_s01_'+ky:[] for ky in posstables if 'blackholes' in ky} for gal in cell_tempf['runs'].keys() }
    bytes_version_tabdict_s01_to_s02 = { gal:{'s01_to_s02_'+ky:[] for ky in posstables if 'blackholes' in ky} for gal in cell_tempf['runs'].keys() }
    # 0 to 1
    printif("S00 to S01", bonusprints)
    for gal in bytes_version_tabdict_s00_to_s01:
        #pdb.set_trace()
        printif(f"on {gal}", bonusprints)
        #for tsky in [tsname for tsname in cell_tempf['runs'][gal].keys() if 's01_to_s02' in tsname]:
        for tsky in [tsname for tsname in cell_tempf['runs'][gal].keys() if 's00_to_s01' in tsname]:
            #pdb.set_trace()
            ts = tsky.split('_t')[-1]
            for dfky in [dfname for dfname in posstables if 'blackholes' in dfname]:
                #pdb.set_trace()
                if dfky in cell_tempf['runs'][gal][tsky].keys():
                    tempdf = pd.DataFrame(cell_db.dset_value(f'/runs/{gal}/{tsky}/{dfky}/compound'))
                    if add_extra_cols:
                        tempdf.insert(len(tempdf.keys()), 'timestep', np.full(len(tempdf), int(ts)))
                        tempdf.insert(len(tempdf.keys()), 'og_key_type', np.full(len(tempdf), dfky))
                        tempdf.insert(len(tempdf.keys()), 'og_path', np.full(len(tempdf), f'/runs/{gal}/{tsky}/{dfky}/compound'))
                    bytes_version_tabdict_s00_to_s01[gal]['s00_to_s01_'+dfky].append(tempdf)
    # 1 to 2
    printif("S01 to S02", bonusprints)
    for gal in bytes_version_tabdict_s01_to_s02:
        #pdb.set_trace()
        printif(f"on {gal}", bonusprints)
        #for tsky in [tsname for tsname in cell_tempf['runs'][gal].keys() if 's01_to_s02' in tsname]:
        for tsky in [tsname for tsname in cell_tempf['runs'][gal].keys() if 's01_to_s02' in tsname]:
            #pdb.set_trace()
            ts = tsky.split('_t')[-1]
            for dfky in [dfname for dfname in posstables if 'blackholes' in dfname]:
                #pdb.set_trace()
                if dfky in cell_tempf['runs'][gal][tsky].keys():
                    tempdf = pd.DataFrame(cell_db.dset_value(f'/runs/{gal}/{tsky}/{dfky}/compound'))
                    if add_extra_cols:
                        tempdf.insert(len(tempdf.keys()), 'timestep', np.full(len(tempdf), int(ts)))
                        tempdf.insert(len(tempdf.keys()), 'og_key_type', np.full(len(tempdf), dfky))
                        tempdf.insert(len(tempdf.keys()), 'og_path', np.full(len(tempdf), f'/runs/{gal}/{tsky}/{dfky}/compound'))
                    bytes_version_tabdict_s01_to_s02[gal]['s01_to_s02_'+dfky].append(tempdf)

    # make parquet and move over the settings
    printif("On parquet conversion", bonusprints)
    if glob.glob(outdir_name) == []:
        os.makedirs(outdir_name)
    shutil.copy(settingsdir, outdir_name)
    for bytes_version_tabdict in [bytes_version_tabdict_s00_to_s01, bytes_version_tabdict_s01_to_s02]:
        for gal in bytes_version_tabdict:
            try:
                # added 10 20 2026 - sort by timestep, elsewise it's in a weird order
                temp_galtabs_df = { ky:pd.concat(bytes_version_tabdict[gal][ky]).sort_values('timestep') for ky
                               in bytes_version_tabdict[gal] if len(bytes_version_tabdict[gal][ky]) > 0}
                if glob.glob(f'{outdir_name+gal}') == []:
                    printif(f'Making directory for gal {gal}', bonusprints)
                    os.makedirs(f'{outdir_name+gal}')
                for tab in temp_galtabs_df:
                    temp_galtabs_df[tab].to_parquet(f'{outdir_name+gal}/{tab}.parquet')
            except Exception as e:
                print("Hit some exception", e, "entering python debugger")
                pdb.set_trace()
def add_dashes_back_to_uuid(inpstr):
    """Add dashes back to the input uuid, assuming it has the same default uuid structure as those in mcfacts main-dev ids as of 09 08 2026.
    ie - 
    return('-'.join([inpstr[:8], inpstr[8:12], 
                   inpstr[12:16], inpstr[16:20], inpstr[20:]]))
    """
    return('-'.join([inpstr[:8], inpstr[8:12], 
                   inpstr[12:16], inpstr[16:20], inpstr[20:]]))
def apply_uuid_fix(inpbytes, nullid = None, fixnantonullid = True):
    """Fix uuids as they get read in from parquet, ie translating from bytes back to UUID strings. Also an option to change nans to nullids."""
    if inpbytes == None:
        return(nullid)
    elif add_dashes_back_to_uuid(inpbytes.hex()) == '----':
        return(nullid)
    else:
        output = add_dashes_back_to_uuid(inpbytes.hex())
        if fixnantonullid & isinstance(output, type(np.nan)):
            return(nullid)
        else:
            return(output)

def readneatly(runfile, indexby = None, dropindcol = False, 
                 readcols = '*', requiredcol = None, 
                 apply_uuid_fix = True, apply_uuid_lambda = apply_uuid_fix,
                 uuid_in_cols_with = 'e_id', force_unique_index = False, # update 10 02 2026 changing uuid_in_cols_with to 'e_id' from '_id' to account for 'galaxy_id' col
                 read_parquet_kwargs = {}, fillnan = np.nan):
    """
    A function that reads in parquet tables to pandas DataFrames. 
    Args:
        runfile - input parquet file
        indexby = None - what column to index by
        dropindcol = False - whether or not to drop the index column
        readcols = '*' - which columns to read in from parquet. Default of '*' reads in all columns.
        requirecol = None - columns to REQUIRE that a table have before bothering to read it. If this and readcols are left default, this function is very simple -- it just uses pd.read_parquet with whatever kwargs you pass read_parquet_kwargs.
        apply_uuid_fix = True - whether or not to apply a fix to the UUIDs to convert them back to strings that look like regular McFACTS UUIDs, instead of a mess of bytes that parquet converts them to. 
        apply_uuid_lambda = apply_uuid_fix - function to apply to UUIDs to fix them. Default is another PostFACTS function.
        uuid_in_cols_with = 'e_id' - a string that appears in all columns in which unique IDs appear (if a column contains UUIDs, it must have this string in the column name, or else this function won't know that it needs to apply the UUID fix!)
        force_unique_index = False - check before setting table index to indexby that that will maintain unique indices.
        read_parquet_kwargs = {} -- dict of kwargs to pass pd.read_parquet().
        fillnan = np.nan - what to fill nan values with.
    
    """
    if (requiredcol == None) & (readcols == '*'):
                temptab = pd.read_parquet(
                    runfile, 
                    **read_parquet_kwargs
                )
    # If we have required columns, read the metadata so we can see what columns are in there (ty https://stackoverflow.com/questions/65705660/ignore-columns-not-present-in-parquet-with-pyarrow-in-pandas)
    else:
        tempparq = parqt.ParquetFile(runfile)
        if requiredcol != None:
            # if it's not None, but is a single string column name, we need that name in a list.
            if type(requiredcol) == str:
                requiredcol = [requiredcol]
            if False in np.isin(requiredcol, tempparq.schema.names):
                printif(f"Required column {requiredcol} not found in table at {runfile}; skipping this table.", 
                       bonusprints)
                # keepgoing = False
            # check if all the requiredcols are in the readcols. If not, add them. 
            # this is why requiredcol and readcols need to be lists!
            if (readcols != '*') & (True not in np.isin(requiredcol, readcols)):
                readcols += requiredcol
        # if readcols is not '*', meaning read all columns, check that everything in it is in the table.
        # if it's not, drop it from the list of columns to read. 
        if readcols != '*':
            # make it an array for indexing by isin results reasons. ...Can i get around this?
            readcols = np.array(readcols)
            colsintable = np.isin(readcols, tempparq.schema.names)
            if False in colsintable:
                printif(f"Columns {readcols[~colsintable]} are not in the table {runfile}. Reading in only columns {readcols[colsintable]}...")
            readcols = list(readcols[colsintable])
        # if readcols is '*', meaning read all columns, then make it equal the list of names of columns..
        if readcols == '*':
            readcols = tempparq.schema.names
        temptab = pd.read_parquet(runfile, columns = readcols, 
                                 **read_parquet_kwargs)
        tempparq.close()
    if apply_uuid_fix:
        if type(uuid_in_cols_with) == str:
            for ky in [col for col in temptab.keys() if uuid_in_cols_with in col]:
                temptab[ky] = temptab[ky].apply(apply_uuid_lambda)
        else:
            # assume its a list of exact column names
            for ky in uuid_in_cols_with:
                temptab[ky] = temptab[ky].apply(apply_uuid_lambda)
    if indexby != None:
        if indexby in temptab.keys():
            if force_unique_index:
                # check if it's unique
                if temptab[indexby].is_unique:
                    temptab = temptab.set_index(indexby, drop = dropindcol)
                else:
                    printif(f"{indexby} is not a column of unique values in the table from {runfile}; therefore proceeding without changing that table's index to {indexby}.")
            else:
                # don't care if it's unique.
                temptab = temptab.set_index(indexby, drop = dropindcol)
        else:
            printif(f"No {indexby} key in the table from {runfile}; therefore proceeding without changing that table's index to {indexby}.", 
                   bonusprints)
    # added 10 05 2026 because this was becoming an issue 
    if not isinstance(fillnan, type(np.nan)):
        temptab = temptab.fillna(fillnan, axis = 1)
    return(temptab)


def make_category_tables(basepath, galnames = None):
    """
    Read in parquet-ified McFACTS outputs as pandas Dataframes, then concatenate them into tables collecting ALL the tables of a given kind for each galaxy in a run together -- IE ALL Merged tables, ALL binary tables, et cetera. 

    Args:
        basepath - directory of parquet-ified McFACTS outputs.
        galnames = None - galaxy names (ie ['gal00', 'gal01']) that appear in the McFACTS output run.
    Returns: 
        a dictionary that holds all the total tables, keyed to table type.
    """
    # check if basepath ends with a / and add / if need be
    if basepath[-1] != '/':
        basepath += '/'
    if galnames == None:
        galnames = [itm.split('/')[-1] for itm in glob.glob(basepath)]
    gals_that_have_merged = [gal for gal in galnames if glob.glob(basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_merged.parquet')
                            != []]
    try:
        all_merged_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_merged.parquet' for gal in gals_that_have_merged}
        All_Merged_Table_og = pd.concat({gal:readneatly(all_merged_dict[gal], indexby = 'unique_id') for gal in gals_that_have_merged})
        All_Merged_Table = All_Merged_Table_og.drop_duplicates('unique_id')
        All_Merged_Table_og = None
    except Exception as e:
        pdb.set_trace()

    
    gals_that_have_bins = [gal for gal in galnames if glob.glob(basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_binary.parquet')
                            != []]
    all_bins_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_binary.parquet' for gal in gals_that_have_bins}
    All_Bins_Table = pd.concat({gal:readneatly(all_bins_dict[gal], indexby = 'unique_id') for gal in gals_that_have_bins})
    All_Bins_Table.insert(len(All_Bins_Table.keys()), 'max_gen', 
                         {ind:np.max([rw.gen, rw.gen_2]) for ind, rw in All_Bins_Table.iterrows()})
    All_Bins_Table.insert(len(All_Bins_Table.keys()), 'mass_sum', 
                         {ind:rw.mass+rw.mass_2 for ind, rw in All_Bins_Table.iterrows()})
    All_Bins_Table.insert(len(All_Bins_Table.keys()), 'q', 
                         {ind:np.min([rw.mass, rw.mass_2])/np.max([rw.mass, rw.mass_2]) for ind, rw in All_Bins_Table.iterrows()})
    All_Bins_Table.insert(len(All_Bins_Table.keys()), 'lisa_detectable',
                          All_Bins_Table.gw_strain.values > add_lisa_curve(All_Bins_Table.gw_freq.values))
    
    all_pro_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_prograde.parquet' for gal in galnames}
    All_Pro_Table = pd.concat({gal:readneatly(all_pro_dict[gal], indexby = 'unique_id') for gal in galnames})
    
    
    all_retro_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_retrograde.parquet' for gal in galnames}
    All_Retro_Table = pd.concat({gal:readneatly(all_retro_dict[gal], indexby = 'unique_id') for gal in galnames})

    # infall checks: if the tables exist, gather the tables for all the BH that fell in.
    gals_that_have_fallen_retro = [gal for gal in galnames if glob.glob(basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_fell_in_retro.parquet')
                            != []]
    if len(gals_that_have_fallen_retro) > 0:
        all_fell_retro_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_fell_in_retro.parquet' for gal in gals_that_have_fallen_retro}
        All_fell_retro_Table = pd.concat({gal:readneatly(all_fell_retro_dict[gal], indexby = 'unique_id') for gal in gals_that_have_fallen_retro})
        All_fell_retro_Table = All_fell_retro_Table.drop_duplicates('unique_id')
    else:
        All_fell_retro_Table = None
    
    gals_that_have_fallen_pro = [gal for gal in galnames if glob.glob(basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_fell_in_pro.parquet')
                            != []]
    if len(gals_that_have_fallen_pro) > 0:
        all_fell_pro_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_fell_in_pro.parquet' for gal in gals_that_have_fallen_pro}
        All_fell_pro_Table = pd.concat({gal:readneatly(all_fell_pro_dict[gal], indexby = 'unique_id') for gal in gals_that_have_fallen_pro})
        All_fell_pro_Table = All_fell_pro_Table.drop_duplicates('unique_id')
    else:
        All_fell_pro_Table = None
    
    gals_that_have_fallen_bin = [gal for gal in galnames if glob.glob(basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_fell_in_bin.parquet')
                            != []]
    if len(gals_that_have_fallen_bin) > 0:
        all_fell_bin_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_fell_in_bin.parquet' for gal in gals_that_have_fallen_bin}
        All_fell_bin_Table = pd.concat({gal:readneatly(all_fell_bin_dict[gal], indexby = 'unique_id') for gal in gals_that_have_fallen_bin})
        All_fell_bin_Table = All_fell_bin_Table.drop_duplicates('unique_id')
    else:
        All_fell_bin_Table = None

    # hyperbolic checks: if the tables exist, gather the tables for all the BH that were discarded as hyperbolic.
    gals_that_have_hyperbol_retro = [gal for gal in galnames if glob.glob(basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_hyperbolic_retro.parquet')
                            != []]
    if len(gals_that_have_hyperbol_retro) > 0:
        all_hyper_retro_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_hyperbolic_retro.parquet' for gal in gals_that_have_hyperbol_retro}
        All_hyper_retro_Table = pd.concat({gal:readneatly(all_hyper_retro_dict[gal], indexby = 'unique_id') for gal in gals_that_have_hyperbol_retro})
        All_hyper_retro_Table = All_hyper_retro_Table.drop_duplicates('unique_id')
    else:
        All_hyper_retro_Table = None
    
    gals_that_have_hyperbol_pro = [gal for gal in galnames if glob.glob(basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_hyperbolic_pro.parquet')
                            != []]
    if len(gals_that_have_hyperbol_pro) > 0:
        all_hyper_pro_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_hyperbolic_pro.parquet' for gal in gals_that_have_hyperbol_pro}
        All_hyper_pro_Table = pd.concat({gal:readneatly(all_hyper_pro_dict[gal], indexby = 'unique_id') for gal in gals_that_have_hyperbol_pro})
        All_hyper_pro_Table = All_hyper_pro_Table.drop_duplicates('unique_id')
    else:
        All_hyper_pro_Table = None
    
    gals_that_have_hyperbol_bin = [gal for gal in galnames if glob.glob(basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_hyperbolic_bin.parquet')
                            != []]
    if len(gals_that_have_hyperbol_bin) > 0:
        all_hyper_bin_dict = {gal:basepath.rstrip('gal*')+gal+'/s01_to_s02_blackholes_hyperbolic_bin.parquet' for gal in gals_that_have_hyperbol_bin}
        All_hyper_bin_Table = pd.concat({gal:readneatly(all_hyper_bin_dict[gal], indexby = 'unique_id') for gal in gals_that_have_hyperbol_bin})
        All_hyper_bin_Table = All_hyper_bin_Table.drop_duplicates('unique_id')
    else:
        All_hyper_bin_Table = None

        
    
    
    Runwide_Tables = {
        'blackholes_prograde':All_Pro_Table, 
        'blackholes_binary':All_Bins_Table, 
        'blackholes_merged':All_Merged_Table, 
        'blackholes_retrograde':All_Retro_Table,
        # fell in
        'blackholes_fell_in_retro':All_fell_retro_Table,
        'blackholes_fell_in_pro':All_fell_pro_Table,
        'blackholes_fell_in_bin':All_fell_bin_Table,
        # hyperbolic
        'blackholes_hyperbolic_retro':All_hyper_retro_Table,
        'blackholes_hyperbolic_pro':All_hyper_pro_Table,
        'blackholes_hyperbolic_bin':All_hyper_bin_Table,
    }
    return(Runwide_Tables)


def sologencolors(maxgen, basecolors = {1:'#CEB775', 2:'#9E84BD', 3:'AUTOGENDEFAULT'}, 
                 highercmap = halfreds):
    """
    Comment checked Monday June 29th, 2026 by MM
    Make a dictionary mapping generation number to color for generations up to AND INCLUDING maxgen. Gens 1 and 2 are sest manually in basecolors argument; by default this will map the McFACTS gen 1 gold to 1, gen 2 purple to 2, and darker and darker reds to generations 3 and up.
    Args:
        maxgen - maximum generation up to which to map colors. (must put in a maximum generation to define where the end darkest shade is).
        basecolors = {1:'#CEB775', 2:'#9E84BD', 3:'AUTOGENDEFAULT'} - base colors that will be updated, for all above 3, with the shades generated by this function. TO DO 06/29/2026: make this function automatically adjust so you can manually set colors for generations higher than 2...
        highercmap = halfreds - colormap to which to map the higher generations. By default uses halfreds, which is a custom colormap made by taking the darker half of the matplotlib default 'reds' colormap.
    Returns:
        A
    """
    if maxgen > 2:
         highergencolors = {
             ind+3:val for ind, val in enumerate([mpl.colors.to_hex(itm[0]) for itm in np.array_split(highercmap, maxgen-2)])
         }
    else:
        highergencolors = {}
    return(updateandreturndict(basecolors, highergencolors))