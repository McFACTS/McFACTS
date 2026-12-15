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


def printif(thingtoprint, printit = True):
    """simple space saving fn - conditional print that only prints the first argument given if the second argument == True.
       I use this for debug messages and as an easy way to set verbosity in long functions!
       Args:
           thingtoprint - the object to actually print
           printit = True - if True, print thingtoprint, if False, don't print it. Default True so it doesn't throw an error when nothing is given as the second argument."""
    if printit:
        print(thingtoprint)
        
def convert_HDF5_to_parquet(run_basedir, modelname = 'model.hdf5', settingsname = 'settings.txt',
                            outdir_suffix = f'_HDF5_PQed',
    add_extra_cols = True, bonusprints = False,
    posstables = ['blackholes_binary', 'blackholes_binary_gw', 'blackholes_emri', 'blackholes_inner_disk',
                  'blackholes_inner_gw_only', 'blackholes_merged', 'blackholes_prograde', 'blackholes_retrograde',
                  'blackholes_unsort', 'lower_disk_function_bound', 'stars_unsort', 
                  # for the sake of my CO final project -- these wont exist in regular runs as of 12/12/2026.
                  'blackholes_fell_in_pro', 'blackholes_fell_in_bin', 'blackholes_fell_in_retro', 
                  'blackholes_hyperbolic_pro', 'blackholes_hyperbolic_bin', 'blackholes_hyperbolic_retro', ]
):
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
                    print('Making directory for gal', gal)
                    os.makedirs(f'{outdir_name+gal}')
                for tab in temp_galtabs_df:
                    temp_galtabs_df[tab].to_parquet(f'{outdir_name+gal}/{tab}.parquet')
            except Exception as e:
                print("Hit some exception", e, "entering python debugger")
                pdb.set_trace()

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
    readneatly but i add the column checking stuff and the indexby overwrite avoidance fix
    slow version of apply uuid lambda - but that gets back EXACTLY the og uuid - is lambda x:uuid.UUID(bytes = x) if x!= None else uuid.UUID(int=0)
    comment needs work, me!!! - aug 10 2026
    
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