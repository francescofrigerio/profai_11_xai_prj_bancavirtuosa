
import json
import sys
from pathlib import Path

from logger import LOGGER
from config import CONFIG
from outputs import normalize_json_records

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

def test_normalize_json_records(cfg=CONFIG,logger=LOGGER):
      
    out_path = Path(cfg.OUTPUT_DIR)
    # ls_dir(path_pt)
    assert out_path.exists(), f"OUTPUT_DIR non trovato al percorso: {out_path}"
          
    logger.info("start deletion_curves_all ")
    deletion_records = json.loads((out_path / "deletion_curves_all.json").read_text(encoding="utf-8"))
        
    len_debug_1 = len(deletion_records[0]["fractions"])
    len_debug_2 = len(deletion_records[0]["random_curve"])
    len_debug_3 = len(deletion_records[0]["curves"])
    logger.debug(f"1 len_debug {len_debug_1} {len_debug_2} {len_debug_3} ")
    
    group_debug = {r.get("group") for r in deletion_records}
    target_debug = {r.get("target") for r in deletion_records}
    logger.debug(f"1 group_debug={sorted(group_debug, key=str)} target_debug={sorted(target_debug, key=str)}")
    
    type_debug = type(deletion_records[0]["curves"]["gradcam"])
    logger.debug(f"1 type_debug {type_debug}")

    # To avoid this error we have to convert str to float
    # DTypePromotionError: The DType 
    # <class 'numpy.dtypes.StrDType'> could not be promoted by
    #  <class 'numpy.dtypes._PyFloatDType'>. 
    # This means that no common DType exists for the given inputs. For example they cannot be stored in a single array unless the dtype is `object`. The full list of DTypes is: (<class 'numpy.dtypes.StrDType'>, <class 'numpy.dtypes._PyFloatDType'>)
    records_del = normalize_json_records(records_del)
        
    len_debug_1 = len(deletion_records[0]["fractions"])
    len_debug_2 = len(deletion_records[0]["random_curve"])
    len_debug_3 = len(deletion_records[0]["curves"])
    logger.debug(f"2 len_debug {len_debug_1} {len_debug_2} {len_debug_3} ")

    group_debug = {r.get("group") for r in deletion_records}
    target_debug = {r.get("target") for r in deletion_records}
    logger.debug(f"2 group_debug={sorted(group_debug, key=str)} target_debug={sorted(target_debug, key=str)}")

    type_debug = type(deletion_records[0]["curves"]["gradcam"])
    logger.debug(f"2 type_debug {type_debug}")
