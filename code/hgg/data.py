"""Load TCGA-HNSC expression, curated PFI labels and clinical covariates."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'

ORAL = {'Oral Tongue', 'Oral Cavity', 'Floor of mouth', 'Buccal Mucosa', 'Alveolar Ridge', 'Hard Palate', 'Lip'}
OROPH = {'Tonsil', 'Base of tongue', 'Oropharynx'}


def load_expression():
    """log2(RSEM+1) genes x samples -> patients x genes, primary tumours only (sample type 01)."""
    ex = pd.read_csv(RAW / 'tcga_hnsc' / 'HNSC_HiSeqV2.gz', sep='\t', index_col=0)
    ex = ex.loc[:, ex.columns.str[13:15] == '01']
    ex.columns = ex.columns.str[:12]
    ex = ex.loc[:, ~ex.columns.duplicated()]
    return ex.T.astype(np.float32)


def _stage_group(s):
    if not isinstance(s, str) or 'Stage' not in s:
        return 'unknown'
    s = s.replace('Stage ', '')
    if s in ('I', 'II'):
        return 'I-II'
    if s == 'III':
        return 'III'
    return 'IV'


def _site(s):
    if s in ORAL:
        return 'oral_cavity'
    if s in OROPH:
        return 'oropharynx'
    if s == 'Larynx':
        return 'larynx'
    return 'other'


def _hpv(p16, ish):
    v = {str(p16).lower(), str(ish).lower()}
    if 'positive' in v:
        return 'positive'
    if 'negative' in v:
        return 'negative'
    return 'unknown'


def load_clinical():
    cdr = pd.read_excel(RAW / 'tcga_pancan' / 'TCGA-CDR-SupplementalTableS1.xlsx', sheet_name=0, index_col=0)
    cdr = cdr[cdr.type == 'HNSC'].set_index('bcr_patient_barcode')
    cm = pd.read_csv(RAW / 'tcga_hnsc' / 'HNSC_clinicalMatrix.txt', sep='\t', index_col=0)
    cm = cm[cm.index.str[13:15] == '01']
    cm.index = cm.index.str[:12]
    cm = cm[~cm.index.duplicated()]
    df = pd.DataFrame(index=cdr.index)
    df['pfi'] = pd.to_numeric(cdr['PFI'], errors='coerce')
    df['pfi_time'] = pd.to_numeric(cdr['PFI.time'], errors='coerce')
    df['os'] = pd.to_numeric(cdr['OS'], errors='coerce')
    df['os_time'] = pd.to_numeric(cdr['OS.time'], errors='coerce')
    df['age'] = pd.to_numeric(cdr['age_at_initial_pathologic_diagnosis'], errors='coerce')
    df['male'] = (cdr['gender'] == 'MALE').astype(int)
    df['stage'] = cdr['clinical_stage'].map(_stage_group)
    df['grade'] = cdr['histological_grade'].where(cdr['histological_grade'].isin(['G1', 'G2', 'G3', 'G4']), 'unknown')
    cm = cm.reindex(df.index)
    df['site'] = cm['anatomic_neoplasm_subdivision'].map(_site)
    df['hpv'] = [_hpv(a, b) for a, b in zip(cm['hpv_status_by_p16_testing'], cm['hpv_status_by_ish_testing'])]
    df['radiotherapy'] = cm['radiation_therapy'].map({'YES': 'yes', 'NO': 'no'}).fillna('unknown')
    df['smoking'] = pd.to_numeric(cm['tobacco_smoking_history'], errors='coerce').map(
        lambda x: 'never' if x == 1 else ('unknown' if np.isnan(x) else 'ever'))
    return df


def clinical_design(clin):
    """One-hot clinical design matrix (unknown kept as its own level; no imputation of categories)."""
    X = pd.DataFrame(index=clin.index)
    X['age'] = clin['age'].fillna(clin['age'].median())
    X['male'] = clin['male']
    for c, ref in [('stage', 'I-II'), ('site', 'oral_cavity'), ('hpv', 'negative'), ('radiotherapy', 'yes'), ('smoking', 'ever')]:
        d = pd.get_dummies(clin[c], prefix=c, dtype=float)
        X = X.join(d.drop(columns=f'{c}_{ref}', errors='ignore'))
    return X


def load_processed():
    return (pd.read_pickle(PROC / 'expression.pkl'), pd.read_pickle(PROC / 'clinical.pkl'))


def pathologic_design(clin):
    """Clinical design plus pathologic variables from the Xena clinical matrix (missing kept as its own level)."""
    X = clinical_design(clin)
    cm = pd.read_csv(RAW / 'tcga_hnsc' / 'HNSC_clinicalMatrix.txt', sep='\t', index_col=0)
    cm = cm[cm.index.str[13:15] == '01']
    cm.index = cm.index.str[:12]
    cm = cm[~cm.index.duplicated()].reindex(clin.index)
    P = pd.DataFrame(index=clin.index)
    P['margin'] = cm['margin_status'].map({'Negative': 'negative', 'Close': 'close', 'Positive': 'positive'}).fillna('unknown')
    pn = cm['pathologic_N'].astype(str)
    P['pN'] = np.where(pn == 'N0', 'N0', np.where(pn.str.startswith('N') & (pn != 'NX'), 'Npos', 'unknown'))
    ene = cm['presence_of_pathological_nodal_extracapsular_spread']
    P['ene'] = ene.map({'No Extranodal Extension': 'no', 'Microscopic Extension': 'yes', 'Gross Extension': 'yes'}).fillna('unknown')
    P['lvi'] = cm['lymphovascular_invasion_present'].map({'NO': 'no', 'YES': 'yes'}).fillna('unknown')
    P['pni'] = cm['perineural_invasion_present'].map({'NO': 'no', 'YES': 'yes'}).fillna('unknown')
    for c, ref in [('margin', 'negative'), ('pN', 'N0'), ('ene', 'no'), ('lvi', 'no'), ('pni', 'no')]:
        X = X.join(pd.get_dummies(P[c], prefix=c, dtype=float).drop(columns=f'{c}_{ref}', errors='ignore'))
    return X
