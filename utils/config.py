"""
Central configuration: where the datasets live and where outputs go.

Datasets are found automatically if the three repos are cloned into data/raw/,
the project folder, or the parent folder:
    openstack-logs                    (Kalaki et al. OpenStack logs)
    anomaly-detection-log-datasets    (AIT: templates + preprocessed sequences)
    loghub                            (LogHub: OpenStack 2k sample)
Optional: the full LogHub OpenStack logs from Zenodo (OpenStack.tar.gz) extracted to data/raw/OpenStack/
"""
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
CHARTS = OUT / "charts"
REPORTS = ROOT / "reports"
for p in (RAW, PROCESSED, OUT, CHARTS, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

# Kalaki et al. files -> label + failure scenario (file-level labels, as used by AIT openstack_parse.py)
KALAKI_FILES = {
    "openstack-nova-normal-vm-create.log": ("Normal", "normal_vm_create"),
    "openstack-nova-dhcpoff.log": ("Anomaly", "dhcp_off"),
    "openstack-nova-undefine-vm-after-create.log": ("Anomaly", "undefine_vm_after_create"),
    "openstack-vm-destroy-immediately-after-create.log": ("Anomaly", "destroy_vm_immediately_after_create"),
}
# Full LogHub OpenStack (Du et al.) files -> label (file-level, as used by AIT openstack_parse.py)
LOGHUB_FULL_FILES = {
    "openstack_normal1.log": ("Normal", "normal"),
    "openstack_normal2.log": ("Normal", "normal"),
    "openstack_abnormal.log": ("Anomaly", "injected_failure"),
}

SEED = 42


def _find_dir(name):
    for base in (RAW, ROOT, ROOT.parent):
        p = base / name
        if p.exists():
            return p
    return None


def dataset_paths():
    kalaki = _find_dir("openstack-logs")
    ait = _find_dir("anomaly-detection-log-datasets")
    loghub = _find_dir("loghub")
    full = RAW / "OpenStack"
    return {
        "kalaki_dir": kalaki,
        "ait_dir": ait,
        "templates": (ait / "templates" / "OpenStack_templates.csv") if ait else None,
        "ait_kalaki_seq": (ait / "openstack_parisakalaki") if ait else None,
        "ait_loghub_seq": (ait / "openstack_loghub") if ait else None,
        "loghub_2k": (loghub / "OpenStack" / "OpenStack_2k.log") if loghub else None,
        "loghub_full_dir": full if (full / "openstack_normal1.log").exists() else None,
    }


def get_logger(name):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                        datefmt="%H:%M:%S")
    return logging.getLogger(name)
