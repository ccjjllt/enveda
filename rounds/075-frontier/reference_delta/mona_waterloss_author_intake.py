"""Freeze five MoNA author collections with reported water-loss adducts."""

import argparse
import json
from pathlib import Path

import mona_natural_reference_intake as intake


SOURCES = {
    'EMBL-MCF': ('0c2b6fe1-69e9-4a22-af64-8fc314fc302e', 1293, 2218264,
                 'https://doi.org/10.1021/acs.jproteome.0c00930'),
    'EMBL-MCF_2.0_HRMS_Library': ('03b333f8-6259-4469-9014-5ed75cfb7ab8', 533, 347100,
                                   'https://doi.org/10.1007/s11306-024-02176-1'),
    'HCD_natural_product_library': ('8b410872-15fb-408b-a19d-9a511e1c3323', 1947, 2268185,
                                    'https://doi.org/10.1021/acs.analchem.3c02263'),
    'Polyphenol_neg': ('5906b9e5-3616-4c52-87a7-3ef165a2cdca', 145, 186548,
                       'https://mona.fiehnlab.ucdavis.edu/downloads'),
    'TOF_alkaloids_neg': ('816a03cd-48eb-4113-9bf6-9558faa60b31', 150, 241910,
                          'https://mona.fiehnlab.ucdavis.edu/downloads'),
}


def package(out):
    intake.SLUG = 'enveda-075-mona-waterloss-author-assets'
    intake.VERSION = 1
    intake.SOURCE = SOURCES
    return intake.package(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(package(parser.parse_args().out), indent=2))
