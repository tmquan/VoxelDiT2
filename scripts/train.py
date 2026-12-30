"""Launch reconstruction CPT or joint SFT from a source checkout with python or torchrun."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from voxeldit2.train import main

    main()
