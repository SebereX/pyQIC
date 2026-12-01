from qic import Qic
from pathlib import Path

stel = Qic.from_paper('QI NFP2 Katia')
repo_root = Path(__file__).resolve().parents[3]
stel.to_vmec(str(repo_root / 'qic' / 'examples' / 'assets' / 'input.test'))
