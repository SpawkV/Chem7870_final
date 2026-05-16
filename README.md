# SpinPhoton

This is a Python simulation combined with data extraction for coupled spin-photon system. By giving physical parameters, this package can simulate S21 transmission spectra, extract hybridized mode frequencies, and fit the anticrossing to get the coupling strength g.

## Installation

```bash
pip install -e .
```

## Usage

Refer to the run.ipynb in the package.


## Classes

- `SpinPhotonSystem` — defines all parameters.
- `HamiltonianModel` — construct Hamiltonian and do eigenvalue analysis.
- `ResponseModel` — computes S21 transmission using input-output theory.
- `Analyzer` — extracts hybrid modes from S21 spectra.
- `Fitter` — fits the anticrossing model to get g and other parameters.
