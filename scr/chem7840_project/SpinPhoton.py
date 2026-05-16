import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import curve_fit



class SpinPhotonSystem:
    """
    Defines every parameter spin photon system will use,
    Assume total loss kappa is half from extermal (like coupling to waveguide) 
    and half from internal (like material loss).
    in real case, this is not always true, but here,
    the influence to simulation is negligible,
    but indeed will infect S21 fitter part.
    """

    def __init__(self, omega_c0: float, gamma_spin: float, g: float, kappa: float, gamma: float, alpha: float):
        self.omega_c0 = omega_c0 # Cavity frequency constant (at zero field)
        self.gamma_spin = gamma_spin   # Zeeman slope
        self.g = g # Coupling strength
        self.kappa = kappa # Cavity linewidth (total = kappa_ext + kappa_int)
        self.gamma = gamma # Spin linewidth
        self.alpha = alpha  # Cavity frequency shift per Tesla (new parameter)

        self.kappa_ext = kappa / 2 
        self.kappa_int = kappa / 2

    def omega_s(self, H: float):
        """
        Spin frequency as a function of magnetic field. 
        E = hbar * omega = g * mu_B * B 
        => omega = (g * mu_B / hbar) * B
        """
        return self.gamma_spin * H

    def omega_c(self, H: float):
        """
        Cavity frequency as a function of magnetic field.
        Assume linear shift: omega_c(H) = omega_c0 - alpha * H
        the first term is the zero-field cavity frequency, the same as the origin of omega_s.
        the second term is the shift due to magnetic field)
        since the waveguide is superconducting in lower temperature, so it will have shift with field
        """
        return self.omega_c0 - self.alpha * H


class HamiltonianModel:
    """
    Hamiltonian construction and eigenvalue analysis.
    """

    def __init__(self, system):
        """
        system: parameters defined in SpinPhotonSystem
        """
        self.system = system

    def hamiltonian(self, H):
        """
        Construct the 2x2 Hamiltonian matrix for given magnetic field H.
            H = [[omega_c, g],
                [g, omega_s]]
            where omega_c and omega_s depend on H.
            This is the standard/simplified Jaynes-Cummings Hamiltonian in the rotating wave approximation.
            The diagonal terms represent the energies of the uncoupled cavity and spin modes,
            while the off-diagonal terms represent the coupling between them.
            By diagonalizing this Hamiltonian, we can find the new eigenmodes of the coupled system,
            which will show the characteristic anticrossing behavior when plotted as a function of H.
            The splitting at resonance (where omega_c = omega_s) will give us the coupling strength g.
            This model captures the essential physics of the spin-photon interaction in our system.
            return the matrix
        """
        omega_c = self.system.omega_c(H)   
        omega_s = self.system.omega_s(H)

        return np.array([
            [omega_c, self.system.g],
            [self.system.g, omega_s]
        ])

    def eigen(self, H):
        """
        Compute eigenvalues and eigenvectors of the Hamiltonian at given H.
        return the eigenvalues (new mode frequencies) and eigenvectors (mode composition) of the coupled system.
        """
        H_mat = self.hamiltonian(H)
        eigvals, eigvecs = np.linalg.eig(H_mat)
        idx = np.argsort(eigvals)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        return eigvals, eigvecs


class ResponseModel:
    """
    Computes S21. transmission spectrum based on input-output theory.
    S21 = 1 - kappa_ext * a
    where a is the cavity field amplitude
    This is the steady state equation for input-output theory.
    """

    def __init__(self, system):
        """parameters from SpinPhotonSystem"""
        self.system = system

    def s21(self, freq, H):
        """
        Computes the transmission spectrum S21 using input-output theory.
        The intracavity field amplitude a is obtained by solving:
            M x = drive
        where M describes the coupled spin photon system.
        The transmission is then given by:
            S21 = 1 - sqrt(kappa_ext) * a
        Only kappa_ext contributes to the measured transmission
        """
        omega_s = self.system.omega_s(H)
        omega_c = self.system.omega_c(H)

        kappa_tot = self.system.kappa_ext + self.system.kappa_int

        S21 = []

        for w in freq:
            M = np.array([
                [w - omega_c + 1j*kappa_tot, -self.system.g],  # cavity equation
                [-self.system.g, w - omega_s + 1j*self.system.gamma]    # spin equation
            ])
            drive = np.array([1j * np.sqrt(self.system.kappa_ext), 0])  
            sol = np.linalg.inv(M) @ drive
            a = sol[0]
            S21_val = 1 - np.sqrt(self.system.kappa_ext) * a
            S21.append(S21_val)
            
        return np.array(S21)



class Analyzer:
    """
    Extracts resonance hybrid modes from S21 spectra.
    in real lab, I will use different method to extract the dip
    because the noise is larger and in real setting spin mode will not be that significant.
        but here, since the data is clean, I can just use find_peaks to find the dips in S21.
    """
    def find_dips(self, s21_db):
        peaks, _ = find_peaks(-s21_db)
        return peaks

    def extract_branches(self, freq, response_model, H_vals):
        lower = []
        upper = []
        H_list = []

        for H in H_vals:
            s21 = response_model.s21(freq, H)
            s21_db = 20 * np.log10(np.abs(s21))

            peaks = self.find_dips(s21_db)
            if len(peaks) < 2: #to next H
                continue
            dip_strength = s21_db[peaks]
            idx = np.argsort(dip_strength)[:2] # argsort returns the indices that would sort the array, so [:2] gives the indices of the two smallest values (deepest dips)

            selected = peaks[idx]
            freqs = freq[selected]

            freqs = np.sort(freqs)

            lower.append(freqs[0])
            upper.append(freqs[1])
            H_list.append(H)

        return np.array(H_list), np.array(lower), np.array(upper)


class Fitter:
    """
    Fits anticrossing to extract coupling strength g.
    """

    def omega_model(self, H, omega_c0, alpha, gamma_spin, g, branch):
        """
        Parameters:
        - H : magnetic field
        - omega_c0 : cavity frequency at zero field
        - alpha : cavity field dependence
        - gamma_spin : spin Zeeman slope
        - g : coupling strength
        - branch : "upper" or "lower"

        The uncoupled modes are:
        omega_c(H) = omega_c0 - alpha * H   (cavity)
        omega_s(H) = gamma_spin * H         (spin,:=Zeeman)

        The hybridized eigenfrequencies are:
        omega±(H) = (omega_c + omega_s)/2 
                    ± sqrt( g^2 
                    + ((omega_c - omega_s)/2)^2 )
        This return the hybrid mode freq and branch
        """
        omega_c = omega_c0 - alpha * H
        omega_s = gamma_spin * H

        center = (omega_c + omega_s) / 2
        split = np.sqrt(g**2 + ((omega_c - omega_s)/2)**2)

        if branch == "upper":
            return center + split
        else:
            return center - split

    def fit(self, H_list, upper, lower, p0=[10, 0.5, 20, 0.2]):
        """
        Perform nonlinear regression to extract parameters.
        """
        H_fit = np.concatenate([H_list, H_list])
        omega_fit = np.concatenate([upper, lower])
        self.branch_flag = np.array([1]*len(H_list) + [0]*len(H_list)) # branch （1=upper, 0=lower）

        popt, pcov = curve_fit(
            self._combine,
            H_fit,
            omega_fit,
            p0=p0
        )

        self.params = {
            "omega_c0": popt[0],
            "alpha": popt[1],
            "gamma_spin": popt[2],
            "g": popt[3]
        }

        return self.params

    def _combine(self, H, omega_c0, alpha, gamma_spin, g):
        """
        Internal model for simultaneous fitting of both branches.
        assign upper branch with flag 1 and lower branch with flag 0, so that we can fit them together.
        """
        omega_c = omega_c0 - alpha * H
        omega_s = gamma_spin * H

        center = (omega_c + omega_s) / 2
        split = np.sqrt(g**2 + ((omega_c - omega_s)/2)**2)

        return np.where(self.branch_flag == 1, center + split, center - split)


    def predict(self, H_vals):
        """
        Generate fitted upper/lower branches.
        save some typing
        """
        p = self.params

        upper = self.omega_model(H_vals, **p, branch="upper")
        lower = self.omega_model(H_vals, **p, branch="lower")

        return upper, lower

