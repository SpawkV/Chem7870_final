import importlib

import chem7840_project
import numpy as np
import matplotlib.pyplot as plt
from chem7840_project.SpinPhoton import (SpinPhotonSystem, 
                              HamiltonianModel, 
                              ResponseModel,
                              Analyzer, 
                              Fitter)


n = np.random.uniform(0, 1.5) #initialization
def system():
    return SpinPhotonSystem(
        omega_c0=2 * np.pi * 10e9 * n,  
        gamma_spin=2 * np.pi * 28e9 *n, 
        g=2 * np.pi * 50e6 * n,        
        kappa=2 * np.pi * 10e6 * n,      
        gamma=2 * np.pi * 1e6 * n,       
        alpha=2 * np.pi * 1e9 * n,      
    )
def params():    
    return SpinPhotonSystem(
        omega_c0=2 * np.pi * 10e9 * n,  
        alpha=2 * np.pi * 1e9 * n, 
        gamma_spin=2 * np.pi * 28e9 *n, 
        g=2 * np.pi * 50e6 * n,        
    )


def test_kappa_split():
    system = system() 
    assert system.kappa_ext + system.kappa_int == system.kappa

def test_omega_s_zero_field():
    system = system() 
    m = np.random.uniform(0, 10) 
    assert system.omega_s(m) == 2 * np.pi * 28e9 * n * m

def test_eigen_anticrossing():
    system = system() 
    H_res = system.omega_c0 / (system.gamma_spin + system.alpha)
    eigvals, _ = HamiltonianModel(system).eigen(H_res)
    splitting = eigvals[1] - eigvals[0]
    assert splitting == 2 * system.g

def test_eigen_no_coupling_recovers_bare_frequencies():
    system = system() 
    system_no_coupling = SpinPhotonSystem(
        system.omega_c0, system.gamma_spin,
        g=0,                         
        kappa=system.kappa, gamma=system.gamma, alpha=system.alpha
    )
    H_field = np.random.uniform(0, 1)
    eigvals, _ = HamiltonianModel(system_no_coupling).eigen(H_field)
    bare = sorted([system_no_coupling.omega_c(H_field),
                    system_no_coupling.omega_s(H_field)])
    assert np.allclose(eigvals, bare)  # check float equality

def test_find_dips():
    analyzer = Analyzer()
    freq = np.linspace(18, 21, 300)
    s21_db = np.zeros(30)
    s21_db[10] = 1 
    peaks = analyzer.find_dips(freq, s21_db)
    assert 10 in peaks
  
def test_extract_branches_returns_two_dips():
    system = system()
    response_model = ResponseModel(system)
    analyzer = Analyzer()

    H_res = system.omega_c0 / (system.gamma_spin + system.alpha)
    H_vals = np.linspace(H_res * 0.5, H_res * 1.5, 20)
    freq = np.linspace(system.omega_c0 * 0.8, system.omega_c0 * 1.2, 500)  # 跟随 omega_c0 的单位

    H_list, lower, upper = analyzer.extract_branches(freq, response_model, H_vals)
    assert np.all(upper > lower)

def test_omega_model_upper_greater_than_lower():
    fitter = Fitter()
    H = np.linspace(0.1, 1.0, 50)
    params = params()
    
    upper = fitter.omega_model(H, **params, branch="upper")
    lower = fitter.omega_model(H, **params, branch="lower")
    assert np.all(upper > lower)

def test_omega_model_gap_at_crosspoint():
    fitter = Fitter()
    params = params()
    H_cross = params["omega_c0"] / (params["alpha"] + params["gamma_spin"])
    
    upper = fitter.omega_model(np.array([H_cross]), **params, branch="upper")
    lower = fitter.omega_model(np.array([H_cross]), **params, branch="lower")
    
    assert abs((upper - lower)[0] - 2 * params["g"]) < 1e-10

def test_combine_returns_upper_for_flag1():
    fitter = Fitter()
    H = np.array([0.5])
    params = params()

    fitter.branch_flag = np.array([1])
    result_upper = fitter._combine(H, **params)

    fitter.branch_flag = np.array([0])
    result_lower = fitter._combine(H, **params)

    assert result_upper > result_lower

def test_fit():
    params = params() 
    
    fitter = Fitter()
    H = np.linspace(0.1, 1.0, 30)
    upper = fitter.omega_model(H, **params, branch="upper")
    lower = fitter.omega_model(H, **params, branch="lower")
    
    result = fitter.fit(H, upper, lower)
    
    assert abs(result["g"] - params["g"]) < 1e-3
