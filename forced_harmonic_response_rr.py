'''
Calculate the amplitude of beam vibrations due to an external force that is sinusoidal in time.

Sweep Parameters:       w_min (minimum frequency) 
                        w_max (maximum frequency)
                        w_steps (how many test frequencies to use)
Analysis Parameters:    trial_function_count (how many test functions to use)
                        Cantilever = True, set "True" if you have a cantilevered beam
                        Pin_Pin = False, set "True" if you have a pin-pin beam
                        h = reciprocal of number of sampling points used along the length of the beam
Beam Parameters:        Flexural Rigidity (function representing EI given position)
                        Density (function representing linear density given position)
                        L (beam length)
                        (you can use any units you wish)
Plot Parameters:        mode_mlot_min (lowest number mode to be plotted on the DAF graph)
                        mode_plot_max (highest number mode to be plotted on the DAF graph)
                        normalize_DAF (use if you want to measure mode intensity relative to a very low forcing frequency)

The program will output
1. A plot of the beam shape at forcing frequency w_max
2. A plot of the mode intensity for each frequency sampled between w_min and w_max with
3. A csv file of the amplification information of all modes at all frequencies starting from the fundamental
   The first row is the frequency tested for the column, while the mode number increases down the rows
'''

import numpy as np
import scipy
import matplotlib.pyplot as plt
L = 1 #0.15 # length of the beam
h = 1 / 10000 # step size

# I got no idea what to call this
space = np.linspace(0.0, L, int(1 / h) )
print(space)

def FlexuralRigidity(x):
    return (1 - x) * x

def Density(x):
    return (1 - x) * x

def DynamicExternalForceProfile(x):
    return 1 - x

def Dynamic_Amplification_Factor_Analysis(w_min, w_max, w_steps, trial_function_count, FlexuralRigidity, Density, ForceProfile, L, h, Cantilever=True, Pin_Pin=False, mode_plot_min = 0, mode_plot_max = 3, normalize_DAF = True):
    # generate logarithmic range of frequency test
    frequency_test_range = np.logspace(np.log10(w_min), np.log10(w_max), w_steps)
    # array to store the calculated amplification factors
    dynamic_amplification_factor = np.zeros((len(frequency_test_range), trial_function_count))
    dex = 0
    BasisFunctions = []
    if Cantilever == True:
        for i in range(1, trial_function_count + 1):
            # if i is sufficiently small, use the true value of beta
            if i == 1:
                beta = 0.596864 * np.pi
            elif i == 2:
                beta = 1.49418 * np.pi
            elif i == 3:
                beta = 2.50025 * np.pi
            else: # otherwise, approximate
                beta = (i - 0.5) * np.pi

            #if i is sufficiently small, use the true shape of a free vibrating beam as trial functions
            if i <= 5:
                term1 = np.cosh(beta * space / L) - np.cos(beta * space / L)
                term2 = np.cosh(beta) + np.cos(beta)
                term3 = np.sinh(beta) + np.sin(beta)
                term4 = np.sin(beta * space / L) - np.sinh(beta * space / L)
                BasisFunctions.append(term1 + term2 * term4 / term3)
            else: # if i is too large, then use an approximation to avoid overflow
                term1 = np.exp(-1 * beta * space / L)
                term2 = np.sin(beta * space / L)
                term3 = np.cos(beta * space / L)
                if i % 2 == 1:
                    term4 = np.exp(beta * (space / L - 1))
                else: 
                    term4 = -np.exp(beta * (space / L - 1))
                temp = term1 + term2 - term3 + term4
                BasisFunctions.append(temp - temp[0])
    elif Pin_Pin == True:
        for i in range(1, trial_function_count + 1):
            BasisFunctions.append(np.sin(np.pi * i * space / L))
    else:
        print("Boundary Conditions Unspecified")
    BasisDimension = len(BasisFunctions)

    SecondDerivativeBasis = np.gradient(np.gradient(BasisFunctions, h, axis=1), h, axis=1)

    U = np.zeros((BasisDimension,BasisDimension))
    K = np.zeros((BasisDimension,BasisDimension))
    Q = np.zeros((BasisDimension))

    for i in range(BasisDimension):
        Q[i] = np.trapezoid(ForceProfile(space) * BasisFunctions[i], space)
        for j in range(BasisDimension):
            U[i][j] = np.trapezoid(FlexuralRigidity(space) * SecondDerivativeBasis[i] * SecondDerivativeBasis[j], space)
            K[i][j] = np.trapezoid(Density(space) * BasisFunctions[i] * BasisFunctions[j], space) 

    # Solve for the eigenbasis of the system
    ev, S = scipy.linalg.eig(U, K, left=False, right=True)
    sorted_indecies = ev.argsort()
    ev = ev[sorted_indecies]
    S = S[:, sorted_indecies]
    # normalize eigenvectors
    for i in range(S.shape[1]):
        S[:, i] /= np.sqrt(S[:, i].T @ K @ S[:, i])

    # change basis to eigenbasis
    Q_transformed = S.T @ Q

    for w_forced in frequency_test_range:
        print("Angular Frequency Testing:", w_forced, "(Index:", dex, ")")
        
        #change basis to eigenbasis
        System_transformed = np.diag(ev - w_forced**2)

        # Get shape of the forced beam in terms of the natural modes
        solutionvector_orthogonal = np.linalg.solve(System_transformed, Q_transformed)

        solutionvector = S @ solutionvector_orthogonal

        if w_forced == frequency_test_range[-1]:
            FinalFunction = solutionvector[0] * BasisFunctions[0]
            for i in range(1, len(BasisFunctions)):
                FinalFunction += solutionvector[i] * BasisFunctions[i]
            plt.figure()
            plt.plot(space, FinalFunction)
            plt.xlabel("Distance Along Beam")
            plt.ylabel("Deflection")
            plt.title("Shape of Beam excited at ω = " + str(w_max))
            plt.show()
        
        dynamic_amplification_factor[dex,:] = np.abs(solutionvector_orthogonal)
        dex += 1

    if normalize_DAF == True:
        dynamic_amplification_factor /= dynamic_amplification_factor[0,:]

    plt.figure()
    for i in range(mode_plot_min, mode_plot_max):
        if i == 0:
            plt.loglog((frequency_test_range), (dynamic_amplification_factor[:,i]), label="Fundamental")
        else:
            plt.loglog((frequency_test_range), (dynamic_amplification_factor[:,i]), label="Overtone #" + str(i))
    plt.legend()
    plt.xlabel("Angular Frequency")
    plt.ylabel("Maximum Amplitude")
    plt.title("Maximum Amplitude given Forcing Frequency")
    plt.show()

    np.savetxt('Dynamic_Amplification_Factors.csv', np.vstack([frequency_test_range, dynamic_amplification_factor.T]), delimiter=',', fmt='%f')

Dynamic_Amplification_Factor_Analysis(1, 38, 1000, 100, FlexuralRigidity, Density, DynamicExternalForceProfile, L, h, Cantilever=False, Pin_Pin=True, mode_plot_min = 0, mode_plot_max = 3, normalize_DAF=True)