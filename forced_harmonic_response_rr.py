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
    return 1

def Dynamic_Amplification_Factor_Analysis(w_min, w_max, w_step_size, trial_function_count, FlexuralRigidity, Density, ForceProfile, L, h, Cantilever=True, Pin_Pin=False, mode_plot_min = 0, mode_plot_max = 3, normalize_DAF = True):
    # generate logarithmic range of frequency test
    frequency_test_range = np.logspace(np.log10(w_min), np.log10(w_max), w_step_size)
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

        FinalFunction = solutionvector[0] * BasisFunctions[0]
        for i in range(1, len(BasisFunctions)):
            FinalFunction += solutionvector[i] * BasisFunctions[i]
        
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

Dynamic_Amplification_Factor_Analysis(1, 250, 1000, 100, FlexuralRigidity, Density, DynamicExternalForceProfile, L, h, Cantilever=False, Pin_Pin=True, mode_plot_min = 0, mode_plot_max = 3, normalize_DAF=True)