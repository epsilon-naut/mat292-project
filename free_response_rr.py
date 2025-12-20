'''
Calculate the natural frequencies of an arbitrary beam and the corresponding beam shape

Analysis Parameters:    trial_function_count (how many test functions to use)
                        Cantilever = True, set "True" if you have a cantilevered beam
                        Pin_Pin = False, set "True" if you have a pin-pin beam
                        h = reciprocal of number of sampling points used along the length of the beam
Beam Parameters:        Flexural Rigidity (function representing EI given position)
                        Density (function representing linear density given position)
                        L (beam length)
                        (you can use any units you wish)
Plot Parameters:        mode_mlot_min (lowest number mode to be plotted on the deflection graph)
                        mode_plot_max (highest number mode to be plotted on the deflection graph)

The program will output
1. A plot of the angular frequency against the overtone # (with 0 as the fundamental)
2. A plot of the shapes of the requested modes of vibration
3. A csv of all the natural frequencies (starting from the fundamental)
'''


import numpy as np
import scipy
import matplotlib.pyplot as plt
L = 1 # length of the beam
h = 1 / 100000 # step size

# Flexural Rigidity of the beam given position x
def FlexuralRigidity(x):
    return (1 - x)**3
# Density of the beam given position X
def Density(x):
    return 1 - x

# Full Ritz
def Free_Frequency_Analysis(trial_function_count, FlexuralRigidity, Density, L, h, Cantilever = True, Pin_Pin = False, mode_plot_min = 0, mode_plot_max = 3):
    space = np.linspace(0.0, L, int(1 / h) )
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

    for i in range(BasisDimension):
        for j in range(BasisDimension):
            U[i][j] = np.trapezoid(FlexuralRigidity(space) * SecondDerivativeBasis[i] * SecondDerivativeBasis[j], space)
            K[i][j] = np.trapezoid(Density(space) * BasisFunctions[i] * BasisFunctions[j], space) 
    print("done making the matrices")
    eigenvalues, eigenvectors = scipy.linalg.eig(a=U, b=K, left=False, right=True)
    eigenvalues = np.real(eigenvalues)
    sorted_indecies = eigenvalues.argsort()
    eigenvalues = eigenvalues[sorted_indecies]
    np.savetxt('Frequencies.csv', np.sqrt(eigenvalues ), delimiter=',', fmt='%f')
    plt.figure()
    plt.plot(range(0, trial_function_count), np.sqrt(eigenvalues / eigenvalues[0]))
    plt.xlabel("Overtone #")
    plt.ylabel("Angular Frequency")
    plt.title("Angular Frequency given Overtone #")
    plt.figtext(horizontalalignment ="center",x=0.5,y=0.01,s="Abberant Estimates Expected for Large Frequencies", color=(0.5,0.5,0.5))
    plt.show()
    eigenvectors = eigenvectors[:, sorted_indecies]


    # plotting free vibration
    for t in range(mode_plot_min, mode_plot_max + 1):
        FinalFunction = eigenvectors[:,t][0] * BasisFunctions[0]
        for i in range(1, len(BasisFunctions)):
            FinalFunction += eigenvectors[:,t][i] * BasisFunctions[i]

        # additional code to print the 0-crossings of the beam shape
        print("Function #", t, "has 0 deflection at x values:")
        for i in range(len(space) - 1):
            if FinalFunction[i] > 0 and FinalFunction[i + 1] < 0:
                print((space[i] + space[i+1])/2)
            if FinalFunction[i] < 0 and FinalFunction[i + 1] > 0:
                print((space[i] + space[i+1])/2)

        # generate plots        
        if t == 0:
            plt.plot(space, FinalFunction * np.sign(FinalFunction[1]) / np.max(np.abs(FinalFunction)), color = ((t - mode_plot_min)/(1 + mode_plot_max - mode_plot_min), 0, 0), label = "Fundamental")
        else:
            plt.plot(space, FinalFunction * np.sign(FinalFunction[1]) / np.max(np.abs(FinalFunction)), color = ((t - mode_plot_min)/(1 + mode_plot_max - mode_plot_min), 0, 0), label = "Overtone #" + str(t))

    plt.legend()
    plt.xlabel("Distance along Beam")
    plt.ylabel("Deflection")
    plt.title("Calculated Natural Beam Shape")
    plt.show()

Free_Frequency_Analysis(10, FlexuralRigidity, Density, L, h, Cantilever = True, Pin_Pin = False, mode_plot_min = 0, mode_plot_max = 4)