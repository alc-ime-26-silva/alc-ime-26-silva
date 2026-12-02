import numpy as np
from scipy.linalg import lu


def ludecomp(A):
    # Eliminacao de Gauss com pivoteamento parcial (Algoritmo 11.2 do Ford)
    # devolve L, U, P com P*A = L*U
    A = np.array(A, dtype=float)    # copia, para nao estragar a matriz original
    n = A.shape[0]
    L = np.eye(n)
    P = np.eye(n)
    trocas = 0

    for i in range(n - 1):
        # linha com o maior elemento (em modulo) da coluna i, da linha i para baixo
        k = np.argmax(np.abs(A[i:, i]))
        pivo = i + k

        if pivo != i:
            # troca as linhas i e pivo em A (so da coluna i em diante)
            A[[i, pivo], i:] = A[[pivo, i], i:]
            # troca as linhas inteiras em P
            P[[i, pivo], :] = P[[pivo, i], :]
            # troca as linhas de L, so nas colunas 0 ate i-1
            L[[i, pivo], :i] = L[[pivo, i], :i]
            trocas += 1

        # multiplicadores
        mult = A[i+1:, i] / A[i, i]
        # atualiza a submatriz de baixo
        A[i+1:, i+1:] = A[i+1:, i+1:] - np.outer(mult, A[i, i+1:])
        A[i+1:, i] = 0
        L[i+1:, i] = mult

    U = A
    return L, U, P, trocas


def compara(A, nome):
    print("=" * 50)
    print(nome)
    print("A =")
    print(A)

    L, U, P, trocas = ludecomp(A)
    Ps, Ls, Us = lu(A)    # SciPy devolve A = Ps*Ls*Us

    print("\nMeu algoritmo:  P*A = L*U")
    print("P =\n", P)
    print("L =\n", np.round(L, 4))
    print("U =\n", np.round(U, 4))
    print("numero de trocas de linha:", trocas)
    print("||P*A - L*U|| =", np.linalg.norm(P @ A - L @ U))

    print("\nSciPy:  A = Ps*Ls*Us")
    print("Ps =\n", Ps)
    print("||A - Ps*Ls*Us|| =", np.linalg.norm(A - Ps @ Ls @ Us))

    print("\nComparacao:")
    print("P do livro igual a Ps?      ", np.allclose(P, Ps))
    print("P do livro igual a Ps^T?    ", np.allclose(P, Ps.T))
    print("diferenca em L:", np.linalg.norm(L - Ls))
    print("diferenca em U:", np.linalg.norm(U - Us))
    print()


# matriz do exemplo da secao 11.5 do livro
A1 = np.array([[-1, -1, 0, 1],
               [-1,  1, 1, 0],
               [ 1,  1, 1, 1],
               [ 2,  0, 1, 0]], dtype=float)
compara(A1, "Teste 1: exemplo do livro (secao 11.5)")

# matriz aleatoria 6x6
np.random.seed(4)
A2 = np.round(np.random.uniform(-10, 10, (6, 6)), 2)
compara(A2, "Teste 2: matriz aleatoria 6x6")
