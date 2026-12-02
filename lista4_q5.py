import numpy as np


def modqrgrsch(A):
    # Decomposicao QR por Gram-Schmidt modificado (Algoritmo 14.3 do Ford)
    # A (m x n) = Q (m x n, colunas ortonormais) * R (n x n, triangular superior)
    A = np.array(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))

    for i in range(n):
        Q[:, i] = A[:, i]
        for j in range(i):
            # no modificado o produto interno usa a coluna Q[:, i] ja atualizada
            R[j, i] = Q[:, j] @ Q[:, i]
            Q[:, i] = Q[:, i] - R[j, i] * Q[:, j]
        R[i, i] = np.linalg.norm(Q[:, i])
        Q[:, i] = Q[:, i] / R[i, i]

    return Q, R


# matriz do exercicio 14.15
A = np.array([[ 1,  9,  0,  5,  3, 2],
              [-6,  3,  8,  2, -8, 0],
              [ 3, 15, 23,  2,  1, 7],
              [ 3, 57, 35,  1,  7, 9],
              [ 3,  5,  6, 15, 55, 2],
              [33,  7,  5,  3,  5, 7]], dtype=float)

print("posto de A:", np.linalg.matrix_rank(A))

Q, R = modqrgrsch(A)
np.set_printoptions(precision=4, suppress=True, linewidth=120)

print("\nQ (base ortonormal das colunas de A) =")
print(Q)
print("\nR =")
print(R)

print("\nVerificacoes do meu algoritmo:")
print("||Q^T Q - I|| =", np.linalg.norm(Q.T @ Q - np.eye(6)))
print("||A - Q R||   =", np.linalg.norm(A - Q @ R))

# comparacao com o numpy
Qn, Rn = np.linalg.qr(A)
print("\nnumpy.linalg.qr:")
print("diagonal de R do numpy:", np.diag(Rn))
print("||Qn^T Qn - I|| =", np.linalg.norm(Qn.T @ Qn - np.eye(6)))
print("||A - Qn Rn||   =", np.linalg.norm(A - Qn @ Rn))

# o numpy pode devolver colunas com o sinal trocado (diagonal de R negativa)
# corrijo multiplicando por D = diag(sinais), ja que (Qn D)(D Rn) = Qn Rn
D = np.diag(np.sign(np.diag(Rn)))
Qn2 = Qn @ D
Rn2 = D @ Rn
print("\nDepois de acertar os sinais do numpy:")
print("||Q - Qn*D|| =", np.linalg.norm(Q - Qn2))
print("||R - D*Rn|| =", np.linalg.norm(R - Rn2))
