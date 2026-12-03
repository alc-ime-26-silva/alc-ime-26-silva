# EE 600200 - Algebra Linear Computacional (IME, 2026)
# Prova 2 - Questao 5
# Imagem espelhada de um vetor n-dimensional em um plano que passa pela origem
# Aluno: Itair Silva Rodrigues
#
# Ideia: o espelho mantem a parte de v que esta no plano (projecao p) e
# inverte a parte perpendicular (v - p). Assim:
#     v' = p - (v - p) = 2p - v

import math
import numpy as np

TOL = 1e-10  # tolerancia relativa para decidir se a e b sao paralelos


def produto_interno(x, y):
    """Produto interno x . y, feito com um laco."""
    soma = 0.0
    for i in range(len(x)):
        soma = soma + x[i] * y[i]
    return soma


def para_vetor(x, nome):
    """Aceita vetor coluna (n x 1), vetor 1D ou lista e devolve vetor 1D."""
    x = np.array(x, dtype=float)
    if x.ndim == 2 and x.shape[1] == 1:
        x = np.array([x[i, 0] for i in range(x.shape[0])])
    if x.ndim != 1:
        raise ValueError(f"O argumento {nome} deve ser um vetor coluna (n x 1).")
    return x


def imagem_espelhada(v, a, b):
    """
    Retorna a imagem espelhada do vetor v (n x 1) em um espelho situado no
    plano gerado pelos vetores a e b (n x 1), que passa pela origem.
    O resultado eh um vetor coluna n x 1.
    """
    v = para_vetor(v, "v")
    a = para_vetor(a, "a")
    b = para_vetor(b, "b")
    n = len(v)
    if len(a) != n or len(b) != n:
        raise ValueError("Os tres vetores devem ter a mesma dimensao n.")

    # 1) Gram-Schmidt: base ortonormal {u1, u2} do plano gerado por a e b
    norma_a = math.sqrt(produto_interno(a, a))
    if norma_a == 0.0:
        raise ValueError("O vetor a eh nulo e nao gera um plano com b.")
    u1 = np.array([a[i] / norma_a for i in range(n)])

    c = produto_interno(b, u1)                       # parte de b na direcao u1
    w = np.array([b[i] - c * u1[i] for i in range(n)])  # parte de b perpendicular a u1
    norma_w = math.sqrt(produto_interno(w, w))
    norma_b = math.sqrt(produto_interno(b, b))
    if norma_w <= TOL * norma_b or norma_b == 0.0:
        raise ValueError("Os vetores a e b sao paralelos (linearmente "
                         "dependentes) e nao geram um plano.")
    u2 = np.array([w[i] / norma_w for i in range(n)])

    # 2) projecao de v no plano: p = (v.u1) u1 + (v.u2) u2
    alfa = produto_interno(v, u1)
    beta = produto_interno(v, u2)
    p = [alfa * u1[i] + beta * u2[i] for i in range(n)]

    # 3) imagem espelhada: v' = 2p - v, devolvida como vetor coluna
    v_linha = np.zeros((n, 1))
    for i in range(n):
        v_linha[i, 0] = 2 * p[i] - v[i]
    return v_linha


def mostra(nome, x):
    """Imprime um vetor coluna em uma linha, com 4 casas decimais."""
    valores = [f"{x[i, 0] + 0.0:.4f}" for i in range(x.shape[0])]
    print(f"{nome} = [{', '.join(valores)}]^T")


if __name__ == "__main__":
    # Exemplo 1: espelho no plano x = y (gerado por (1,1,0) e (0,0,1)).
    # Esse espelho troca as coordenadas x e y: (3,1,2) -> (1,3,2)
    v = np.array([[3], [1], [2]])
    a = np.array([[1], [1], [0]])
    b = np.array([[0], [0], [1]])
    mostra("Exemplo 1: v'", imagem_espelhada(v, a, b))

    # Exemplo 2: espelho no plano xy, gerado por a e b NAO ortogonais.
    # Inverte so a coordenada z: (1,2,3) -> (1,2,-3)
    v = np.array([[1], [2], [3]])
    a = np.array([[1], [0], [0]])
    b = np.array([[1], [1], [0]])
    mostra("Exemplo 2: v'", imagem_espelhada(v, a, b))

    # Exemplo 3: n = 4. Plano gerado por e1 e e2: inverte x3 e x4
    v = np.array([[1], [2], [3], [4]])
    a = np.array([[1], [0], [0], [0]])
    b = np.array([[0], [1], [0], [0]])
    mostra("Exemplo 3: v'", imagem_espelhada(v, a, b))

    # Exemplo 4: a e b paralelos nao geram plano -> excecao
    try:
        imagem_espelhada([[1], [2], [3]], [[1], [1], [1]], [[2], [2], [2]])
    except ValueError as e:
        print("Exemplo 4: Excecao:", e)
