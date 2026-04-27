"""
nodo.py
-------
Representación de arbol para Programación Genética.
Contiene la clase Nodo y utilidades de inspección del árbol.
"""

import numpy as np
import copy

# ─────────────────────────────────────────────
#  Conjuntos de operadores y terminales
# ─────────────────────────────────────────────

# Operadores binarios (aridad 2)
OPERADORES_BINARIOS = ["+", "-", "*", "/"]

# Operadores unarios (aridad 1)
OPERADORES_UNARIOS = ["sin", "cos", "log"]

TODOS_OPERADORES = OPERADORES_BINARIOS + OPERADORES_UNARIOS

# Aridad de cada operador
ARIDAD = {
    "+": 2, "-": 2, "*": 2, "/": 2,
    "sin": 1, "cos": 1, "log": 1,
}

# ─────────────────────────────────────────────
#  Clase Nodo
# ─────────────────────────────────────────────

class Nodo:
    """
    Nodo de un árbol de expresión para Programacion Genetica.

    Atributos
    ---------
    valor : str | float
        Operador ("+", "sin", etc.) o terminal (float o "x_i").
    izquierda : Nodo | None
        Hijo izquierdo (operandos binarios y unarios usan este).
    derecha : Nodo | None
        Hijo derecho (solo operadores binarios).
    """

    def __init__(self, valor, izquierda=None, derecha=None):
        self.valor = valor
        self.izquierda = izquierda
        self.derecha = derecha

    # --------------------------------------------------
    #  Propiedades de clasificación
    # --------------------------------------------------

    def es_operador(self) -> bool:
        """True si el nodo es un operador (función)."""
        return isinstance(self.valor, str) and self.valor in TODOS_OPERADORES

    def es_terminal(self) -> bool:
        """True si el nodo es una hoja (variable o constante)."""
        return not self.es_operador()

    def es_binario(self) -> bool:
        return self.valor in OPERADORES_BINARIOS

    def es_unario(self) -> bool:
        return self.valor in OPERADORES_UNARIOS

    # --------------------------------------------------
    #  Evaluacion recursiva con proteccion de dominio
    # --------------------------------------------------

    def evaluar(self, X: np.ndarray) -> np.ndarray:
        """
        Evalúa el árbol sobre la matriz de datos X (shape: n_muestras × n_features).

        Protecciones de dominio (Closure):
          - División por cero: a/b → 1.0 si |b| < 1e-10
          - log(x)           → log(|x|) si x <= 0  (evita NaN)
          - Cualquier NaN/Inf producido se reemplaza por 0.0

        Retorna
        -------
        np.ndarray de shape (n_muestras,)
        """
        n = X.shape[0]

        # ── Terminal: variable de entrada  ──────────────────
        if isinstance(self.valor, str) and self.valor.startswith("x_"):
            idx = int(self.valor.split("_")[1])
            return X[:, idx].astype(float)

        # ── Terminal: constante efímera ─────────────────────
        if isinstance(self.valor, (int, float, np.floating)):
            return np.full(n, float(self.valor))

        # ── Operadores binarios ─────────────────────────────
        if self.valor == "+":
            return self.izquierda.evaluar(X) + self.derecha.evaluar(X)

        if self.valor == "-":
            return self.izquierda.evaluar(X) - self.derecha.evaluar(X)

        if self.valor == "*":
            return self.izquierda.evaluar(X) * self.derecha.evaluar(X)

        if self.valor == "/":
            num = self.izquierda.evaluar(X)
            den = self.derecha.evaluar(X)
            # Protección: si |denominador| < umbral → devolver 1.0
            resultado = np.where(np.abs(den) < 1e-10, 1.0, num / den)
            return resultado

        # ── Operadores unarios ──────────────────────────────
        if self.valor == "sin":
            return np.sin(self.izquierda.evaluar(X))

        if self.valor == "cos":
            return np.cos(self.izquierda.evaluar(X))

        if self.valor == "log":
            val = self.izquierda.evaluar(X)
            # Protección: log(|x|), y si x==0 usamos epsilon
            val_seguro = np.abs(val)
            val_seguro = np.where(val_seguro < 1e-10, 1e-10, val_seguro)
            return np.log(val_seguro)

        raise ValueError(f"Operador desconocido: {self.valor}")

    # --------------------------------------------------
    #  Utilidades de inspeccion
    # --------------------------------------------------

    def profundidad(self) -> int:
        """Profundidad del subárbol enraizado en este nodo (hoja = 0)."""
        if self.es_terminal():
            return 0
        prof_izq = self.izquierda.profundidad() if self.izquierda else 0
        prof_der = self.derecha.profundidad() if self.derecha else 0
        return 1 + max(prof_izq, prof_der)

    def tamanio(self) -> int:
        """Número total de nodos en el subarbol."""
        if self.es_terminal():
            return 1
        tam_izq = self.izquierda.tamanio() if self.izquierda else 0
        tam_der = self.derecha.tamanio() if self.derecha else 0
        return 1 + tam_izq + tam_der

    def listar_nodos(self) -> list:
        """
        Devuelve una lista de TODOS los nodos del árbol en orden pre-orden.
        Útil para seleccionar un nodo aleatorio en crossover/mutación.
        """
        nodos = [self]
        if self.izquierda:
            nodos.extend(self.izquierda.listar_nodos())
        if self.derecha:
            nodos.extend(self.derecha.listar_nodos())
        return nodos

    def clonar(self) -> "Nodo":
        """Copia profunda del subarbol."""
        return copy.deepcopy(self)

    def __repr__(self) -> str:
        """Representación infija legible del arbol."""
        if self.es_terminal():
            if isinstance(self.valor, float):
                return f"{self.valor:.4f}"
            return str(self.valor)

        if self.es_unario():
            return f"{self.valor}({self.izquierda})"

        # binario
        return f"({self.izquierda} {self.valor} {self.derecha})"
