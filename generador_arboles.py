"""""""""""""""""""
generador_arboles.py
--------------------
Genera arboles de expresión aleatorios para Programación Genética.

Métodos implementados:
  - Crecimiento (Grow)
  - Completo (Full)
  - Ramped Half-and-Half (RHH)

"""""""""""""""""""

import numpy as np
from nodo import (
    Nodo,
    TODOS_OPERADORES,
    OPERADORES_BINARIOS,
    OPERADORES_UNARIOS,
    ARIDAD,
)


class GeneradorArboles:
    """
    Genera arboles de expresion aleatorios.

    Parámetros
    ----------
    n_variables : int
        Número de variables de entrada (features) del dataset.
    prof_max    : int
        Profundidad máxima permitida al inicializar la población.
    rng         : np.random.Generator | None
        Generador de números aleatorios. Si None, se crea uno nuevo.
    rango_cte   : tuple
        Rango (min, max) para las constantes efímeras aleatorias.
    """

    def __init__(
        self,
        n_variables: int,
        prof_max: int = 4,
        rng: np.random.Generator = None,
        rango_cte: tuple = (-1.0, 1.0),
    ):
        self.n_variables = n_variables
        self.prof_max = prof_max
        self.rng = rng if rng is not None else np.random.default_rng()
        self.rango_cte = rango_cte

        # Terminales: "x_0", "x_1", ..., "x_{n-1}"  +  constante efimera (marcador)
        self._vars = [f"x_{i}" for i in range(n_variables)]

    # ─────────────────────────────────────────────────────────
    #  Terminal aleatorio
    # ─────────────────────────────────────────────────────────

    def _terminal_aleatorio(self) -> Nodo:
        """
        Devuelve un nodo terminal: variable de entrada o constante efimera.
        50 % de probabilidad para cada tipo.
        """
        if self.rng.random() < 0.5:
            # Variable de entrada
            var = self._vars[self.rng.integers(0, self.n_variables)]
            return Nodo(var)
        else:
            # Constante efimera aleatoria en [rango_cte[0], rango_cte[1]]
            cte = self.rng.uniform(*self.rango_cte)
            return Nodo(float(cte))

    # ─────────────────────────────────────────────────────────
    #  Operador aleatorio
    # ─────────────────────────────────────────────────────────

    def _operador_aleatorio(self) -> str:
        """Elige un operador uniformemente al azar del conjunto de funciones."""
        idx = self.rng.integers(0, len(TODOS_OPERADORES))
        return TODOS_OPERADORES[idx]

    # ─────────────────────────────────────────────────────────
    #  Metodo FULL (Completo)
    # ─────────────────────────────────────────────────────────

    def full(self, profundidad_actual: int = 0) -> Nodo:
        """
        Genera un árbol donde TODOS los caminos llegan exactamente a prof_max.
        Los nodos internos son siempre operadores; las hojas siempre terminales.

        Parámetros
        ----------
        profundidad_actual : int
            Profundidad del nodo que se está creando (raíz = 0).
        """
        if profundidad_actual >= self.prof_max:
            # Hoja forzada
            return self._terminal_aleatorio()

        op = self._operador_aleatorio()

        if op in OPERADORES_BINARIOS:
            return Nodo(
                op,
                izquierda=self.full(profundidad_actual + 1),
                derecha=self.full(profundidad_actual + 1),
            )
        else:  # unario
            return Nodo(
                op,
                izquierda=self.full(profundidad_actual + 1),
            )

    # ─────────────────────────────────────────────────────────
    #  Metodo GROW (Crecimiento)
    # ─────────────────────────────────────────────────────────

    def grow(self, profundidad_actual: int = 0) -> Nodo:
        """
        Genera un árbol donde cada nodo puede ser terminal u operador
        (siempre que no se haya alcanzado prof_max).
        Produce árboles con forma irregular/asimétrica.

        Parámetros
        ----------
        profundidad_actual : int
            Profundidad del nodo que se está creando (raíz = 0).
        """
        if profundidad_actual >= self.prof_max:
            return self._terminal_aleatorio()

        # Número de opciones: todos los operadores + todos los terminales
        n_ops = len(TODOS_OPERADORES)
        n_terms = self.n_variables + 1     # variables + constante efimera
        total = n_ops + n_terms

        eleccion = self.rng.integers(0, total)

        if eleccion < n_ops:
            # Nodo operador
            op = TODOS_OPERADORES[eleccion]
            if op in OPERADORES_BINARIOS:
                return Nodo(
                    op,
                    izquierda=self.grow(profundidad_actual + 1),
                    derecha=self.grow(profundidad_actual + 1),
                )
            else:  # unario
                return Nodo(
                    op,
                    izquierda=self.grow(profundidad_actual + 1),
                )
        else:
            # Terminal directo
            return self._terminal_aleatorio()

    # ─────────────────────────────────────────────────────────
    #  Método RAMPED HALF-AND-HALF
    # ─────────────────────────────────────────────────────────

    def ramped_half_and_half(self, tam_poblacion: int) -> list:
        """
        Genera una poblacion inicial usando Ramped Half-and-Half.

        El método divide la poblacion en grupos de igual tamaño,
        uno por cada profundidad desde 2 hasta prof_max.
        Dentro de cada grupo, la mitad se genera con Full y la otra con Grow.
        Esto asegura diversidad estructural en la poblacion inicial.

        Parámetros
        ----------
        tam_poblacion : int
            Número total de individuos a generar.

        Retorna
        -------
        list[Nodo]
            Lista de árboles generados.
        """
        poblacion = []

        # Profundidades disponibles: de 2 a prof_max  (inclusive)
        # Empezar en 2 evita árboles triviales de 1 nodo
        profundidades = list(range(2, self.prof_max + 1))
        n_niveles = len(profundidades)

        # Individuos por nivel (el resto se reparte entre los primeros niveles)
        base = tam_poblacion // n_niveles
        sobrante = tam_poblacion % n_niveles

        for i, prof in enumerate(profundidades):
            # Cuántos individuos corresponden a este nivel de profundidad
            n_este_nivel = base + (1 if i < sobrante else 0)

            mitad = n_este_nivel // 2
            resto = n_este_nivel % 2   # si es impar, un extra va a Grow

            # Guardar prof_max actual y ajustarlo para este nivel
            prof_max_original = self.prof_max
            self.prof_max = prof

            # ── Mitad Full ─────────────────────────────────
            for _ in range(mitad):
                arbol = self.full(profundidad_actual=0)
                poblacion.append(arbol)

            # ── Mitad Grow (+ resto si n_este_nivel es impar) ─
            for _ in range(mitad + resto):
                arbol = self.grow(profundidad_actual=0)
                poblacion.append(arbol)

            # Restaurar prof_max
            self.prof_max = prof_max_original

        return poblacion

    # ─────────────────────────────────────────────────────────
    #  Arbol aleatorio con profundidad maxima dada (para mutacion)
    # ─────────────────────────────────────────────────────────

    def nuevo_subarbol(self, prof_max_subarbol: int = 3) -> Nodo:
        """
        Genera un subarbol aleatorio pequeño (para mutacion de subarbol).
        Alterna aleatoriamente entre Full y Grow.

        Parámetros
        ----------
        prof_max_subarbol : int
            Profundidad maxima del subarbol nuevo.
        """
        prof_max_original = self.prof_max
        self.prof_max = prof_max_subarbol

        if self.rng.random() < 0.5:
            arbol = self.full(profundidad_actual=0)
        else:
            arbol = self.grow(profundidad_actual=0)

        self.prof_max = prof_max_original
        return arbol
