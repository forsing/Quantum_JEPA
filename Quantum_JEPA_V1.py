# Quantum_JEPA 
# JEPA - Joint Embedding Predictive Architecture



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
==================================================================
Quantum JEPA V1
Joint Embedding Predictive Architecture
Quantum Context Encoder
Quantum Target Encoder
Fidelity Learning
Exact Global MAP
==================================================================

Loto 7/39

Python 3.11.13
Qiskit 1.4.4
Apple Silicon M1
16 GB RAM

Lokalna simulacija kvantnog kola.

Bez klasicnog ML regresora.
Bez klasifikatora.
Bez matrice tezina W.
Bez projekcije Statevector -> 7 x 39.
Bez slucajnog generisanja kombinacija.
Bez mesanja istorijskih redova.
Bez ogranicavanja zavrsnog treninga na poslednji prozor.
"""


import random
import math
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Pauli, Statevector
from qiskit.circuit.library import PauliEvolutionGate


random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FAJLOVI
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# ================================================================
# PODESAVANJA
# ================================================================

N = 39
K = 7

QUBITS = 6
DIM = 1 << QUBITS

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MEMORY_VALUES = (
    0.20,
    0.55,
    0.85,
)

DEPTH_VALUES = (
    12,
    24,
    36,
)

DETAILS = False
INTERNAL_CHECKS = True

EPS = 1.0e-14
ATOL = 1.0e-10

TOTAL_COMBINATIONS = math.comb(N, K)

LOG_COMBINATIONS = math.log(TOTAL_COMBINATIONS)


# ================================================================
# MATEMATICKA KONSTRUKCIJA TARGET ENCODERA
# ================================================================

"""
Za kombinaciju S koristimo indikator:

x_i(S) = 1 ako i pripada S
x_i(S) = 0 u suprotnom

Centrirani indikator:

v(S) = x(S) - K/N

Njegova kvadratna norma je:

K * (N-K) / N

Quantum target stanje:

T(S) = 1/N + a * v(S)

gde je:

a = sqrt((N-1)/(K*(N-K)))

Vazi:

||T(S)||^2 = 1

Za sve kombinacije zajedno vazi:

sum_S |T(S)><T(S)| = C(N,K)/N * I_N

Ovaj identitet daje egzaktnu normalizaciju
raspodele dobijene iz kvantnog preklapanja.

Preostalih 25 amplituda pripada pomocnom prostoru
kvantnog propagatora.
"""

TARGET_SCALE = math.sqrt(
    (N - 1.0) / (K * (N - K))
)

TARGET_BASE = (
    1.0 / N
    - TARGET_SCALE * K / N
)


# ================================================================
# STRUKTURE PODATAKA
# ================================================================

@dataclass(frozen=True)
class Configuration:

    memory: float
    depth: int


@dataclass(frozen=True)
class Rotation:

    label: str
    angle: float


@dataclass
class Candidate:

    combination: tuple
    fidelity: float
    probability: float
    log_probability: float


@dataclass
class Result:

    path: Path
    configuration: Configuration
    validation_nll: float
    test_nll: float
    prediction: Candidate
    state: np.ndarray
    history_size: int
    last_draw: tuple
    active_mass: float


# ================================================================
# POMOCNE FUNKCIJE
# ================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def real_array(values, name):

    values = np.asarray(values)

    if np.iscomplexobj(values):

        if np.max(np.abs(values.imag)) > ATOL:
            raise RuntimeError(
                f"{name}: neocekivane imaginarne amplitude."
            )

        values = values.real

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(values)):
        raise RuntimeError(
            f"{name}: neispravne numericke vrednosti."
        )

    return values


def normalize_vector(vector):

    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    norm = np.linalg.norm(vector)

    if not np.isfinite(norm) or norm <= EPS:
        raise RuntimeError(
            "Kvantno stanje ima neispravnu normu."
        )

    return vector / norm


def check_state(state):

    state = np.asarray(state)

    require(
        state.shape == (DIM,),
        "Pogresna dimenzija kvantnog stanja."
    )

    require(
        np.all(np.isfinite(state)),
        "Kvantno stanje sadrzi neispravne amplitude."
    )

    norm = float(
        np.vdot(state, state).real
    )

    require(
        abs(norm - 1.0) < 1.0e-8,
        "Kvantno stanje nije normalizovano."
    )


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(value)
        for value in combination
    )

    if not values:
        return 0

    longest = 1
    current = 1

    for previous, current_value in zip(
        values[:-1],
        values[1:],
    ):

        if current_value == previous + 1:
            current += 1
        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(combination):

    require(
        len(combination) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        all(
            1 <= int(value) <= N
            for value in combination
        ),
        "NEXT sadrzi broj van opsega."
    )

    require(
        maximum_run(combination) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# ================================================================
# UCITAVANJE CSV
# ================================================================

def load_csv(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"Nedostaje CSV: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = (
                line.replace(";", " ")
                .replace(",", " ")
                .replace("\t", " ")
                .replace('"', "")
            )

            tokens = line.split()

            if len(tokens) != K:
                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva, "
                    f"pronadjeno {len(tokens)}."
                )

            try:

                numbers = tuple(
                    int(token)
                    for token in tokens
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            if len(set(numbers)) != K:
                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N:
                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj van opsega 1-39."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    if len(draws) < 100:
        raise ValueError(
            f"{path.name}: nedovoljno istorijskih kola."
        )

    return draws


# ================================================================
# QUANTUM TARGET ENCODER
# ================================================================

class QuantumTargetEncoder:

    def __init__(self):

        self.scale = TARGET_SCALE
        self.base = TARGET_BASE

    def encode_one(self, combination):

        indices = np.asarray(
            combination,
            dtype=np.int64,
        ) - 1

        state = np.zeros(
            DIM,
            dtype=np.float64,
        )

        state[:N] = self.base

        state[indices] += self.scale

        check_state(state)

        return state

    def encode_history(self, draws):

        count = len(draws)

        states = np.zeros(
            (count, DIM),
            dtype=np.float64,
        )

        states[:, :N] = self.base

        row_indices = np.arange(
            count,
            dtype=np.int64,
        )[:, None]

        states[
            row_indices,
            draws - 1,
        ] += self.scale

        norms = np.einsum(
            "ij,ij->i",
            states,
            states,
            optimize=False,
        )

        require(
            np.allclose(
                norms,
                1.0,
                atol=ATOL,
                rtol=0.0,
            ),
            "Target Encoder nije normalizovan."
        )

        return states

    def quantum_state(self, combination):

        amplitudes = self.encode_one(
            combination
        )

        circuit = QuantumCircuit(
            QUBITS
        )

        circuit.initialize(
            amplitudes,
            range(QUBITS),
        )

        state = Statevector.from_instruction(
            circuit
        )

        return state


# ================================================================
# QUANTUM CONTEXT ENCODER
# ================================================================

"""
Kontekst predstavlja kvantnu memoriju ranijih kola.

C_t = Normalize(T_t + rho * U_memory * C_(t-1))

T_t predstavlja poslednje poznato kolo.

U_memory je Qiskit kvantno kolo.

rho kontrolise doprinos ranijih stanja.

Normalizacija i koherentno sabiranje simuliraju se
klasicnom aritmetikom amplituda.

Ova operacija ukljucuje pripremu novog stanja.
Nije predstavljena kao zatvorena unitarna evolucija.

Predikcija kola t+1 koristi iskljucivo C_t.
"""


def build_memory_circuit():

    circuit = QuantumCircuit(
        QUBITS,
        name="ContextMemory",
    )

    for qubit in range(QUBITS):

        angle = (
            math.pi
            * (qubit + 1)
            / 23.0
        )

        circuit.ry(
            angle,
            qubit,
        )

    for qubit in range(QUBITS - 1):

        circuit.cx(
            qubit,
            qubit + 1,
        )

    circuit.cx(
        QUBITS - 1,
        0,
    )

    for qubit in range(
        QUBITS - 1,
        -1,
        -1,
    ):

        angle = (
            -math.pi
            * (QUBITS - qubit)
            / 29.0
        )

        circuit.ry(
            angle,
            qubit,
        )

    circuit.cz(0, 3)
    circuit.cz(1, 4)
    circuit.cz(2, 5)

    return circuit


class QuantumContextEncoder:

    def __init__(self):

        self.circuit = build_memory_circuit()

        self.operator = real_array(
            Operator(
                self.circuit
            ).data,
            "Context operator",
        )

        identity = np.eye(
            DIM,
            dtype=np.float64,
        )

        require(
            np.allclose(
                self.operator.T @ self.operator,
                identity,
                atol=ATOL,
                rtol=0.0,
            ),
            "Context operator nije unitaran."
        )

    def encode_history(
        self,
        targets,
        memory,
    ):

        require(
            0.0 <= memory < 1.0,
            "Neispravan parametar kvantne memorije."
        )

        contexts = np.empty_like(
            targets
        )

        contexts[0] = targets[0]

        for index in range(
            1,
            len(targets),
        ):

            previous = contexts[
                index - 1
            ]

            evolved = np.einsum(
                "ij,j->i",
                self.operator,
                previous,
                optimize=False,
            )

            context = (
                targets[index]
                + memory * evolved
            )

            contexts[index] = (
                normalize_vector(context)
            )

        norms = np.einsum(
            "ij,ij->i",
            contexts,
            contexts,
            optimize=False,
        )

        require(
            np.allclose(
                norms,
                1.0,
                atol=1.0e-9,
                rtol=0.0,
            ),
            "Context Encoder nije normalizovan."
        )

        return contexts


# ================================================================
# PAULI GENERATORI
# ================================================================

"""
Koristimo Pauli proizvode sa tacno jednim Y.

P = P_d tensor ... tensor P_0

Za neparan broj Y operatora:

A = -iP

je realan antisimetrican operator.

Vazi:

A^T = -A
A^2 = -I

Kvantna rotacija:

U(theta) = exp(-i theta P / 2)

U(theta) = cos(theta/2) I
           + sin(theta/2) A

Time se cuvaju realne amplitude i norma.

Qiskit PauliEvolutionGate realizuje isti propagator.
"""


def make_pauli_label(operations):

    symbols = [
        "I"
        for _ in range(QUBITS)
    ]

    for qubit, operation in operations:

        symbols[
            QUBITS - 1 - qubit
        ] = operation

    return "".join(symbols)


def build_generator_labels():

    labels = []

    # Lokalne Y rotacije.

    for qubit in range(QUBITS):

        labels.append(
            make_pauli_label(
                (
                    (qubit, "Y"),
                )
            )
        )

    # Dvokubitne interakcije YX.

    for qubit in range(QUBITS):

        neighbour = (
            qubit + 1
        ) % QUBITS

        labels.append(
            make_pauli_label(
                (
                    (qubit, "Y"),
                    (neighbour, "X"),
                )
            )
        )

    # Dvokubitne interakcije YZ.

    for qubit in range(QUBITS):

        neighbour = (
            qubit + 2
        ) % QUBITS

        labels.append(
            make_pauli_label(
                (
                    (qubit, "Y"),
                    (neighbour, "Z"),
                )
            )
        )

    # Interakcije udaljenih kubita.

    for qubit in range(QUBITS):

        neighbour = (
            qubit + 3
        ) % QUBITS

        labels.append(
            make_pauli_label(
                (
                    (qubit, "Y"),
                    (neighbour, "X"),
                )
            )
        )

    # Trokubitne interakcije YXZ.

    for qubit in range(QUBITS):

        labels.append(
            make_pauli_label(
                (
                    (qubit, "Y"),
                    ((qubit + 1) % QUBITS, "X"),
                    ((qubit + 3) % QUBITS, "Z"),
                )
            )
        )

    # Trokubitne interakcije YZZ.

    for qubit in range(QUBITS):

        labels.append(
            make_pauli_label(
                (
                    (qubit, "Y"),
                    ((qubit + 2) % QUBITS, "Z"),
                    ((qubit + 5) % QUBITS, "Z"),
                )
            )
        )

    require(
        len(labels) == len(set(labels)),
        "Duplirani Pauli generatori."
    )

    return tuple(labels)


class QuantumGenerator:

    def __init__(self, label):

        self.label = label

        pauli = Pauli(label)

        generator = real_array(
            -1j * pauli.to_matrix(),
            "Pauli generator",
        )

        identity = np.eye(
            DIM,
            dtype=np.float64,
        )

        require(
            np.allclose(
                generator.T,
                -generator,
                atol=ATOL,
            ),
            "Generator nije antisimetrican."
        )

        require(
            np.allclose(
                generator @ generator,
                -identity,
                atol=ATOL,
            ),
            "Generator nema kvadrat -I."
        )

        self.indices = np.argmax(
            np.abs(generator),
            axis=1,
        )

        self.signs = generator[
            np.arange(DIM),
            self.indices,
        ]

        require(
            np.allclose(
                np.abs(self.signs),
                1.0,
                atol=ATOL,
            ),
            "Neispravna Pauli permutacija."
        )

        require(
            len(np.unique(self.indices)) == DIM,
            "Neispravni indeksi Pauli generatora."
        )

    def apply_batch(self, states):

        return (
            states[:, self.indices]
            * self.signs[None, :]
        )

    def apply_one(self, state):

        return (
            state[self.indices]
            * self.signs
        )


# ================================================================
# QUANTUM JEPA FIDELITY LEARNING
# ================================================================

"""
JEPA uci predvidjanje latentnog stanja.

Za istorijski prelaz t -> t+1:

context = C_t
target  = T_(t+1)

Predictor:

psi_t = U(theta) C_t

Fidelity:

F_t = |<T_(t+1)|psi_t>|^2

Cilj ucenja:

maksimizacija prosecne fidelity.

Za novu Pauli rotaciju:

psi' = cos(theta/2) psi
       + sin(theta/2) A psi

a_t = <target_t|psi_t>
b_t = <target_t|A psi_t>

Prosecna fidelity ima oblik:

F(theta) =
    (A0+B0)/2
    + (A0-B0)/2 * cos(theta)
    + C0 * sin(theta)

A0 = mean(a_t^2)
B0 = mean(b_t^2)
C0 = mean(a_t*b_t)

Optimalan ugao jedne rotacije:

theta = atan2(2*C0, A0-B0)

Ugao se dobija analiticki.

Nema klasicnog regresora.
Nema numerickog gradijenta.
Nema L-BFGS-B.
Nema Ridge modela.

Ucenje je slojevito.
Svaka nova rotacija optimizuje trenutnu fidelity.
To nije tvrdnja o globalnom optimumu svih uglova.
"""


def row_inner(left, right):

    return np.einsum(
        "ij,ij->i",
        left,
        right,
        optimize=False,
    )


def mean_fidelity(states, targets):

    overlaps = row_inner(
        states,
        targets,
    )

    return float(
        np.mean(
            overlaps * overlaps
        )
    )


def optimal_rotation(
    states,
    targets,
    generator,
):

    transformed = generator.apply_batch(
        states
    )

    a = row_inner(
        targets,
        states,
    )

    b = row_inner(
        targets,
        transformed,
    )

    aa = float(
        np.mean(a * a)
    )

    bb = float(
        np.mean(b * b)
    )

    ab = float(
        np.mean(a * b)
    )

    difference = aa - bb

    if (
        abs(difference) <= EPS
        and abs(ab) <= EPS
    ):

        angle = 0.0

    else:

        angle = math.atan2(
            2.0 * ab,
            difference,
        )

    cosine = math.cos(
        angle / 2.0
    )

    sine = math.sin(
        angle / 2.0
    )

    updated = (
        cosine * states
        + sine * transformed
    )

    expected_fidelity = 0.5 * (
        aa
        + bb
        + math.hypot(
            difference,
            2.0 * ab,
        )
    )

    actual_fidelity = mean_fidelity(
        updated,
        targets,
    )

    require(
        abs(
            actual_fidelity
            - expected_fidelity
        ) < 1.0e-9,
        "Analiticka fidelity nije saglasna sa evolucijom."
    )

    require(
        actual_fidelity + 1.0e-11 >= aa,
        "Rotacija je smanjila trening fidelity."
    )

    return (
        angle,
        updated,
        actual_fidelity,
    )


# ================================================================
# QISKIT PREDICTOR
# ================================================================

def build_predictor_circuit(rotations):

    circuit = QuantumCircuit(
        QUBITS,
        name="JEPA_Predictor",
    )

    for rotation in rotations:

        if abs(rotation.angle) <= EPS:
            continue

        gate = PauliEvolutionGate(
            Pauli(rotation.label),
            time=rotation.angle / 2.0,
        )

        circuit.append(
            gate,
            range(QUBITS),
        )

    return circuit


class QuantumJEPAPredictor:

    def __init__(self, rotations):

        self.rotations = tuple(
            rotations
        )

        self.circuit = (
            build_predictor_circuit(
                self.rotations
            )
        )

        self.operator = real_array(
            Operator(
                self.circuit
            ).data,
            "JEPA predictor",
        )

        require(
            np.allclose(
                self.operator.T @ self.operator,
                np.eye(DIM),
                atol=1.0e-9,
                rtol=0.0,
            ),
            "JEPA propagator nije unitaran."
        )

    def predict_batch(self, contexts):

        # Qiskit operator primenjen na sva stanja.
        # Nema klasickog izlaznog ML sloja.

        predictions = (
            contexts
            @ self.operator.T
        )

        predictions = real_array(
            predictions,
            "Batch prediction",
        )

        norms = row_inner(
            predictions,
            predictions,
        )

        require(
            np.allclose(
                norms,
                1.0,
                atol=1.0e-8,
                rtol=0.0,
            ),
            "Batch predikcije nisu normalizovane."
        )

        return predictions

    def predict_one(self, context):

        check_state(context)

        # Stvarna NEXT predikcija kroz Qiskit.

        input_state = Statevector(
            np.asarray(
                context,
                dtype=np.complex128,
            )
        )

        quantum_prediction = (
            input_state.evolve(
                self.circuit
            )
        )

        prediction = real_array(
            quantum_prediction.data,
            "NEXT Qiskit prediction",
        )

        check_state(
            prediction
        )

        reference = (
            self.operator
            @ context
        )

        require(
            np.allclose(
                prediction,
                reference,
                atol=1.0e-9,
                rtol=0.0,
            ),
            "Qiskit i Operator daju razlicite predikcije."
        )

        return prediction


# ================================================================
# TRENING KVANTNOG PREDIKTORA
# ================================================================

class QuantumJEPATrainer:

    def __init__(self):

        labels = (
            build_generator_labels()
        )

        self.generators = tuple(
            QuantumGenerator(label)
            for label in labels
        )

    def fit_checkpoints(
        self,
        contexts,
        targets,
        depths,
    ):

        require(
            contexts.shape == targets.shape,
            "Context i Target nemaju iste dimenzije."
        )

        require(
            len(contexts) > 0,
            "Prazan trening skup."
        )

        depths = tuple(
            sorted(
                set(
                    int(depth)
                    for depth in depths
                )
            )
        )

        require(
            len(depths) > 0
            and min(depths) >= 1,
            "Neispravna dubina prediktora."
        )

        states = np.array(
            contexts,
            dtype=np.float64,
            copy=True,
        )

        rotations = []

        checkpoints = {}

        previous_fidelity = mean_fidelity(
            states,
            targets,
        )

        for step in range(
            1,
            max(depths) + 1,
        ):

            generator = self.generators[
                (step - 1)
                % len(self.generators)
            ]

            angle, states, fidelity = (
                optimal_rotation(
                    states,
                    targets,
                    generator,
                )
            )

            rotations.append(
                Rotation(
                    generator.label,
                    angle,
                )
            )

            require(
                fidelity + 1.0e-10
                >= previous_fidelity,
                "Fidelity treninga nije monotona."
            )

            previous_fidelity = fidelity

            if step in depths:

                predictor = (
                    QuantumJEPAPredictor(
                        rotations
                    )
                )

                # Direktna provera propagatora na
                # reprezentativnim trening stanjima.

                sample_size = min(
                    8,
                    len(contexts),
                )

                reference = (
                    predictor.predict_batch(
                        contexts[:sample_size]
                    )
                )

                require(
                    np.allclose(
                        reference,
                        states[:sample_size],
                        atol=1.0e-8,
                        rtol=0.0,
                    ),
                    "Trening i Qiskit propagator nisu saglasni."
                )

                checkpoints[step] = (
                    predictor
                )

        return checkpoints

    def fit(
        self,
        contexts,
        targets,
        depth,
    ):

        checkpoints = (
            self.fit_checkpoints(
                contexts,
                targets,
                (depth,),
            )
        )

        return checkpoints[depth]


# ================================================================
# EGZAKTNA RASPODELA KOMBINACIJA
# ================================================================

"""
Za kvantno predvidjeno stanje psi:

F(S) = |<T(S)|psi>|^2

Suma preko svih C(39,7) kombinacija:

Z = C(39,7)/39 * sum_i=1..39 |psi_i|^2

Raspodela:

P(S|context) = F(S) / Z

Pomocne amplitude 40..64 mogu uticati
na rezultat kroz kvantne interakcije.

Za dekodiranje se koristi aktivni prostor 1..39.

Normalizacija obuhvata sve kombinacije 7/39.

Ogranicenje od najvise cetiri uzastopna broja
primenjuje se na dozvoljeni NEXT maksimum.

Istorijska kola ostaju nepromenjena.
"""


def active_probability_mass(state):

    active = state[:N]

    mass = float(
        np.vdot(
            active,
            active,
        ).real
    )

    if not np.isfinite(mass):
        raise RuntimeError(
            "Neispravna aktivna masa."
        )

    if mass <= EPS:
        raise RuntimeError(
            "Predikcija nema aktivne amplitude."
        )

    return mass


def distribution_normalizer(state):

    mass = active_probability_mass(
        state
    )

    return (
        TOTAL_COMBINATIONS
        * mass
        / N
    )


def fidelity_of_combination(
    state,
    combination,
):

    indices = np.asarray(
        combination,
        dtype=np.int64,
    ) - 1

    active = state[:N]

    overlap = (
        TARGET_BASE
        * np.sum(active)
        + TARGET_SCALE
        * np.sum(active[indices])
    )

    return float(
        abs(overlap) ** 2
    )


def probability_of_combination(
    state,
    combination,
):

    fidelity = (
        fidelity_of_combination(
            state,
            combination,
        )
    )

    normalizer = (
        distribution_normalizer(
            state
        )
    )

    probability = (
        fidelity / normalizer
    )

    require(
        0.0 <= probability <= 1.0 + ATOL,
        "Neispravna verovatnoca kombinacije."
    )

    return probability


# ================================================================
# NEGATIVE LOG LIKELIHOOD
# ================================================================

def evaluate_nll(
    predictions,
    targets,
):

    require(
        predictions.shape == targets.shape,
        "Pogresne dimenzije NLL ulaza."
    )

    require(
        len(predictions) > 0,
        "Prazan skup za NLL."
    )

    overlaps = row_inner(
        predictions,
        targets,
    )

    fidelity = (
        overlaps * overlaps
    )

    active = predictions[:, :N]

    active_mass = row_inner(
        active,
        active,
    )

    require(
        np.all(active_mass > EPS),
        "NLL: aktivna masa je nula."
    )

    require(
        np.all(np.isfinite(fidelity)),
        "NLL: neispravna fidelity."
    )

    if np.any(fidelity <= 0.0):
        return math.inf

    log_normalizer = (
        LOG_COMBINATIONS
        - math.log(N)
        + np.log(active_mass)
    )

    losses = (
        log_normalizer
        - np.log(fidelity)
    )

    require(
        np.all(np.isfinite(losses)),
        "NLL nije konacan."
    )

    return float(
        np.mean(losses)
    )


# ================================================================
# EGZAKTNI GLOBALNI MAP
# ================================================================

"""
Target preklapanje za realne amplitude:

L(S) = b + a * sum_{i u S} psi_i

F(S) = L(S)^2

Maksimum kvadrata realnog izraza mora biti
na jednom od dva ekstrema:

1. Najveca moguca vrednost L(S).
2. Najmanja moguca vrednost L(S).

Oba ekstrema dobijamo dinamickim programiranjem.

DP stanje:

broj vec odabranih brojeva
duzina poslednjeg uzastopnog niza

Prelazi:

- preskoci broj
- uzmi broj

Maksimalno cetiri uzastopna broja.

Nema slucajne pretrage.
Nema naknadne zamene brojeva.
Nema naknadnog uklanjanja duplikata.
"""


def extreme_subset(
    values,
    count,
    max_run,
    maximize=True,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    size = len(values)

    require(
        0 <= count <= size,
        "Neispravan broj elemenata u DP."
    )

    require(
        max_run >= 1,
        "Neispravno ogranicenje uzastopnih brojeva."
    )

    if not maximize:
        values = -values

    scores = np.full(
        (count + 1, max_run + 1),
        -np.inf,
        dtype=np.float64,
    )

    scores[0, 0] = 0.0

    paths = {
        (0, 0): ()
    }

    for index in range(size):

        new_scores = np.full_like(
            scores,
            -np.inf,
        )

        new_paths = {}

        number = index + 1

        for (selected, run), path in paths.items():

            current_score = scores[
                selected,
                run,
            ]

            # ----------------------------------------------------
            # Preskakanje trenutnog broja.
            # ----------------------------------------------------

            skip_key = (
                selected,
                0,
            )

            old_skip = new_scores[
                skip_key
            ]

            if (
                current_score > old_skip
                or (
                    current_score == old_skip
                    and (
                        skip_key not in new_paths
                        or path < new_paths[skip_key]
                    )
                )
            ):

                new_scores[
                    skip_key
                ] = current_score

                new_paths[
                    skip_key
                ] = path

            # ----------------------------------------------------
            # Izbor trenutnog broja.
            # ----------------------------------------------------

            if (
                selected < count
                and run < max_run
            ):

                take_key = (
                    selected + 1,
                    run + 1,
                )

                take_score = (
                    current_score
                    + values[index]
                )

                take_path = (
                    path + (number,)
                )

                old_take = new_scores[
                    take_key
                ]

                if (
                    take_score > old_take
                    or (
                        take_score == old_take
                        and (
                            take_key not in new_paths
                            or take_path < new_paths[take_key]
                        )
                    )
                ):

                    new_scores[
                        take_key
                    ] = take_score

                    new_paths[
                        take_key
                    ] = take_path

        scores = new_scores
        paths = new_paths

    best_score = -np.inf
    best_path = None

    for run in range(
        max_run + 1
    ):

        key = (
            count,
            run,
        )

        if key not in paths:
            continue

        score = scores[key]
        path = paths[key]

        if (
            score > best_score
            or (
                score == best_score
                and (
                    best_path is None
                    or path < best_path
                )
            )
        ):

            best_score = score
            best_path = path

    require(
        best_path is not None,
        "Nema dozvoljene kombinacije."
    )

    if not maximize:
        best_score = -best_score

    return (
        best_path,
        float(best_score),
    )


def exact_global_map(state):

    check_state(state)

    active = real_array(
        state[:N],
        "MAP active state",
    )

    maximum_set, maximum_sum = (
        extreme_subset(
            active,
            K,
            MAX_RUN,
            maximize=True,
        )
    )

    minimum_set, minimum_sum = (
        extreme_subset(
            active,
            K,
            MAX_RUN,
            maximize=False,
        )
    )

    constant = (
        TARGET_BASE
        * float(np.sum(active))
    )

    maximum_overlap = (
        constant
        + TARGET_SCALE
        * maximum_sum
    )

    minimum_overlap = (
        constant
        + TARGET_SCALE
        * minimum_sum
    )

    maximum_score = (
        maximum_overlap ** 2
    )

    minimum_score = (
        minimum_overlap ** 2
    )

    if maximum_score > minimum_score:

        combination = maximum_set

    elif minimum_score > maximum_score:

        combination = minimum_set

    else:

        combination = min(
            maximum_set,
            minimum_set,
        )

    verify_combination(
        combination
    )

    fidelity = (
        fidelity_of_combination(
            state,
            combination,
        )
    )

    require(
        abs(
            fidelity
            - max(
                maximum_score,
                minimum_score,
            )
        ) < 1.0e-9,
        "Globalni MAP nije saglasan sa fidelity."
    )

    probability = (
        probability_of_combination(
            state,
            combination,
        )
    )

    require(
        probability > 0.0,
        "NEXT verovatnoca je nula."
    )

    return Candidate(
        combination=combination,
        fidelity=fidelity,
        probability=probability,
        log_probability=math.log(
            probability
        ),
    )


# ================================================================
# HRONOLOSKA PODELA
# ================================================================

def chronological_split(
    transition_count,
):

    train_end = int(
        transition_count
        * TRAIN_RATIO
    )

    validation_end = int(
        transition_count
        * (
            TRAIN_RATIO
            + VALID_RATIO
        )
    )

    require(
        0 < train_end
        < validation_end
        < transition_count,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end,
    )


# ================================================================
# IZBOR KONFIGURACIJE
# ================================================================

def select_configuration(
    targets,
    context_encoder,
    trainer,
    train_end,
    validation_end,
):

    best_configuration = None
    best_nll = math.inf

    # Za validaciju se koriste samo stanja
    # do kraja validacionog perioda.

    available_targets = targets[
        :validation_end + 1
    ]

    for memory in MEMORY_VALUES:

        contexts = (
            context_encoder.encode_history(
                available_targets,
                memory,
            )
        )

        train_contexts = contexts[
            :train_end
        ]

        train_targets = targets[
            1:train_end + 1
        ]

        validation_contexts = contexts[
            train_end:validation_end
        ]

        validation_targets = targets[
            train_end + 1:validation_end + 1
        ]

        predictors = (
            trainer.fit_checkpoints(
                train_contexts,
                train_targets,
                DEPTH_VALUES,
            )
        )

        for depth in DEPTH_VALUES:

            predictor = predictors[
                depth
            ]

            predictions = (
                predictor.predict_batch(
                    validation_contexts
                )
            )

            nll = evaluate_nll(
                predictions,
                validation_targets,
            )

            if DETAILS:

                print(
                    f"MEMORY {memory:.2f} | "
                    f"DEPTH {depth:02d} | "
                    f"VAL NLL {nll:.8f}"
                )

            if nll < best_nll:

                best_nll = nll

                best_configuration = (
                    Configuration(
                        memory=memory,
                        depth=depth,
                    )
                )

    require(
        best_configuration is not None,
        "Nijedna konfiguracija nema konacan NLL."
    )

    return (
        best_configuration,
        best_nll,
    )


# ================================================================
# NEZAVISNI TEST
# ================================================================

def independent_test(
    targets,
    contexts,
    trainer,
    configuration,
    validation_end,
):

    # Test nije ucestvovao u izboru parametara.

    training_contexts = contexts[
        :validation_end
    ]

    training_targets = targets[
        1:validation_end + 1
    ]

    test_contexts = contexts[
        validation_end:-1
    ]

    test_targets = targets[
        validation_end + 1:
    ]

    predictor = trainer.fit(
        training_contexts,
        training_targets,
        configuration.depth,
    )

    predictions = (
        predictor.predict_batch(
            test_contexts
        )
    )

    test_nll = evaluate_nll(
        predictions,
        test_targets,
    )

    return test_nll


# ================================================================
# ZAVRSNI TRENING I NEXT
# ================================================================

def final_prediction(
    targets,
    contexts,
    trainer,
    configuration,
):

    # Svi dostupni istorijski prelazi.

    training_contexts = contexts[
        :-1
    ]

    training_targets = targets[
        1:
    ]

    require(
        len(training_contexts)
        == len(targets) - 1,
        "Zavrsni trening ne koristi sve prelaze."
    )

    predictor = trainer.fit(
        training_contexts,
        training_targets,
        configuration.depth,
    )

    # Poslednje poznato stanje istorije.

    last_context = contexts[-1]

    # Qiskit direktno proizvodi NEXT amplitude.

    next_state = (
        predictor.predict_one(
            last_context
        )
    )

    prediction = (
        exact_global_map(
            next_state
        )
    )

    # Direktna Qiskit provera preklapanja.

    encoder = QuantumTargetEncoder()

    target_state = encoder.quantum_state(
        prediction.combination
    )

    predicted_state = Statevector(
        np.asarray(
            next_state,
            dtype=np.complex128,
        )
    )

    qiskit_overlap = (
        target_state.inner(
            predicted_state
        )
    )

    qiskit_fidelity = float(
        abs(qiskit_overlap) ** 2
    )

    require(
        abs(
            qiskit_fidelity
            - prediction.fidelity
        ) < 1.0e-9,
        "Qiskit i MAP fidelity nisu saglasni."
    )

    if DETAILS:

        print(
            f"QISKIT DEPTH | "
            f"{predictor.circuit.depth()}"
        )

        print(
            f"FIDELITY     | "
            f"{prediction.fidelity:.12f}"
        )

        print(
            f"ACTIVE MASS  | "
            f"{active_probability_mass(next_state):.12f}"
        )

        print(
            f"P(NEXT)      | "
            f"{prediction.probability:.12e}"
        )

    return (
        prediction,
        next_state,
    )


# ================================================================
# INTERNA PROVERA TARGET ENCODERA
# ================================================================

def check_target_encoder():

    encoder = QuantumTargetEncoder()

    test_combinations = (
        (1, 2, 3, 4, 5, 6, 7),
        (33, 34, 35, 36, 37, 38, 39),
        (1, 7, 13, 19, 25, 31, 39),
        (2, 8, 14, 20, 26, 32, 38),
    )

    for combination in test_combinations:

        state = encoder.encode_one(
            combination
        )

        quantum_state = (
            encoder.quantum_state(
                combination
            )
        )

        fidelity = float(
            abs(
                np.vdot(
                    state,
                    quantum_state.data,
                )
            ) ** 2
        )

        require(
            abs(fidelity - 1.0) < 1.0e-9,
            "Target state i Qiskit nisu saglasni."
        )

        self_fidelity = (
            fidelity_of_combination(
                state,
                combination,
            )
        )

        require(
            abs(
                self_fidelity - 1.0
            ) < ATOL,
            "Target self-fidelity nije jedan."
        )


# ================================================================
# INTERNA PROVERA NORMALIZACIJE
# ================================================================

def check_exact_normalization():

    # Manji prostor dozvoljava potpunu enumeraciju.

    small_n = 10
    small_k = 3

    scale = math.sqrt(
        (small_n - 1.0)
        / (
            small_k
            * (small_n - small_k)
        )
    )

    base = (
        1.0 / small_n
        - scale
        * small_k
        / small_n
    )

    frame = np.zeros(
        (small_n, small_n),
        dtype=np.float64,
    )

    state = normalize_vector(
        np.sin(
            np.arange(
                1,
                small_n + 1,
                dtype=np.float64,
            )
            * 0.731
        )
    )

    total_fidelity = 0.0

    for subset in itertools.combinations(
        range(small_n),
        small_k,
    ):

        target = np.full(
            small_n,
            base,
            dtype=np.float64,
        )

        target[
            list(subset)
        ] += scale

        require(
            abs(
                np.dot(target, target)
                - 1.0
            ) < ATOL,
            "Mali target nije normalizovan."
        )

        frame += np.outer(
            target,
            target,
        )

        total_fidelity += float(
            np.dot(
                target,
                state,
            ) ** 2
        )

    expected = (
        math.comb(
            small_n,
            small_k,
        )
        / small_n
    )

    require(
        np.allclose(
            frame,
            expected * np.eye(small_n),
            atol=1.0e-9,
            rtol=0.0,
        ),
        "Tight-frame identitet nije ispunjen."
    )

    require(
        abs(
            total_fidelity
            - expected
        ) < 1.0e-9,
        "Suma fidelity nije ispravna."
    )

    probability_sum = (
        total_fidelity
        / expected
    )

    require(
        abs(
            probability_sum - 1.0
        ) < 1.0e-9,
        "Suma verovatnoca nije jedan."
    )


# ================================================================
# INTERNA PROVERA GLOBALNOG MAKSIMUMA
# ================================================================

def check_exact_map():

    small_n = 13
    small_k = 5
    small_run = 3

    values_collection = (
        np.sin(
            np.arange(small_n)
            * 0.83
        ),
        np.cos(
            np.arange(small_n)
            * 1.17
        ),
        np.arange(
            small_n,
            dtype=np.float64,
        ) - 6.0,
        np.ones(
            small_n,
            dtype=np.float64,
        ),
        -np.ones(
            small_n,
            dtype=np.float64,
        ),
    )

    constants = (
        -2.0,
        0.0,
        1.73,
    )

    for values in values_collection:

        max_path, max_sum = (
            extreme_subset(
                values,
                small_k,
                small_run,
                maximize=True,
            )
        )

        min_path, min_sum = (
            extreme_subset(
                values,
                small_k,
                small_run,
                maximize=False,
            )
        )

        brute_max = -math.inf
        brute_min = math.inf

        valid_sums = []

        for subset in itertools.combinations(
            range(1, small_n + 1),
            small_k,
        ):

            if maximum_run(subset) > small_run:
                continue

            indices = (
                np.asarray(subset)
                - 1
            )

            value = float(
                np.sum(
                    values[indices]
                )
            )

            valid_sums.append(
                value
            )

            brute_max = max(
                brute_max,
                value,
            )

            brute_min = min(
                brute_min,
                value,
            )

        require(
            abs(
                max_sum - brute_max
            ) < 1.0e-9,
            "DP maksimum nije egzaktan."
        )

        require(
            abs(
                min_sum - brute_min
            ) < 1.0e-9,
            "DP minimum nije egzaktan."
        )

        require(
            maximum_run(max_path) <= small_run,
            "DP maksimum ima nedozvoljen niz."
        )

        require(
            maximum_run(min_path) <= small_run,
            "DP minimum ima nedozvoljen niz."
        )

        for constant in constants:

            scale = 0.417

            dp_score = max(
                (
                    constant
                    + scale * max_sum
                ) ** 2,
                (
                    constant
                    + scale * min_sum
                ) ** 2,
            )

            brute_score = max(
                (
                    constant
                    + scale * value
                ) ** 2
                for value in valid_sums
            )

            require(
                abs(
                    dp_score
                    - brute_score
                ) < 1.0e-9,
                "MAP fidelity nije globalni maksimum."
            )


# ================================================================
# INTERNA PROVERA QISKIT GENERATORA
# ================================================================

def check_quantum_generators():

    state = normalize_vector(
        np.sin(
            np.arange(
                1,
                DIM + 1,
                dtype=np.float64,
            )
            * 0.371
        )
    )

    angles = (
        -1.271,
        0.0,
        0.843,
    )

    labels = build_generator_labels()

    for label in labels:

        generator = QuantumGenerator(
            label
        )

        transformed = (
            generator.apply_one(
                state
            )
        )

        for angle in angles:

            analytical = (
                math.cos(angle / 2.0)
                * state
                + math.sin(angle / 2.0)
                * transformed
            )

            circuit = (
                build_predictor_circuit(
                    (
                        Rotation(
                            label,
                            angle,
                        ),
                    )
                )
            )

            qiskit_state = (
                Statevector(state)
                .evolve(circuit)
            )

            actual = real_array(
                qiskit_state.data,
                "Generator verification",
            )

            require(
                np.allclose(
                    analytical,
                    actual,
                    atol=1.0e-9,
                    rtol=0.0,
                ),
                f"Neispravan generator {label}."
            )


# ================================================================
# INTERNA PROVERA UCENJA
# ================================================================

def check_quantum_learning():

    encoder = QuantumTargetEncoder()

    draws = np.asarray(
        [
            [1, 4, 8, 13, 20, 27, 39],
            [2, 6, 9, 14, 21, 30, 38],
            [3, 7, 10, 16, 23, 31, 37],
            [4, 8, 12, 17, 24, 32, 36],
            [5, 9, 13, 18, 25, 33, 35],
            [6, 10, 14, 19, 26, 34, 39],
        ],
        dtype=np.int64,
    )

    targets = encoder.encode_history(
        draws
    )

    memory_encoder = (
        QuantumContextEncoder()
    )

    contexts = (
        memory_encoder.encode_history(
            targets,
            0.55,
        )
    )

    trainer = QuantumJEPATrainer()

    before = mean_fidelity(
        contexts[:-1],
        targets[1:],
    )

    predictor = trainer.fit(
        contexts[:-1],
        targets[1:],
        12,
    )

    predictions = (
        predictor.predict_batch(
            contexts[:-1]
        )
    )

    after = mean_fidelity(
        predictions,
        targets[1:],
    )

    require(
        after + 1.0e-10 >= before,
        "JEPA ucenje je smanjilo fidelity."
    )

    next_state = (
        predictor.predict_one(
            contexts[-1]
        )
    )

    candidate = exact_global_map(
        next_state
    )

    verify_combination(
        candidate.combination
    )


# ================================================================
# INTERNA PROVERA HRONOLOGIJE
# ================================================================

def check_chronology():

    encoder = QuantumTargetEncoder()

    draws = np.asarray(
        [
            [1, 7, 12, 15, 21, 29, 33],
            [2, 8, 13, 16, 22, 30, 34],
            [3, 9, 14, 17, 23, 31, 35],
            [4, 10, 15, 18, 24, 32, 36],
            [5, 11, 16, 19, 25, 33, 37],
        ],
        dtype=np.int64,
    )

    targets = encoder.encode_history(
        draws
    )

    context_encoder = (
        QuantumContextEncoder()
    )

    complete = (
        context_encoder.encode_history(
            targets,
            0.85,
        )
    )

    for end in range(
        1,
        len(draws) + 1,
    ):

        prefix = (
            context_encoder.encode_history(
                targets[:end],
                0.85,
            )
        )

        require(
            np.allclose(
                prefix,
                complete[:end],
                atol=ATOL,
                rtol=0.0,
            ),
            "Buduca kola uticu na raniji kontekst."
        )


# ================================================================
# INTERNE PROVERE
# ================================================================

def run_internal_checks():

    check_target_encoder()

    check_exact_normalization()

    check_exact_map()

    check_quantum_generators()

    check_quantum_learning()

    check_chronology()

    if DETAILS:

        print(
            "INTERNE PROVERE | OK"
        )


# ================================================================
# OBRADA JEDNOG CSV FAJLA
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    target_encoder = (
        QuantumTargetEncoder()
    )

    context_encoder = (
        QuantumContextEncoder()
    )

    trainer = (
        QuantumJEPATrainer()
    )

    targets = (
        target_encoder.encode_history(
            draws
        )
    )

    transition_count = (
        len(draws) - 1
    )

    train_end, validation_end = (
        chronological_split(
            transition_count
        )
    )

    if DETAILS:

        print(
            f"ISTORIJA | {len(draws)}"
        )

        print(
            f"TRENING  | {train_end}"
        )

        print(
            f"VALIDACIJA | "
            f"{validation_end - train_end}"
        )

        print(
            f"TEST | "
            f"{transition_count - validation_end}"
        )

    configuration, validation_nll = (
        select_configuration(
            targets,
            context_encoder,
            trainer,
            train_end,
            validation_end,
        )
    )

    contexts = (
        context_encoder.encode_history(
            targets,
            configuration.memory,
        )
    )

    test_nll = independent_test(
        targets,
        contexts,
        trainer,
        configuration,
        validation_end,
    )

    prediction, next_state = (
        final_prediction(
            targets,
            contexts,
            trainer,
            configuration,
        )
    )

    return Result(
        path=path,
        configuration=configuration,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        state=next_state,
        history_size=len(draws),
        last_draw=tuple(
            int(value)
            for value in draws[-1]
        ),
        active_mass=active_probability_mass(
            next_state
        ),
    )


# ================================================================
# PROVERA JEDNAKIH NEXT REZULTATA
# ================================================================

def effective_state(state):

    active = np.asarray(
        state[:N],
        dtype=np.float64,
    )

    return normalize_vector(
        active
    )


def check_identical_predictions(results):

    for first, second in itertools.combinations(
        results,
        2,
    ):

        if (
            first.prediction.combination
            != second.prediction.combination
        ):

            continue

        first_state = effective_state(
            first.state
        )

        second_state = effective_state(
            second.state
        )

        overlap = float(
            np.dot(
                first_state,
                second_state,
            )
        )

        fidelity = min(
            1.0,
            max(
                0.0,
                overlap * overlap,
            ),
        )

        same_state = (
            abs(
                1.0 - fidelity
            ) < 1.0e-10
        )

        print()

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(
            first.path.name
        )

        print(
            second.path.name
        )

        if same_state:

            print(
                "UPOZORENJE | Jednaka aktivna kvantna stanja."
            )

            print(
                "Proveriti ulaze i mogucu degeneraciju."
            )

        else:

            print(
                "Razlicita kvantna stanja imaju isti MAP."
            )

        print(
            f"FIDELITY STANJA | {fidelity:.10f}"
        )

        if DETAILS:

            print(
                f"ISTORIJA A | {first.history_size}"
            )

            print(
                f"ISTORIJA B | {second.history_size}"
            )

            print(
                f"POSLEDNJE A | "
                f"{format_combination(first.last_draw)}"
            )

            print(
                f"POSLEDNJE B | "
                f"{format_combination(second.last_draw)}"
            )


# ================================================================
# ISPIS
# ================================================================

def print_header():

    print("=" * 66)

    print(
        "Quantum JEPA V1"
    )

    print(
        "Joint Embedding Predictive Architecture"
    )

    print(
        "Qiskit 6 Qubits | Quantum Context Memory"
    )

    print(
        "Pauli Fidelity Learning | Exact Global MAP"
    )

    print("=" * 66)


def print_result(result):

    print()

    print(
        result.path.name
    )

    if DETAILS:

        print(
            f"MEMORY     | "
            f"{result.configuration.memory:.2f}"
        )

        print(
            f"DEPTH      | "
            f"{result.configuration.depth}"
        )

        print(
            f"ACTIVE MASS | "
            f"{result.active_mass:.10f}"
        )

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.prediction.combination)}"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_identical_predictions(
        results
    )

    print()

    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum JEPA V1
Joint Embedding Predictive Architecture
Qiskit 6 Qubits | Quantum Context Memory
Pauli Fidelity Learning | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 17.68018629
TEST       | NLL 17.94974958
NEXT       | 01 09 12 15 17 18 30

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 17.70328407
TEST       | NLL 17.90517694
NEXT       | 10 11 15 16 21 23 29

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 17.65046844
TEST       | NLL 17.60482661
NEXT       | 01 07 10 13 15 18 31

==================================================================
"""



"""
Predviđanje latentnog stanja sledećeg kola iz prethodnih kola.
- Context encoder — kvantno kodiranje istorije.
- Target encoder — kvantna reprezentacija stvarnog narednog kola tokom učenja.
- Predictor — učenje kvantne transformacije između stanja.
- Quantum fidelity — mera podudarnosti predviđenog i stvarnog stanja.
- NEXT — izbor kombinacije sedam brojeva koja najbolje odgovara predviđenom stanju.
Qiskit direktno učestvuje u predikciji, bez klasičnog ML modela.


- Quantum JEPA sa 6 kubita i 64 amplitude.
- Kvantni Context Encoder i fiksni Target Encoder.
- Učenje kvantnog propagatora maksimalizacijom fidelity.
- Qiskit direktno izračunava prediktivno stanje.
- Egzaktna normalizacija raspodele i globalni MAP.
- Bez klasičnog ML regresora, klasifikatora i matrice težina W.

Ovo je moja kvantna adaptacija JEPA arhitekture. 
Klasični deo obavlja optimizaciju uglova, validaciju i egzaktno dekodiranje. 


Pregledao sam matematičku normalizaciju, hronološke indekse, definicije funkcija i pozive. 
"""
