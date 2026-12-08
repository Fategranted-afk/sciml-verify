"""
Zero-Dependency SBML Stoichiometry Parser & Exact Left-Nullspace Conservation Law Discoverer.

Parses Systems Biology Markup Language (SBML Level 2/3) XML reaction networks, extracts the
exact rational stoichiometric matrix S (species x reactions) excluding constant/boundary species,
and computes an exact rational reduced row echelon basis of the left nullspace ker(S^T) to
automatically synthesize algebraic mass/moiety conservation laws for ODE/PINN verification.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .dynamics import InvariantAuditResult, audit_trajectory_invariants


@dataclass(frozen=True)
class SBMLNetwork:
    model_id: str
    species_ids: Tuple[str, ...]
    initial_amounts: Tuple[float, ...]
    reaction_ids: Tuple[str, ...]
    stoichiometry: Tuple[Tuple[Fraction, ...], ...]  # shape (n_species, n_reactions)


@dataclass(frozen=True)
class ConservationMoiety:
    name: str
    species_weights: Dict[str, int]
    vector: Tuple[int, ...]

    def evaluate(self, y: Sequence[float]) -> float:
        return sum(float(w) * float(val) for w, val in zip(self.vector, y))

    def format_equation(self) -> str:
        terms: List[str] = []
        for sid, w in self.species_weights.items():
            if w == 0:
                continue
            if w == 1:
                terms.append(sid)
            elif w == -1:
                terms.append(f"-{sid}")
            else:
                terms.append(f"{w}*{sid}")
        return " + ".join(terms).replace(" + -", " - ") + " = const"


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _find_child(elem: ET.Element, name: str) -> Optional[ET.Element]:
    for child in elem:
        if _local_tag(child.tag) == name:
            return child
    return None


def _children(elem: ET.Element, name: str) -> List[ET.Element]:
    return [child for child in elem if _local_tag(child.tag) == name]


def parse_sbml_stoichiometry(xml_text: str) -> SBMLNetwork:
    """Parses SBML Level 2/3 XML into dynamic species IDs and exact Fraction stoichiometry S."""
    root = ET.fromstring(xml_text)
    model_el = _find_child(root, "model")
    if model_el is None:
        raise ValueError("SBML document is missing <model> element.")
    model_id = str(model_el.attrib.get("id") or model_el.attrib.get("name") or "sbml_model")

    species_ids: List[str] = []
    initial_amounts: List[float] = []
    species_index: Dict[str, int] = {}

    list_of_species = _find_child(model_el, "listOfSpecies")
    if list_of_species is not None:
        for sp in _children(list_of_species, "species"):
            sid = str(sp.attrib.get("id") or "").strip()
            if not sid:
                continue
            is_boundary = str(sp.attrib.get("boundaryCondition", "false")).lower() == "true"
            is_constant = str(sp.attrib.get("constant", "false")).lower() == "true"
            if is_boundary or is_constant:
                continue
            init_str = sp.attrib.get("initialConcentration") or sp.attrib.get("initialAmount") or "0"
            try:
                init_val = float(init_str)
            except ValueError:
                init_val = 0.0
            species_index[sid] = len(species_ids)
            species_ids.append(sid)
            initial_amounts.append(init_val)

    list_of_rxns = _find_child(model_el, "listOfReactions")
    rxn_els = _children(list_of_rxns, "reaction") if list_of_rxns is not None else []
    reaction_ids: List[str] = []
    mat: List[List[Fraction]] = [[Fraction(0) for _ in rxn_els] for _ in species_ids]

    for j, rxn in enumerate(rxn_els):
        rid = str(rxn.attrib.get("id") or rxn.attrib.get("name") or f"R{j+1}")
        reaction_ids.append(rid)

        list_react = _find_child(rxn, "listOfReactants")
        if list_react is not None:
            for sr in _children(list_react, "speciesReference"):
                sid = str(sr.attrib.get("species") or "").strip()
                if sid in species_index:
                    stoich = Fraction(str(sr.attrib.get("stoichiometry", "1")))
                    mat[species_index[sid]][j] -= stoich

        list_prod = _find_child(rxn, "listOfProducts")
        if list_prod is not None:
            for sr in _children(list_prod, "speciesReference"):
                sid = str(sr.attrib.get("species") or "").strip()
                if sid in species_index:
                    stoich = Fraction(str(sr.attrib.get("stoichiometry", "1")))
                    mat[species_index[sid]][j] += stoich

    return SBMLNetwork(
        model_id=model_id,
        species_ids=tuple(species_ids),
        initial_amounts=tuple(initial_amounts),
        reaction_ids=tuple(reaction_ids),
        stoichiometry=tuple(tuple(row) for row in mat),
    )


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else 1


def compute_left_nullspace_conservation_laws(
    stoichiometry: Sequence[Sequence[Fraction]],
    species_ids: Sequence[str],
) -> Tuple[ConservationMoiety, ...]:
    """
    Computes an exact integer minimal basis of ker(S^T) via rational RREF on S^T:
      c^T * S = 0  <=>  d/dt (c^T y) = c^T S v(y) = 0 along ALL reaction rates v(y)!
    """
    n_species = len(species_ids)
    if n_species == 0:
        return ()
    n_rxns = len(stoichiometry[0]) if stoichiometry else 0
    if n_rxns == 0:
        # Every species is independently conserved
        out = []
        for idx, sid in enumerate(species_ids):
            vec = tuple(1 if i == idx else 0 for i in range(n_species))
            out.append(ConservationMoiety(name=f"moiety_{idx+1}", species_weights={sid: 1}, vector=vec))
        return tuple(out)

    # Transpose S (n_species x n_rxns) -> S^T (n_rxns x n_species)
    A: List[List[Fraction]] = [
        [Fraction(stoichiometry[i][j]) for i in range(n_species)]
        for j in range(n_rxns)
    ]

    # Exact Fraction RREF on A (n_rxns x n_species)
    pivots: List[int] = []
    row_idx = 0
    for col in range(n_species):
        if row_idx >= n_rxns:
            break
        piv_row = next((r for r in range(row_idx, n_rxns) if A[r][col] != 0), None)
        if piv_row is None:
            continue
        A[row_idx], A[piv_row] = A[piv_row], A[row_idx]
        piv_val = A[row_idx][col]
        A[row_idx] = [v / piv_val for v in A[row_idx]]
        for r in range(n_rxns):
            if r != row_idx and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [A[r][c] - fac * A[row_idx][c] for c in range(n_species)]
        pivots.append(col)
        row_idx += 1

    pivot_set = set(pivots)
    free_cols = [c for c in range(n_species) if c not in pivot_set]

    moieties: List[ConservationMoiety] = []
    for k, free_col in enumerate(free_cols):
        vec_frac = [Fraction(0)] * n_species
        vec_frac[free_col] = Fraction(1)
        for p_row_idx, p_col in enumerate(pivots):
            vec_frac[p_col] = -A[p_row_idx][free_col]

        # Clear denominators and divide out GCD; normalize sign so first nonzero is positive
        denoms = [v.denominator for v in vec_frac if v != 0]
        scale = reduce(_lcm, denoms, 1)
        ints = [int(v * scale) for v in vec_frac]
        g = reduce(math.gcd, [abs(x) for x in ints if x != 0], 0)
        if g > 1:
            ints = [x // g for x in ints]
        first_nz = next((x for x in ints if x != 0), 1)
        if first_nz < 0:
            ints = [-x for x in ints]

        weights = {sid: w for sid, w in zip(species_ids, ints) if w != 0}
        moieties.append(
            ConservationMoiety(
                name=f"moiety_{k + 1}",
                species_weights=weights,
                vector=tuple(ints),
            )
        )

    return tuple(moieties)


def build_conservation_dict(
    moieties: Sequence[ConservationMoiety],
    tol: float = 1.0e-6,
) -> Dict[str, Tuple[Callable[[Sequence[float]], float], float]]:
    """Builds `{label: (invariant_fn, tol)}` compatible with `audit_trajectory_invariants`."""
    out: Dict[str, Tuple[Callable[[Sequence[float]], float], float]] = {}
    for m in moieties:
        vec = m.vector
        label = m.format_equation()
        out[label] = (lambda y, v=vec: sum(float(w) * float(val) for w, val in zip(v, y)), tol)
    return out


def audit_sbml_trajectory(
    xml_text: str,
    y_traj: object,
    non_negative: bool = True,
    tol: float = 1.0e-6,
) -> Tuple[Tuple[ConservationMoiety, ...], InvariantAuditResult]:
    """Automatically extracts `ker(S^T)` moieties from SBML XML and audits trajectory invariants."""
    net = parse_sbml_stoichiometry(xml_text)
    moieties = compute_left_nullspace_conservation_laws(net.stoichiometry, net.species_ids)
    laws = build_conservation_dict(moieties, tol=tol)
    nn_idx = tuple(range(len(net.species_ids))) if non_negative else ()
    audit = audit_trajectory_invariants(
        y_traj=y_traj,
        non_negative_indices=nn_idx,
        positivity_tol=tol,
        conservation_laws=laws,
    )
    return moieties, audit


def sample_michaelis_menten_sbml() -> str:
    """Canonical SBML Level 3 enzyme-substrate-complex-product reaction network (E + S <-> ES -> E + P)."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="michaelis_menten_qsp">
    <listOfSpecies>
      <species id="E" initialConcentration="1.0" constant="false" boundaryCondition="false"/>
      <species id="S" initialConcentration="10.0" constant="false" boundaryCondition="false"/>
      <species id="ES" initialConcentration="0.0" constant="false" boundaryCondition="false"/>
      <species id="P" initialConcentration="0.0" constant="false" boundaryCondition="false"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="bind" reversible="false">
        <listOfReactants>
          <speciesReference species="E" stoichiometry="1"/>
          <speciesReference species="S" stoichiometry="1"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="ES" stoichiometry="1"/>
        </listOfProducts>
      </reaction>
      <reaction id="unbind" reversible="false">
        <listOfReactants>
          <speciesReference species="ES" stoichiometry="1"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="E" stoichiometry="1"/>
          <speciesReference species="S" stoichiometry="1"/>
        </listOfProducts>
      </reaction>
      <reaction id="catalysis" reversible="false">
        <listOfReactants>
          <speciesReference species="ES" stoichiometry="1"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="E" stoichiometry="1"/>
          <speciesReference species="P" stoichiometry="1"/>
        </listOfProducts>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""


def run_sbml_qsp_benchmark() -> Dict[str, object]:
    """
    Integrates the Michaelis-Menten network with RK4 on a refined step size (`PASS`)
    vs a moiety-drifting neural surrogate (`FAIL`) after auto-discovering `ker(S^T)`.
    """
    xml = sample_michaelis_menten_sbml()
    net = parse_sbml_stoichiometry(xml)
    moieties = compute_left_nullspace_conservation_laws(net.stoichiometry, net.species_ids)

    # Mass-action kinetics: k_on=1.0, k_off=0.5, k_cat=0.8
    def rhs(y: List[float]) -> List[float]:
        e, s, es, _p = y
        v_bind = 1.0 * e * s
        v_unbind = 0.5 * es
        v_cat = 0.8 * es
        return [
            -v_bind + v_unbind + v_cat,
            -v_bind + v_unbind,
            v_bind - v_unbind - v_cat,
            v_cat,
        ]

    # RK4 integration (conservation holds to floating-point machine tolerance!)
    dt = 0.01
    n_steps = 400
    y = list(net.initial_amounts)
    traj: List[List[float]] = [y[:]]
    for _ in range(n_steps):
        k1 = rhs(y)
        k2 = rhs([y[i] + 0.5 * dt * k1[i] for i in range(4)])
        k3 = rhs([y[i] + 0.5 * dt * k2[i] for i in range(4)])
        k4 = rhs([y[i] + dt * k3[i] for i in range(4)])
        y = [y[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(4)]
        traj.append(y[:])

    _, audit_ok = audit_sbml_trajectory(xml, traj, tol=1.0e-8)

    # Corrupted neural surrogate: drops ES mass slightly (violates both enzyme & substrate conservation!)
    bad_traj = [[row[0], row[1], max(0.0, row[2] - 0.15 * math.sin(0.01 * k)), row[3]] for k, row in enumerate(traj)]
    _, audit_bad = audit_sbml_trajectory(xml, bad_traj, tol=1.0e-4)

    return {
        "model_id": net.model_id,
        "species_ids": list(net.species_ids),
        "moieties_discovered": [m.format_equation() for m in moieties],
        "verified": audit_ok,
        "corrupted": audit_bad,
    }
