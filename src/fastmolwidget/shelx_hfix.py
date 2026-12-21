"""Conservative HFIX and explicit riding-hydrogen placement for SHELX models."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import gemmi
import numpy as np

from fastmolwidget.atoms import HYDROGEN_ELEMENTS
from fastmolwidget.density import _shelx_spacegroup
from fastmolwidget.disorder_drag import DensityGuide

if TYPE_CHECKING:
    from shelxfile.atoms.atom import Atom
    from shelxfile.edit import ShelxDocument

    from fastmolwidget.density import ResidualDensityMap

# These are deliberately narrower than connectivity cutoffs: a contact can
# count as a neighbour without its bond order being clear enough to add HFIX.
_SINGLE_BOND = {
    'C': (1.45, 1.66), 'N': (1.40, 1.59), 'O': (1.37, 1.56),
    'F': (1.30, 1.50), 'Si': (1.78, 2.00), 'P': (1.73, 1.99),
    'S': (1.70, 1.95), 'Cl': (1.65, 1.91), 'Br': (1.82, 2.10),
    'I': (2.01, 2.29), 'Pt': (1.95, 2.18),
}
_BOND_SEARCH_RADIUS = 2.8
_SEARCH_RADIUS = 3.3
_SAME_SITE = 0.05
_MIN_H_H = 0.95


def _angle(a: gemmi.Vec3, b: gemmi.Vec3) -> float:
    return math.degrees(math.atan2(a.cross(b).length(), a.dot(b)))


def _parts_overlap(first: int, second: int) -> bool:
    """Whether two SHELX PARTs can be present in the same configuration."""
    return first == second or first == 0 or second == 0


def _hfix_code(neighbours: list[tuple[str, gemmi.Position]]) -> int | None:
    if not 1 <= len(neighbours) <= 3 or sum(element == 'Pt' for element, _ in neighbours) > 1:
        return None
    orders = []
    for element, vector in neighbours:
        length = vector.length()
        low, high = _SINGLE_BOND.get(element, (0.0, 0.0))
        if low <= length <= high:
            orders.append(1)
        elif ((element == 'C' and 1.27 <= length <= 1.43)
              or (element == 'N' and 1.28 <= length <= 1.39)):
            orders.append(2)  # includes aromatic distances
        elif element == 'C' and 1.16 <= length <= 1.24:
            orders.append(3)
        else:
            return None
    angles = [
        _angle(a, b)
        for i, (_, a) in enumerate(neighbours)
        for _, b in neighbours[:i]
    ]
    if orders == [1]:
        return 137  # rotating methyl; SHELXL chooses the initial torsion
    if orders == [3]:
        return 163  # terminal acetylenic CH
    if len(orders) == 2 and max(orders) == 2 and min(orders) >= 1:
        return 43 if 105 <= angles[0] <= 135 else None
    if all(order == 1 for order in orders) and all(90 <= a <= 125 for a in angles):
        if len(orders) == 2:
            return 23
        if sum(angles) < 350:  # exclude near-planar three-coordinate sites
            return 13
    return None


def _covered_sites(document: ShelxDocument) -> tuple[set[str], set[str], bool]:
    # HFIX class selectors are not expanded by the document graph. Treat a
    # class selector or a range conservatively, without overriding any card.
    lines = document.text.splitlines()
    covered_classes: set[str] = set()
    covered_names: set[str] = set()
    for card in document.shelxfile.hfixes:
        line = document.line_of(card)
        if line is None:
            continue
        keyword = lines[line].split()[0].upper()
        _, _, residue_class = keyword.partition('_')
        if residue_class:
            covered_classes.add(residue_class)
        elif not card.atoms or any(t in ('>', '<', '*') for t in map(str.upper, card.atoms)):
            return covered_classes, covered_names, True
        else:
            covered_names.update(t.upper() for t in card.atoms)

    return covered_classes, covered_names, False


@dataclass(frozen=True)
class _Contact:
    index: int
    element: str
    vector: gemmi.Position

    @property
    def length(self) -> float:
        return self.vector.length()


class _Crystal:
    def __init__(self, document: ShelxDocument) -> None:
        shx = document.shelxfile
        spacegroup = _shelx_spacegroup(shx)
        if spacegroup is None:
            raise ValueError('Cannot identify the SHELX space group for hydrogen assignment.')
        cell = shx.cell
        if cell is None:
            raise ValueError('Cannot assign hydrogens without a SHELX CELL instruction.')
        self.spacegroup = spacegroup
        self.multiplicity = len(spacegroup.operations())
        self._structure = gemmi.SmallStructure()
        self._structure.cell = gemmi.UnitCell(cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
        self._structure.spacegroup = spacegroup
        self._structure.setup_cell_images()
        self.cell = self._structure.cell
        self.atoms = [a for a in shx.atoms if not a.qpeak and not a.frag_atom]
        for atom in self.atoms:
            site = gemmi.SmallStructure.Site()
            site.element = gemmi.Element(atom.element.capitalize())
            site.fract = gemmi.Fractional(atom.x, atom.y, atom.z)
            self._structure.add_site(site)
        self.sites = list(self._structure.sites)
        self._search = gemmi.NeighborSearch(self._structure, _SEARCH_RADIUS).populate()
        self._classes, self._names, self._blocked = _covered_sites(document)
        self._blocked |= shx.conn is not None and not shx.conn.referenced_atoms
        self._overridden = {
            name.upper() for card in document.graph.cards
            if type(card).__name__ in ('BIND', 'FREE', 'CONN')
            for name in document.graph.atoms_for_card(card)
        }
        self._linked_parts = {part for card in shx.bind for part in card.parts}
        self._hydrogen_pivots = {
            id(atom.pivot) for atom, site in zip(self.atoms, self.sites)
            if site.element.name in HYDROGEN_ELEMENTS and atom.pivot is not None
        }

    def candidates(self, elements: set[str], *, split_parts: bool = False):
        if self._blocked:
            return
        identities = Counter((a.fullname_short.upper(), a.part.n if split_parts else None) for a in self.atoms)
        for index, (atom, site) in enumerate(zip(self.atoms, self.sites)):
            name = atom.fullname_short.upper()
            base, element, resi = atom.name.upper(), site.element.name, atom.resinum
            part = atom.part.n
            selectors = {name, base, f'{base}_*', f'{base}_{resi}',
                         f'${element}', f'${element}_*', f'${element}_{resi}'}
            if (element not in elements
                    or (part == 0 and atom.sof != 11)
                    or (part != 0 and not (split_parts and part > 0
                                          and part not in self._linked_parts and 0 < atom.occupancy <= 1))
                    or (atom.afix is not None and atom.afix.mn != 0)
                    or id(atom) in self._hydrogen_pivots or identities[name, part if split_parts else None] != 1
                    or selectors & self._names or f'{base}_{resi}' in self._overridden
                    or {atom.resi.residue_class.upper(), str(resi), '*'} & self._classes
                    or self.cell.is_special_position(site.fract, _SAME_SITE)):
                continue
            center = self.cell.orthogonalize(site.fract)
            bonds = self.bonds(center, index)
            if bonds and all(b.element not in HYDROGEN_ELEMENTS
                             and (part != 0 or self.atoms[b.index].part.n == 0) for b in bonds):
                yield index, element, center, bonds

    def contacts(self, center: gemmi.Position, radius: float, skip: int = -1) -> list[_Contact]:
        fract = self.cell.fractionalize(center)
        seen: dict[int, list[gemmi.Position]] = {}
        contacts = []
        for mark in self._search.find_atoms(center, '\0', radius=radius):
            other = self.sites[mark.atom_idx]
            for image in self.cell.find_nearest_pbc_images(fract, radius, other.fract, mark.image_idx):
                position = self.cell.orthogonalize(self.cell.fract_image(image, other.fract))
                vector = position - center
                distance = vector.length()
                if distance > radius or (mark.atom_idx == skip and distance < _SAME_SITE):
                    continue
                if any(vector.dist(previous) < _SAME_SITE for previous in seen.get(mark.atom_idx, ())):
                    continue
                seen.setdefault(mark.atom_idx, []).append(vector)
                contacts.append(_Contact(mark.atom_idx, other.element.name, vector))
        return contacts

    def bonds(self, center: gemmi.Position, index: int) -> list[_Contact]:
        radius = self.sites[index].element.covalent_r
        part = self.atoms[index].part.n
        return [
            c for c in self.contacts(center, _BOND_SEARCH_RADIUS, skip=index)
            if c.length <= radius + self.sites[c.index].element.covalent_r + 0.25
            and _parts_overlap(part, self.atoms[c.index].part.n)
        ]


def plan_carbon_hfix(document: ShelxDocument) -> tuple[list[tuple[int, str]], int]:
    """Return (HFIX code, atom name) assignments and general multiplicity."""
    crystal = _Crystal(document)
    assignments = []
    for index, _, _, bonds in crystal.candidates({'C'}):
        if (code := _hfix_code([(b.element, b.vector) for b in bonds])) is not None:
            assignments.append((code, crystal.atoms[index].fullname_short.upper()))
    return assignments, crystal.multiplicity


@dataclass(frozen=True)
class RidingGroup:
    parent: Atom
    afix: int
    positions: tuple[gemmi.Fractional, ...]
    uiso: float


def _without_hydrogen_clashes(crystal: _Crystal, groups: list[RidingGroup]) -> list[RidingGroup]:
    # Screen newly proposed H atoms against one another as well as against
    # the model: two facing donors could otherwise both claim the same space.
    structure = gemmi.SmallStructure()
    structure.cell = crystal.cell
    structure.spacegroup = crystal.spacegroup
    structure.setup_cell_images()
    group_indices = []
    for index, group in enumerate(groups):
        for position in group.positions:
            site = gemmi.SmallStructure.Site()
            site.element = gemmi.Element('H')
            site.fract = position
            structure.add_site(site)
            group_indices.append(index)
    if not group_indices:
        return []
    search = gemmi.NeighborSearch(structure, _MIN_H_H).populate()
    sites = list(structure.sites)
    cell = structure.cell
    clashing = set()
    for index, site in enumerate(sites):
        center = cell.orthogonalize(site.fract)
        for mark in search.find_site_neighbors(site, 0, _MIN_H_H):
            first, second = group_indices[index], group_indices[mark.atom_idx]
            if not _parts_overlap(groups[first].parent.part.n, groups[second].parent.part.n):
                continue
            other = sites[mark.atom_idx]
            for image in cell.find_nearest_pbc_images(site.fract, _MIN_H_H, other.fract, mark.image_idx):
                position = cell.orthogonalize(cell.fract_image(image, other.fract))
                if index == mark.atom_idx and position.dist(center) < _SAME_SITE:
                    continue
                if position.dist(center) < _MIN_H_H:
                    clashing.update((first, second))
    return [group for index, group in enumerate(groups) if index not in clashing]


def _perpendicular(vector: gemmi.Position, axis: gemmi.Vec3) -> gemmi.Vec3 | None:
    projected = -axis * vector.dot(axis) + vector
    return projected.normalized() if projected.length() > 0.1 else None


def _partner_bonds(crystal: _Crystal, center: gemmi.Position, bond: _Contact) -> list[_Contact]:
    return [
        b for b in crystal.bonds(center + bond.vector, bond.index)
        if (b.vector + bond.vector).length() > _SAME_SITE
    ]


def _carbon_geometry(crystal: _Crystal, center: gemmi.Position, bonds: list[_Contact], part: int):
    code = _hfix_code([(b.element, b.vector) for b in bonds])
    axes = [b.vector.normalized() for b in bonds]
    a = axes[0]
    if code == 163:
        return code, [-a * 0.95], -1.2
    if code == 13:
        b, c = axes[1:]
        normal = (b - a).cross(c - a)
        if normal.length() > 0.1:
            axis = normal.normalized()
            return code, [axis * (-0.98 if axis.dot(a) > 0 else 0.98)], -1.2
    if len(axes) == 2:
        b = axes[1]
        if (code is None and 105 <= _angle(a, b) <= 135
                and sorted(bond.element for bond in bonds) == ['C', 'O']
                and all((1.17 <= bond.length <= 1.24 if bond.element == 'O'
                         else 1.45 <= bond.length <= 1.66) for bond in bonds)):
            code = 43  # aldehyde
        if code == 43:
            return code, [-(a + b).normalized() * 0.95], -1.2
        if code == 23:
            outward = -(a + b).normalized() / math.sqrt(3)
            normal = a.cross(b).normalized() * math.sqrt(2 / 3)
            return code, [(outward + normal) * 0.97, (outward - normal) * 0.97], -1.2
    if len(axes) != 1:
        return None

    partners = sorted(_partner_bonds(crystal, center, bonds[0]), key=lambda b: b.length)
    references = [
        b.vector for b in partners
        if b.element not in HYDROGEN_ELEMENTS and crystal.atoms[b.index].part.n in (0, part)
    ]
    if code == 137:
        reference = next((p for v in references if (p := _perpendicular(v, a)) is not None), None)
        if reference is None:
            # There is no heavy-atom torsion reference; choose a reproducible
            # initial orientation and leave torsion refinement to AFIX 137.
            basis = gemmi.Position(1, 0, 0) if abs(a.x) < 0.8 else gemmi.Position(0, 1, 0)
            reference = basis.cross(a).normalized()
        other = a.cross(reference)
        offsets = [
            (-a / 3 + (reference * math.cos(t) + other * math.sin(t)) * math.sqrt(8 / 9)) * 0.96
            for t in (math.pi, math.pi / 3, -math.pi / 3)
        ]
        return code, offsets, -1.5
    if bonds[0].element == 'C' and 1.29 <= bonds[0].length <= 1.37:
        for vector in references:
            if 100 <= _angle(-a, vector) <= 140 and (plane := _perpendicular(vector, a)) is not None:
                # The substituent fixes the plane of a terminal vinyl CH2.
                side = plane * (math.sqrt(3) / 2)
                return 93, [(-a / 2 + side) * 0.95, (-a / 2 - side) * 0.95], -1.2
    return None


def _carbonyl_oxygens(crystal: _Crystal, center: gemmi.Position, carbon: _Contact, part: int) -> list[_Contact]:
    return [
        b for b in _partner_bonds(crystal, center, carbon)
        if b.element == 'O' and 1.17 <= b.length <= 1.26 and crystal.atoms[b.index].part.n in (0, part)
    ]


def _nitrogen_geometry(crystal: _Crystal, center: gemmi.Position, bonds: list[_Contact], part: int):
    if not 1 <= len(bonds) <= 2 or any(b.element != 'C' for b in bonds):
        return None
    for carbon in bonds:
        if not 1.30 <= carbon.length <= 1.42:
            continue
        carbonyl = _carbonyl_oxygens(crystal, center, carbon, part)
        if len(carbonyl) != 1:
            continue
        a = carbon.vector.normalized()
        plane = _perpendicular(carbonyl[0].vector, a)
        if plane is None:
            continue
        if len(bonds) == 1:
            side = plane * (math.sqrt(3) / 2)
            return 3, [(-a / 2 + side) * 0.86, (-a / 2 - side) * 0.86], -1.2
        other = next(b.vector for b in bonds if b is not carbon)
        # A short N-C=O bond and a planar amide environment distinguish
        # the secondary amide from uncertain amine protonation states.
        if (1.32 <= other.length() <= 1.58 and 105 <= _angle(a, other) <= 135
                and abs(other.normalized().dot(a.cross(plane))) <= 0.25):
            return 43, [-(a + other.normalized()).normalized() * 0.86], -1.2
    return None


def _oxygen_geometry(crystal: _Crystal, center: gemmi.Position, bonds: list[_Contact], part: int):
    if len(bonds) != 1 or bonds[0].element != 'C':
        return None
    carbon = bonds[0]
    axis = carbon.vector.normalized()
    carbonyl = _carbonyl_oxygens(crystal, center, carbon, part)
    if 1.30 <= carbon.length <= 1.38 and len(carbonyl) == 1:
        # Unequal C-O distances identify the acid rather than a carboxylate.
        side = _perpendicular(carbonyl[0].vector, axis)
        if side is not None and carbon.length - carbonyl[0].length >= 0.08:
            return 3, [(-axis / 3 + side * math.sqrt(8 / 9)) * 0.84], -1.5
    if not 1.40 <= carbon.length <= 1.52 or carbonyl:
        return None
    # For an alcohol, only assign an orientation when local H-bond geometry
    # points to one clear acceptor. Do not presume isolated O is protonated.
    choices = []
    for acceptor in crystal.contacts(center, 3.2):
        if (acceptor.element != 'O' or acceptor.length < 2.45
                or crystal.atoms[acceptor.index].part.n not in (0, part)):
            continue
        side = _perpendicular(acceptor.vector, axis)
        if side is None:
            continue
        offset = (-axis / 3 + side * math.sqrt(8 / 9)) * 0.84
        gap = -offset + acceptor.vector
        if 1.55 <= gap.length() <= 2.4 and _angle(offset, gap) <= 30:
            choices.append((gap.length(), offset))
    choices.sort(key=lambda pick: pick[0])
    if choices and not any(gap - choices[0][0] < 0.15 and _angle(offset, choices[0][1]) > 35
                           for gap, offset in choices[1:]):
        return 147, [choices[0][1]], -1.5
    return None


def _hydrogen_points(
    crystal: _Crystal, index: int, center: gemmi.Position, offsets: list[gemmi.Vec3],
) -> list[gemmi.Position]:
    points = [center + gemmi.Position(offset.x, offset.y, offset.z) for offset in offsets]
    part = crystal.atoms[index].part.n
    if any(
        contact.length < (_MIN_H_H if contact.element in HYDROGEN_ELEMENTS else 1.4)
        and _parts_overlap(part, crystal.atoms[contact.index].part.n)
        and not (contact.index == index and (offset + contact.vector).length() < _SAME_SITE)
        for offset, point in zip(offsets, points) for contact in crystal.contacts(point, 1.4)
    ):
        return []
    return points


def _fit_methyl(
    crystal: _Crystal, guide: DensityGuide, index: int, center: gemmi.Position,
    bond: _Contact, offsets: list[gemmi.Vec3],
) -> list[gemmi.Position]:
    axis = bond.vector.normalized()
    axial = [axis * offset.dot(axis) for offset in offsets]
    radial = [offset - along for offset, along in zip(offsets, axial)]
    tangent = [axis.cross(offset) for offset in radial]

    # Threefold symmetry makes only one 120-degree sector distinct.
    angles = np.deg2rad(np.arange(0, 120, 2))
    rotations = [
        [a + r * float(c) + t * float(s) for a, r, t in zip(axial, radial, tangent)]
        for c, s in zip(np.cos(angles), np.sin(angles))
    ]
    samples = np.array([[(offset + center).tolist() for offset in group] for group in rotations])
    scores = guide.sample_many(samples.reshape(-1, 3)).reshape(-1, 3).sum(axis=1)
    for candidate in np.argsort(-scores, kind='stable'):
        if scores[candidate] <= 0:
            break
        if points := _hydrogen_points(crystal, index, center, rotations[candidate]):
            return points
    return []


def plan_riding_hydrogens(
    document: ShelxDocument, *, density_map: ResidualDensityMap | None = None,
) -> tuple[list[RidingGroup], int]:
    """Place explicit riding groups using local X-ray crystal geometry."""
    if any(line.split(maxsplit=1)[0].upper() == 'NEUT'
           for line in document.text.splitlines() if line.strip()):
        raise ValueError('Automatic riding hydrogen placement uses X-ray distances, not neutron distances.')
    crystal = _Crystal(document)
    guide = (
        DensityGuide.from_map(density_map)
        if density_map is not None and np.allclose(density_map.cell, crystal.cell.parameters)
        else None
    )
    builders = {'C': _carbon_geometry, 'N': _nitrogen_geometry, 'O': _oxygen_geometry}
    groups = []
    for index, element, center, bonds in crystal.candidates(set(builders), split_parts=True):
        parent = crystal.atoms[index]
        if (geometry := builders[element](crystal, center, bonds, parent.part.n)) is None:
            continue
        afix, offsets, uiso = geometry
        fitted = _fit_methyl(crystal, guide, index, center, bonds[0], offsets) if afix == 137 and guide else []
        points = fitted or _hydrogen_points(crystal, index, center, offsets)
        if not points:
            continue
        positions = tuple(crystal.cell.fractionalize(point) for point in points)
        groups.append(RidingGroup(parent, afix, positions, uiso))
    return _without_hydrogen_clashes(crystal, groups), crystal.multiplicity
