"""Renderer-independent driving of the interactive disorder-moiety drag.

:mod:`fastmolwidget.disorder_drag` is the pure geometry/optimisation of a
drag; this module is the layer above it that turns *user gestures* into drag
sessions: deciding what the anchors are, splitting a moiety off into a
permanent "part 2" the first time it is dragged, keeping track of which atom
is a copy of which, obtaining the density guide, and feeding new positions
back to whoever is drawing.

Like :mod:`~fastmolwidget.disorder_drag` it imports **neither Qt nor
OpenGL** - it is shared by the OpenGL widget and is ready for the QPainter
and Qt Quick renderers, so coordinates cross its boundary as plain floats
and NumPy arrays, never as ``QPointF``.

Everything renderer-specific is delegated to a small set of hooks the host
class implements (see :class:`DisorderDragMixin`): reading its own atom list,
picking, projecting the cursor into world space, cloning an atom, and writing
positions back.  That last one is deliberately a hook rather than shared code
poking at atom objects: :class:`~fastmolwidget.molecule_painter.MoleculeRendererMixin`
stores *view-frame* coordinates and tracks the model→view mapping separately,
so only the host knows how to apply a world-space result correctly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fastmolwidget.disorder_drag import MoietyDragSession
    from fastmolwidget.molecule_base import ModelSourceMixin

    #: The mixin needs its host's model/reflection lookup for the density
    #: guide.  Declaring the base only while type checking keeps the runtime
    #: MRO - and this module's Qt-freeness - untouched.
    _Base = ModelSourceMixin
else:
    _Base = object

__all__ = ['DisorderDragMixin']


class DisorderDragMixin(_Base):
    """Drives moiety and single-atom dragging for a molecule renderer.

    Mixed in *before* the renderer's Qt base class.  The host must call
    :meth:`_init_disorder_drag` from its constructor, reset the split state
    with :meth:`_reset_disorder_split` whenever it loads a new atom list, and
    implement the hooks at the bottom of this class.

    The gesture protocol is:

    * :meth:`try_start_moiety_drag` / :meth:`try_start_single_atom_drag` on
      the first confirmed movement of a press (never on the press itself, so
      a plain click keeps its normal selection meaning),
    * :meth:`update_moiety_drag` / :meth:`update_single_atom_drag` on every
      further move,
    * :meth:`end_drag` on release.
    """

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def _init_disorder_drag(self) -> None:
        """Initialise all drag state; call once from the host's constructor."""
        from fastmolwidget.disorder_drag import DisorderSplit

        #: Whether a freshly split moiety keeps its original anisotropic ADPs or
        #: is flattened to an isotropic equivalent.  The dedicated dragging guide
        #: map softens the moiety's ADPs regardless of this toggle, so the snap
        #: behaviour stays consistent while the edited model can preserve the
        #: original ADP form when preferred.
        self._dragged_atoms_are_isotropic = True
        #: The active moiety drag session, or ``None`` between drags.
        self._disorder_drag_session: MoietyDragSession | None = None
        #: Cached dedicated density guide (moiety ADPs softened, see
        #: :meth:`_get_disorder_density_guide`) used only for snapping a dragged
        #: moiety - separate from, and never shown instead of, the displayed map.
        self._disorder_density_guide = None
        #: The identity (pre-split labels) of the moiety the cached (or pending)
        #: guide was computed for.
        self._disorder_density_guide_key: frozenset[str] | None = None
        #: The worker thread building that guide, or ``None`` when idle.  The
        #: map is computed off the UI thread so the first frame of a drag is
        #: not blocked on a full structure-factor summation and FFT.
        self._disorder_density_thread = None
        #: The generation the worker thread above was started for.
        self._disorder_density_thread_generation = -1
        #: Bumped whenever the guide is invalidated, so a computation still in
        #: flight for the previous model/reflections discards its stale result.
        self._disorder_density_generation = 0
        #: Which atoms have been split into a part-2 copy, and how.
        self._disorder_split = DisorderSplit()
        #: Each split half's name before the split, by atom index (see
        #: :meth:`register_disorder_pairs`).
        self._source_labels: dict[int, str] = {}
        #: Index of the atom being freely repositioned (Ctrl+Shift+drag), or
        #: ``None`` between drags.  No moiety, no anchors, no duplication -
        #: just that one atom's position changes.
        self._single_atom_drag_index: int | None = None
        #: Positions when the current gesture started, compared on release to
        #: report which atoms actually moved (see :meth:`_on_model_edited`).
        self._drag_start_positions: dict[int, np.ndarray] | None = None
        #: The split made at the start of the current gesture, if any.
        self._pending_split = None

    @property
    def dragged_atoms_are_isotropic(self) -> bool:
        """Whether a dragged disorder split is flattened to isotropic ADPs."""
        return bool(getattr(self, '_dragged_atoms_are_isotropic', True))

    def set_dragged_atoms_isotropic(self, value: bool) -> None:
        """Toggle whether split/dragged atoms are flattened to isotropic ADPs."""
        self._dragged_atoms_are_isotropic = bool(value)

    @property
    def _disorder_duplicate_of(self) -> dict[int, int]:
        """Maps an original atom index to its permanent "part 2" duplicate.

        Created the first time that atom's moiety was split off, so a later
        drag of the same original moves the existing copy instead of making
        another one.
        """
        return self._disorder_split.duplicate_of

    @property
    def _disorder_is_duplicate(self) -> set[int]:
        """Indices of atoms that *are* such a duplicate (part 2), so grabbing
        one directly is recognised without creating yet another copy."""
        return self._disorder_split.is_duplicate

    def _reset_disorder_split(self) -> None:
        """Forget every split - a reloaded atom list invalidates all indices."""
        self._disorder_split.clear()
        self._source_labels = {}
        self._drag_start_positions = None
        self._pending_split = None

    def register_disorder_pairs(self, pairs, source_labels=None) -> None:
        """Declare existing ``(part-1 index, part-2 index)`` split pairs.

        After a model is reloaded from a file that already contains a split
        made earlier, the renderer no longer knows which atom is whose copy.
        Registering the pairs restores that, so dragging either half moves
        it instead of splitting it a second time.

        *source_labels* maps the index of each half to the atom's name before
        the split (``C1A``/``C1B`` → ``C1``).  The snapping guide is computed
        from the file on disk, which keeps that name until it is replaced -
        by a refinement, say - so the guide softens both names.
        """
        mapping = {int(first): int(second) for first, second in pairs}
        if mapping:
            self._disorder_split.register(mapping)
        self._source_labels = {int(index): str(label)
                               for index, label in (source_labels or {}).items()}

    def _make_atom_isotropic(self, index: int) -> None:
        """Permanently flatten one atom's ADP to an isotropic equivalent.

        This is used for disorder splits so the initial model starts from a clean,
        isotropic representation of the moved moiety instead of carrying the
        original anisotropic tensor into part 1 / part 2 refinement.  The
        conversion can be disabled globally via
        :meth:`set_dragged_atoms_isotropic` when a split is meant to preserve the
        original ADP form.
        """
        if not self.dragged_atoms_are_isotropic:
            return
        try:
            atom = self.atoms[index]
        except (AttributeError, IndexError, TypeError):
            return
        from fastmolwidget.disorder_drag import isotropic_u_for_atom_type

        atom.u_cart = None
        atom.u_iso = isotropic_u_for_atom_type(getattr(atom, 'type_', None))
        atom.adp_valid = True
        atom.u_eigvals = None
        atom.u_eigvecs = None
        atom.adp_A_matrix = None
        atom.adp_billboard_r = 0.0
        atom.npd_half_edge = 0.0

    def _matching_split_atom(self, index: int, side_of: int) -> int:
        """Resolve *index* onto the same split part as *side_of*.

        See :meth:`fastmolwidget.disorder_drag.DisorderSplit.matching_split_atom`.
        """
        return self._disorder_split.matching_split_atom(index, side_of)

    # ------------------------------------------------------------------
    # Moiety drag (Ctrl+drag)
    # ------------------------------------------------------------------

    def try_start_moiety_drag(
        self, x: float, y: float, anchor_labels: set[str],
        selected_bond: tuple[str, ...] | None = None,
    ) -> bool:
        """Begin a moiety drag for the atom at screen position *(x, y)*.

        Call this only once real movement of a Ctrl+left-button press is
        confirmed, so a plain Ctrl+click that never moves keeps behaving as
        ordinary add/remove from selection instead of side-effecting a split
        into existence.  *(x, y)* is normally the press position, so the user
        grabs whatever was under the cursor when the gesture started.

        *anchor_labels* are the fixed border atoms; the picked atom must
        belong to the fragment reachable from them (see
        :func:`~fastmolwidget.disorder_drag.find_moiety`).  With **no**
        anchors there is nothing holding the fragment: the whole connected
        fragment under the cursor is then dragged as a free body, which is how
        a whole-molecule disorder (a disordered solvent molecule with no fixed
        attachment point, say) is modelled.

        Alternatively a single **bond** may be given instead of anchors (the
        two are mutually exclusive in every host's selection handling).  The
        split point is then that bond: its far end becomes the anchor and the
        fragment rotates about the bond, with elastic give and with the near
        end free to drift off the axis so a tumble can be modelled - see
        :class:`~fastmolwidget.disorder_drag.TorsionDrag`.

        The *original* atoms never move: the very first time a given moiety is
        dragged it is duplicated into a permanent "part 2" and the duplicate is
        dragged instead, so the split stays available afterwards.  Dragging the
        same moiety again - either by grabbing an original that already has a
        split, or by grabbing the copy directly - moves the existing duplicate.

        :returns: ``True`` when a session was started.
        """
        from fastmolwidget.disorder_drag import (
            DragSplit,
            atomic_mass,
            bond_split_ends,
            build_drag_session,
            detect_planar_groups,
            find_moiety,
            riding_atoms,
        )

        count = self._drag_atom_count()
        if not count:
            return False

        grabbed_index = self._pick_atom_index(x, y)
        if grabbed_index is None:
            return False

        labels = [self._drag_atom_label(i) for i in range(count)]
        label_to_index = {label: i for i, label in enumerate(labels)}
        anchor_indices = {
            label_to_index[label] for label in anchor_labels
            if label in label_to_index
        }
        if grabbed_index in anchor_indices:
            return False

        connections = self._drag_connections()

        # A single selected bond defines the split point instead of anchor
        # atoms: its far end becomes the anchor and the fragment rotates
        # about the bond.
        split_bond: tuple[int, int] | None = None
        ends: tuple[int, int] | None = None
        if selected_bond is not None and not anchor_indices:
            if len(selected_bond) != 2:
                return False
            index_a = label_to_index.get(selected_bond[0])
            index_b = label_to_index.get(selected_bond[1])
            if index_a is None or index_b is None:
                return False
            # Once a split exists the bond's atoms exist twice, and the
            # selection still names whichever copy was clicked.  Resolve both
            # ends onto the side actually being grabbed first, or the search
            # below would walk out through the *other* part and anchor the
            # wrong atom.
            index_a = self._matching_split_atom(index_a, grabbed_index)
            index_b = self._matching_split_atom(index_b, grabbed_index)
            ends = bond_split_ends(connections, (index_a, index_b), grabbed_index)
            if ends is None:
                return False  # the bond has nothing to do with the fragment
            split_bond = (index_a, index_b)
            anchor_indices = {ends[0]}
            if grabbed_index in anchor_indices:
                return False

        if grabbed_index in self._disorder_is_duplicate:
            # Grabbed the split copy (part 2) directly: drag it as it is.
            drag_grabbed_index = grabbed_index
        elif grabbed_index in self._disorder_duplicate_of:
            # Grabbed an original (part 1) that has already been split off.
            # Drag that original, so the residual part can be positioned
            # independently of its part-2 counterpart and both halves of the
            # disorder can be adjusted.  Nothing is duplicated a second time.
            drag_grabbed_index = grabbed_index
        else:
            moiety = find_moiety(connections, anchor_indices, grabbed_index)
            if grabbed_index not in moiety:
                return False
            springs = self._describe_split_springs(connections, moiety, anchor_indices)
            duplicate_map = self._create_disorder_duplicate(moiety, anchor_indices)
            if not duplicate_map:
                return False
            self._disorder_split.register(duplicate_map)
            self._pending_split = DragSplit(
                duplicates=dict(duplicate_map), isotropic=self.dragged_atoms_are_isotropic,
                **springs,
            )
            drag_grabbed_index = duplicate_map[grabbed_index]
            connections = self._drag_connections()

        if split_bond is not None and ends is not None:
            # The bond's near end travels with the fragment and therefore
            # exists twice once a split has been made.  The torsion axis has
            # to point at whichever copy is actually being dragged - part 1 or
            # part 2 - while the far end anchors and is never duplicated.
            far, near = ends
            split_bond = (far, self._matching_split_atom(near, drag_grabbed_index))

        count = self._drag_atom_count()
        types = [self._drag_atom_type(i) for i in range(count)]
        positions = {i: self._drag_atom_position(i) for i in range(count)}
        moiety = find_moiety(connections, anchor_indices, drag_grabbed_index)
        hydrogen_indices = {i for i, element in enumerate(types) if element in {'H', 'D'}}
        planar_groups = detect_planar_groups(
            connections, positions, moiety, anchor_indices,
            exclude=hydrogen_indices,
        )

        identity, labels = self._model_labels_of(moiety)
        session = build_drag_session(
            connections, positions, anchor_indices, drag_grabbed_index,
            density=self._get_disorder_density_guide(labels, key=identity),
            masses={i: atomic_mass(t) for i, t in enumerate(types)},
            riding_atoms=riding_atoms(types, [positions[i] for i in range(count)],
                                      connections),
            bond=split_bond,
            planar_groups=planar_groups,
            planar_excluded=hydrogen_indices,
        )
        if session is None or not self._begin_drag_projection(drag_grabbed_index, x, y):
            # A split made above is real even though no drag follows it, so
            # it is still reported to the model.
            self._drag_start_positions = positions
            self._report_model_edit()
            return False

        self._drag_start_positions = positions
        self._disorder_drag_session = session
        return True

    def update_moiety_drag(self, x: float, y: float) -> None:
        """Advance the active moiety drag towards screen position *(x, y)*."""
        session = self._disorder_drag_session
        if session is None:
            return
        target = self._drag_target(x, y)
        if target is None:
            return
        self._apply_drag_positions(session.update(target))

    # ------------------------------------------------------------------
    # Single free-atom drag (Ctrl+Shift+drag)
    # ------------------------------------------------------------------

    def try_start_single_atom_drag(self, x: float, y: float) -> bool:
        """Begin freely repositioning the single atom at *(x, y)*, if any.

        Unlike a moiety drag this never looks at the selection, never
        duplicates anything and never touches any other atom: it simply lets
        the one picked atom follow the cursor.  Call it only once real
        movement is confirmed, so a plain Ctrl+Shift+click does nothing.

        :returns: ``True`` when a drag was started.
        """
        if not self._drag_atom_count():
            return False

        index = self._pick_atom_index(x, y)
        if index is None:
            return False
        if not self._begin_drag_projection(index, x, y):
            return False

        self._single_atom_drag_index = index
        self._drag_start_positions = {index: self._drag_atom_position(index)}
        return True

    def update_single_atom_drag(self, x: float, y: float) -> None:
        """Move the grabbed atom to follow the cursor.

        Only that one atom's position changes - no bonds, parts, labels or any
        other atom are touched.
        """
        index = self._single_atom_drag_index
        if index is None:
            return
        target = self._drag_target(x, y)
        if target is None:
            return
        self._apply_drag_positions({index: target})

    def end_drag(self) -> None:
        """Finish any drag in progress.  Positions already applied are kept.

        The resulting model change, if any, is reported through
        :meth:`_on_model_edited` after :meth:`_on_drag_finished`.
        """
        was_dragging = (self._disorder_drag_session is not None
                        or self._single_atom_drag_index is not None)
        self._disorder_drag_session = None
        self._single_atom_drag_index = None
        self._end_drag_projection()
        if was_dragging:
            self._on_drag_finished()
            self._report_model_edit()

    def _describe_split_springs(self, connections, moiety: set[int],
                                anchors: set[int]) -> dict:
        """The drag springs of *moiety*, recorded for restraint generation."""
        from fastmolwidget.atoms import HYDROGEN_ELEMENTS
        from fastmolwidget.disorder_drag import (
            detect_planar_groups,
            moiety_angle_pairs,
            moiety_edges,
        )

        count = self._drag_atom_count()
        hydrogens = {i for i in range(count) if self._drag_atom_type(i) in HYDROGEN_ELEMENTS}
        positions = {i: self._drag_atom_position(i) for i in moiety | anchors}
        groups = detect_planar_groups(connections, positions, moiety, anchors, exclude=hydrogens)
        return {
            'anchors': tuple(sorted(anchors)),
            'bonds': tuple(moiety_edges(connections, moiety, anchors)),
            'angle_pairs': tuple(moiety_angle_pairs(connections, moiety, anchors)),
            'planar_groups': tuple(tuple(group) for group in groups),
        }

    def _collect_model_edit(self):
        """Build the :class:`~fastmolwidget.disorder_drag.DragEdit` of the
        gesture that just ended, or ``None`` when nothing changed."""
        from fastmolwidget.disorder_drag import DragEdit

        start = self._drag_start_positions
        split = self._pending_split
        self._drag_start_positions = None
        self._pending_split = None
        if start is None and split is None:
            return None
        positions: dict[int, np.ndarray] = {}
        for index, previous in (start or {}).items():
            current = np.asarray(self._drag_atom_position(index), dtype=float)
            if float(np.linalg.norm(current - previous)) > 1e-4:
                positions[index] = current
        if split is not None:
            # A copy is reported whether or not it ended up where it started.
            for index in split.duplicates.values():
                positions[index] = np.asarray(self._drag_atom_position(index), dtype=float)
        edit = DragEdit(positions=positions, split=split)
        return None if edit.is_empty else edit

    def _report_model_edit(self) -> None:
        edit = self._collect_model_edit()
        if edit is not None:
            self._on_model_edited(edit)

    @property
    def drag_in_progress(self) -> bool:
        """``True`` while a moiety or single-atom drag is being updated.

        Hosts use this to skip work in :meth:`_apply_drag_positions` that only
        has to be correct once the gesture is over - re-contouring the residual
        density, most of all, which costs far more per frame than everything
        else put together.
        """
        return (self._disorder_drag_session is not None
                or self._single_atom_drag_index is not None)

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    def _create_disorder_duplicate(
        self, moiety: set[int], anchors: set[int],
    ) -> dict[int, int]:
        """Duplicate *moiety* into a new, permanent disorder "part 2".

        The originals are forced to part 1 and are never touched again; the
        copies get unique labels (see
        :func:`~fastmolwidget.disorder_drag.next_disorder_label`) and part 2,
        bonded exactly like the originals were - both amongst themselves and
        to the shared *anchors* - so the result renders as an ordinary
        two-part disorder split.

        :returns: Mapping from each original atom index in *moiety* to its new
            duplicate's index, or ``{}`` when *moiety* is empty.
        """
        from fastmolwidget.disorder_drag import plan_disorder_duplicate

        count = self._drag_atom_count()
        labels = [self._drag_atom_label(i) for i in range(count)]
        plan, new_edges = plan_disorder_duplicate(
            self._drag_connections(), moiety, anchors, set(labels), labels, count,
        )
        if not plan:
            return {}

        duplicate_map: dict[int, int] = {}
        for original_index, label, duplicate_index in plan:
            self._set_atom_part(original_index, 1)
            self._make_atom_isotropic(original_index)
            created = self._clone_atom_for_split(original_index, label, 2)
            if created != duplicate_index:  # pragma: no cover - host contract
                raise RuntimeError(
                    'clone_atom_for_split must append the new atom: expected '
                    f'index {duplicate_index}, got {created}',
                )
            self._make_atom_isotropic(created)
            duplicate_map[original_index] = created

        self._add_connections(new_edges)
        self._on_split_parts_changed()
        return duplicate_map

    # ------------------------------------------------------------------
    # Density guidance
    # ------------------------------------------------------------------

    def _model_labels_of(self, moiety: set[int]) -> tuple[frozenset[str], frozenset[str]]:
        """What the guide for *moiety* softens, and what identifies it.

        The guide is computed from the file on disk, which may not know the
        displayed names: a part-2 copy made during this drag is not in it, so
        the original it was split from is named as well; and a split already
        written into the edited model renamed both halves (``C1`` →
        ``C1A``/``C1B``), so their pre-split name is added too.  Names the
        file does not have are ignored when the map is computed, so the
        labels are right both before and after a refinement replaces it.

        :returns: ``(identity, labels)``, upper case.  *identity* names each
            atom by its pre-split name, so dragging either half of a split
            again finds the guide of the first drag still cached - it stays
            valid until the file is replaced.  *labels* are the names to
            soften.
        """
        original_of = {copy: original for original, copy in self._disorder_duplicate_of.items()}
        identity: set[str] = set()
        labels: set[str] = set()
        for index in moiety:
            original = original_of.get(index, index)
            source = self._source_labels.get(original)
            identity.add((source or self._drag_atom_label(original)).upper())
            labels.add(self._drag_atom_label(index).upper())
            labels.add(self._drag_atom_label(original).upper())
            if source:
                labels.add(source.upper())
        return frozenset(identity), frozenset(labels)

    def _get_disorder_density_guide(self, moiety_labels, key=None):
        """Return the snapping guide for a moiety, computing it in the
        background when it is not ready yet.

        The guide is a full residual-density map (a structure-factor summation
        plus an FFT) that can take a noticeable fraction of a second - far too
        long to build on the thread that has to draw the first frame of the
        drag.  So on the first drag this returns ``None`` immediately (the
        moiety follows the cursor straight away, just without snapping) and
        kicks the map off on a daemon worker thread via
        :meth:`_start_disorder_density_guide`; density guidance switches itself
        on a fraction of a second later, once the worker has filled in the
        active session's ``density`` attribute.

        Uses the same sources as the displayed residual density, but with the
        ADPs of *moiety_labels* softened ISOR-like towards the structure's
        overall thermal motion (:func:`~fastmolwidget.density.soften_adps`),
        so the density their refined ADPs absorbed from the disorder partner
        shows up.  Every other atom keeps its refined ADP: a softened heavy
        anchor (a metal) leaves a huge residual that pulls the moiety onto it.
        One map is cached, under *key* (default: *moiety_labels*); another
        moiety computes a new one.
        """
        key = frozenset(label.upper() for label in (moiety_labels if key is None else key))
        if key != self._disorder_density_guide_key:
            self._invalidate_disorder_density_guide()
            self._disorder_density_guide_key = key
        if self._disorder_density_guide is None:
            self._start_disorder_density_guide(frozenset(moiety_labels))
        return self._disorder_density_guide

    def _start_disorder_density_guide(self, moiety_labels: frozenset[str]) -> None:
        """Start (or leave running) the background guide computation."""
        import threading

        generation = self._disorder_density_generation
        thread = self._disorder_density_thread
        if (thread is not None and thread.is_alive()
                and self._disorder_density_thread_generation == generation):
            return  # already being computed
        thread = threading.Thread(
            target=self._compute_disorder_density_guide,
            args=(generation, moiety_labels),
            name='disorder-density-guide',
            daemon=True,
        )
        self._disorder_density_thread = thread
        self._disorder_density_thread_generation = generation
        thread.start()

    def _compute_disorder_density_guide(self, generation: int, moiety_labels) -> None:
        """Worker body: build the guide and attach it to the live drag.

        Runs off the UI thread.  *generation* is the invalidation token that
        was current when the thread started; the result is thrown away if the
        model, the reflections or the moiety changed meanwhile (see
        :meth:`_invalidate_disorder_density_guide`), so a stale map is never
        cached or wired into a session.  *moiety_labels* are the atoms whose
        ADPs are softened.
        """
        from fastmolwidget.density import calculate_residual_density
        from fastmolwidget.disorder_drag import DensityGuide

        try:
            model, reflections = self._density_sources(None, None)
            guide = DensityGuide.from_map(calculate_residual_density(
                model, reflections, flatten_adps=moiety_labels))
        except Exception:  # noqa: BLE001 - guidance is optional
            return

        if generation != self._disorder_density_generation:
            return  # invalidated while we were computing
        self._disorder_density_guide = guide
        # Attach to the drag already in progress so guidance turns on without
        # the user having to let go and grab again.  Assigning the attribute is
        # atomic under the GIL, and MoietyDragSession.update() reads it afresh
        # every frame, so it is safe to set from this worker thread.
        session = self._disorder_drag_session
        if session is not None:
            session.density = guide

    def _invalidate_disorder_density_guide(self) -> None:
        """Drop the cached guide and abandon any computation still in flight.

        Call this instead of assigning ``_disorder_density_guide = None``
        directly whenever the model or reflections change, so a worker that is
        mid-computation for the old data cannot overwrite the cleared guide.
        """
        self._disorder_density_guide = None
        self._disorder_density_generation += 1

    # ------------------------------------------------------------------
    # Host contract - every renderer implements these
    # ------------------------------------------------------------------

    def _drag_atom_count(self) -> int:
        """Number of atoms currently loaded."""
        raise NotImplementedError

    def _drag_atom_label(self, index: int) -> str:
        """Label of the atom at *index*."""
        raise NotImplementedError

    def _drag_atom_type(self, index: int) -> str:
        """Element symbol of the atom at *index*."""
        raise NotImplementedError

    def _drag_atom_position(self, index: int) -> np.ndarray:
        """World-space (model-frame) position of the atom at *index*."""
        raise NotImplementedError

    def _drag_connections(self) -> tuple[tuple[int, int], ...]:
        """Every bond as an ``(i, j)`` index pair - the table actually drawn."""
        raise NotImplementedError

    def _pick_atom_index(self, x: float, y: float) -> int | None:
        """Index of the atom under screen position *(x, y)*, or ``None``."""
        raise NotImplementedError

    def _begin_drag_projection(self, index: int, x: float, y: float) -> bool:
        """Prepare screen→world mapping for a drag grabbing *index* at *(x, y)*.

        Whatever the renderer needs to turn later cursor positions into world
        points (an inverse model-view matrix and a depth plane, in the 3-D
        case) is set up here and used by :meth:`_drag_target`.

        :returns: ``False`` to abort the drag, e.g. when the matrix is
            singular.
        """
        raise NotImplementedError

    def _drag_target(self, x: float, y: float) -> np.ndarray | None:
        """World-space point the grabbed atom should follow for *(x, y)*."""
        raise NotImplementedError

    def _end_drag_projection(self) -> None:
        """Release whatever :meth:`_begin_drag_projection` cached."""

    def _set_atom_part(self, index: int, part: int) -> None:
        """Set the disorder part of the atom at *index*."""
        raise NotImplementedError

    def _clone_atom_for_split(self, index: int, label: str, part: int) -> int:
        """Append a copy of the atom at *index* with *label* and *part*.

        The copy must look exactly like the original (same ADP/radius data)
        until it is refined separately.  Must **append**, and return the new
        atom's index.
        """
        raise NotImplementedError

    def _add_connections(self, edges: tuple[tuple[int, int], ...]) -> None:
        """Append *edges* to the bond table."""
        raise NotImplementedError

    def _apply_drag_positions(self, positions: dict[int, np.ndarray]) -> None:
        """Write new world positions back and refresh the display.

        Renderers that keep their atom coordinates in a *view* frame (see
        :class:`~fastmolwidget.molecule_painter.MoleculeRendererMixin`, which
        rotates coordinates in place and tracks the model→view mapping as
        ``_view_rotation``/``_view_offset``) must convert here, and must keep
        their cached coordinate arrays and any residual-density geometry
        consistent - which is exactly why this is a hook and not shared code.

        This runs once per mouse-move event, so anything expensive that only
        has to be right at the end of the gesture should be skipped while
        :attr:`drag_in_progress` is ``True`` and redone in
        :meth:`_on_drag_finished`.
        """
        raise NotImplementedError

    def _on_drag_finished(self) -> None:
        """Called once when a drag ends, after the session has been discarded.

        The place for whatever :meth:`_apply_drag_positions` deferred because
        it was too expensive to redo on every frame.  :attr:`drag_in_progress`
        is already ``False`` here, so that deferred work is not skipped again.
        Optional; does nothing by default.
        """

    def _on_split_parts_changed(self) -> None:
        """Called after a split added a new disorder part.

        Hosts update whatever they expose as the available parts and notify
        their viewer (``available_parts`` / ``partsChanged`` in the Qt
        renderers).
        """

    def _on_model_edited(self, edit) -> None:
        """Called once per finished gesture that changed the model.

        *edit* is a :class:`~fastmolwidget.disorder_drag.DragEdit`.  Qt hosts
        emit it as a signal so a model owner (the viewer and its
        :class:`~fastmolwidget.model_edit.ModelEditSession`) can write it
        back.  Runs after :meth:`_on_drag_finished`.  Does nothing by default.
        """
