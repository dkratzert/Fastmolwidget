"""Tests for :class:`~fastmolwidget.molecule3D.MoleculeWidget3D` and
:class:`~fastmolwidget.viewer_widget3D.MoleculeViewer3DWidget`.

OpenGL rendering is skipped on headless CI runners where *PyOpenGL* or a real
GPU context is unavailable; the widget then shows a text fallback, which is all
we can reasonably test in that environment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gl_probe import skip_without_real_gl
from qtpy import QtGui, QtWidgets

import fastmolwidget.molecule3D as molecule3d
from fastmolwidget import shaders
from fastmolwidget.atoms import HYDROGEN_ELEMENTS
from fastmolwidget.molecule3D import MoleculeWidget3D
from fastmolwidget.molecule_base import MoleculeWidgetProtocol
from fastmolwidget.sdm import Atomtuple
from fastmolwidget.viewer_widget3D import MoleculeViewer3DWidget

app = QtWidgets.QApplication.instance()
if not app:
    app = QtWidgets.QApplication([])

data = Path("tests/test-data")


# ------------------------------------------------------------------
# Protocol compliance
# ------------------------------------------------------------------

def test_widget3d_satisfies_protocol():
    """MoleculeWidget3D must satisfy MoleculeWidgetProtocol."""
    widget = MoleculeWidget3D()
    assert isinstance(widget, MoleculeWidgetProtocol)


# ------------------------------------------------------------------
# Construction
# ------------------------------------------------------------------

def test_construction_defaults():
    widget = MoleculeWidget3D()
    assert widget.atoms_size == 12
    assert widget.fontsize == 18
    assert widget.bond_width == 3
    assert widget.labels is True
    assert widget._show_adps is True
    assert widget.show_hydrogens_flag is True
    np.testing.assert_allclose(widget._bond_rgb, molecule3d._DEFAULT_BOND_COLOR, atol=1e-6)


def test_viewer3d_construction():
    w = MoleculeViewer3DWidget()
    assert w is not None
    assert w.render_widget is not None
    assert isinstance(w.render_widget, MoleculeWidget3D)


# ------------------------------------------------------------------
# open_molecule / clear
# ------------------------------------------------------------------

def test_open_molecule_atoms():
    widget = MoleculeWidget3D()
    atoms = [
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 1.5, 0.0, 0.0, 0),
    ]
    widget.open_molecule(atoms)
    assert len(widget.atoms) == 2
    assert widget.atoms[0].label == "C1"
    assert widget.atoms[1].type_ == "O"


def test_open_molecule_clear():
    widget = MoleculeWidget3D()
    widget.open_molecule([Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0)])
    assert len(widget.atoms) == 1

    widget.clear()
    assert len(widget.atoms) == 0


def test_hydrogen_uses_the_fixed_display_radius():
    from fastmolwidget.atoms import HYDROGEN_DISPLAY_RADIUS

    widget = MoleculeWidget3D()
    widget.open_molecule([
        Atomtuple("H1", "H", 0.0, 0.0, 0.0, 0),
        Atomtuple("C1", "C", 1.0, 0.0, 0.0, 0),
    ])
    assert widget.atoms[0].u_iso is None
    assert widget.atoms[0].display_radius == pytest.approx(HYDROGEN_DISPLAY_RADIUS)


def test_open_molecule_resets_view():
    widget = MoleculeWidget3D()
    widget._zoom = 3.0
    widget._pan = np.array([1.0, 2.0], dtype=np.float32)

    widget.open_molecule([Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0)])
    assert widget._zoom == 1.0
    np.testing.assert_array_equal(widget._pan, [0.0, 0.0])


def test_open_molecule_keep_view():
    widget = MoleculeWidget3D()
    widget.open_molecule([Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0)])
    widget._zoom = 2.5

    widget.open_molecule(
        [Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0), Atomtuple("N1", "N", 1.5, 0.0, 0.0, 0)],
        keep_view=True,
    )
    assert widget._zoom == pytest.approx(2.5)
    assert len(widget.atoms) == 2


# ------------------------------------------------------------------
# View control
# ------------------------------------------------------------------

def test_reset_view():
    widget = MoleculeWidget3D()
    widget._zoom = 3.0
    widget._pan = np.array([5.0, -3.0], dtype=np.float32)

    widget.reset_view()
    assert widget._zoom == 1.0
    np.testing.assert_array_equal(widget._pan, [0.0, 0.0])
    np.testing.assert_array_equal(widget._rot_matrix, np.eye(3, dtype=np.float32))


def test_reset_rotation_center_restores_geometric_center():
    """reset_rotation_center() must snap the pivot back to the atom-bbox
    midpoint, clear the pan offset, and leave zoom + rotation untouched
    (it is the targeted inverse of a middle-click recentring)."""
    widget = MoleculeWidget3D()
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 2.0, 0.0, 0.0, 0),
    ])
    geometric_center = widget._molecule_center.copy()
    rot_before = widget._rot_matrix.copy()

    # Simulate a middle-click recentre on one atom and a custom zoom.
    widget._molecule_center = widget.atoms[1].center.astype(np.float32).copy()
    widget._pan = np.array([4.0, -7.0], dtype=np.float32)
    widget._zoom = 2.5

    widget.reset_rotation_center()

    np.testing.assert_allclose(widget._molecule_center, geometric_center, atol=1e-6)
    np.testing.assert_array_equal(widget._pan, [0.0, 0.0])
    assert widget._zoom == 2.5
    np.testing.assert_array_equal(widget._rot_matrix, rot_before)


def test_reset_rotation_center_button_in_viewer():
    """The MoleculeViewer3DWidget control bar exposes a button that calls
    MoleculeWidget3D.reset_rotation_center()."""
    viewer = MoleculeViewer3DWidget()
    widget = viewer.render_widget
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 2.0, 0.0, 0.0, 0),
    ])
    geometric_center = widget._molecule_center.copy()

    # Move the pivot off-centre, then click the button.
    widget._molecule_center = widget.atoms[1].center.astype(np.float32).copy()
    widget._pan = np.array([1.0, 1.0], dtype=np.float32)

    viewer._reset_center_button.click()

    np.testing.assert_allclose(widget._molecule_center, geometric_center, atol=1e-6)
    np.testing.assert_array_equal(widget._pan, [0.0, 0.0])


# ------------------------------------------------------------------
# Display toggles
# ------------------------------------------------------------------

def test_show_adps_toggle():
    widget = MoleculeWidget3D()
    widget.show_adps(False)
    assert widget._show_adps is False
    widget.show_adps(True)
    assert widget._show_adps is True


def test_show_labels_toggle():
    widget = MoleculeWidget3D()
    widget.show_labels(True)
    assert widget.labels is True
    widget.show_labels(False)
    assert widget.labels is False


def test_show_labels_via_set_labels_visible():
    widget = MoleculeWidget3D()
    widget.set_labels_visible(False)
    assert widget.labels is False


def test_show_hydrogens_toggle():
    widget = MoleculeWidget3D()
    widget.show_hydrogens(False)
    assert widget.show_hydrogens_flag is False
    widget.show_hydrogens(True)
    assert widget.show_hydrogens_flag is True


def test_set_bond_width():
    widget = MoleculeWidget3D()
    widget.set_bond_width(7)
    assert widget.bond_width == 7


def test_set_label_font():
    widget = MoleculeWidget3D()
    widget.setLabelFont(20)
    assert widget.fontsize == 20
    # Must clamp to minimum of 1
    widget.setLabelFont(-5)
    assert widget.fontsize == 1


def test_set_background_color():
    widget = MoleculeWidget3D()
    widget.set_background_color(QtGui.QColor(0, 0, 0))
    r, g, b = widget._bg_rgb
    assert r == pytest.approx(0.0)
    assert g == pytest.approx(0.0)
    assert b == pytest.approx(0.0)


def test_set_bond_color_with_qcolor():
    widget = MoleculeWidget3D()
    widget.set_bond_color(QtGui.QColor("#6b5d4f"))
    np.testing.assert_allclose(widget._bond_rgb, molecule3d._hex_to_rgb_float("#6b5d4f"), atol=1e-6)


def test_set_bond_color_with_integer_tuple():
    widget = MoleculeWidget3D()
    widget.set_bond_color((120, 110, 100))
    np.testing.assert_allclose(widget._bond_rgb, (120 / 255.0, 110 / 255.0, 100 / 255.0), atol=1e-6)


def test_viewer3d_set_bond_color_proxy():
    viewer = MoleculeViewer3DWidget()
    viewer.set_bond_color("#5f5348")
    np.testing.assert_allclose(viewer.render_widget._bond_rgb, molecule3d._hex_to_rgb_float("#5f5348"), atol=1e-6)


# ------------------------------------------------------------------
# Hover state – part filter
# ------------------------------------------------------------------

def test_hover_excludes_hidden_part_atom_3d():
    """_pick_atom_at must return None for an atom whose disorder-part is
    excluded by _visible_parts."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 1),   # single atom, part 1
    ])

    # Screen centre maps to the molecule centre for a single-atom structure.
    cx, cy = widget.width() // 2, widget.height() // 2

    # Baseline: all parts visible → atom is found.
    widget._visible_parts = None
    atom, _ = widget._pick_atom_at(float(cx), float(cy))
    assert atom is not None and atom.label == "C1"

    # Hide part 1 → atom must not be picked.
    widget._visible_parts = {0}
    atom_hidden, _ = widget._pick_atom_at(float(cx), float(cy))
    assert atom_hidden is None


def test_hover_excludes_hidden_part_bond_3d():
    """_update_hover must not set _hover_bond when the bond's endpoints are
    in a hidden disorder-part."""
    from qtpy.QtCore import QPointF

    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    # Atoms wide apart (±2 Å) so the centre ray misses both spheres, but
    # the bond midpoint projects to screen centre → bond is reachable.
    widget.open_molecule([
        Atomtuple("C1", "C", -2.0, 0.0, 0.0, 1),  # part 1
        Atomtuple("C2", "C",  2.0, 0.0, 0.0, 1),  # part 1
    ])
    # Inject bond explicitly (atoms are 4 Å apart, beyond auto-bond threshold).
    widget.connections = ((0, 1),)

    cx, cy = widget.width() // 2, widget.height() // 2
    centre = QPointF(float(cx), float(cy))

    # Baseline: all parts visible → bond is hovered at screen centre.
    widget._visible_parts = None
    widget._update_hover(centre)
    assert widget._hover_bond is not None, (
        "Bond should be hovered at screen centre when parts are unrestricted."
    )

    # Hide part 1 → bond must not be hovered.
    widget._visible_parts = {0}
    widget._update_hover(centre)
    assert widget._hover_bond is None
    assert widget._hover_atom_label is None


def test_compile_program_disables_validate(monkeypatch):
    """Shader linking should skip eager program validation in initializeGL."""
    if not molecule3d._HAS_PYOPENGL or molecule3d._glshaders is None:
        pytest.skip("requires PyOpenGL")
    widget = MoleculeWidget3D()
    calls = []

    monkeypatch.setattr(molecule3d._glshaders, "compileShader", lambda src, typ: 123)

    def _fake_compile_program(*shaders, **kwargs):
        calls.append((shaders, kwargs))
        return 456

    monkeypatch.setattr(molecule3d._glshaders, "compileProgram", _fake_compile_program)
    prog = widget._compile_program("void main(){}", "void main(){}", "test")

    assert prog == 456
    assert calls
    assert calls[0][1].get("validate") is False


def test_atom_shader_uses_brighter_low_shadow_lighting():
    assert "Orthographic projection: all rays are parallel to -Z." in molecule3d._SPHERE_FRAG
    assert "vec2 local_xy = v_corner * v_radius * 1.05" in molecule3d._SPHERE_FRAG
    # Highlight above and to the left, as in the 2-D radial gradient.
    assert "normalize(vec3(-1.0, 1.5, 2.0))" in molecule3d._SPHERE_FRAG
    # The ramp brightens past the plain colour instead of only darkening it.
    assert float(shaders._ATOM_PEAK) > 1.0 > float(shaders._ATOM_RIM)
    assert "vec3(0.12) * spec" in molecule3d._SPHERE_FRAG


def test_ellipsoid_shader_matches_brighter_atom_lighting_profile():
    assert "Orthographic projection: solve the local +Z intersection." in molecule3d._ELLIPSOID_BATCH_FRAG
    assert "vec3 q0 = vec3(local_xy, 0.0)" in molecule3d._ELLIPSOID_BATCH_FRAG
    assert "normalize(vec3(-1.0, 1.5, 2.0))" in molecule3d._ELLIPSOID_BATCH_FRAG
    assert "vec3(0.12) * spec" in molecule3d._ELLIPSOID_BATCH_FRAG
    # Principal-axis bands match the 2-D arcs drawn as QColor(0, 0, 0, 120).
    assert f"color *= {shaders._ADP_LINE_SHADE}" in molecule3d._ELLIPSOID_BATCH_FRAG


def test_bond_shader_shares_the_atom_light_direction():
    assert "normalize(vec3(-1.0, 1.5, 2.0))" in molecule3d._CYLINDER_FRAG
    assert float(shaders._BOND_PEAK) > 1.0 > float(shaders._BOND_RIM)


def test_bond_geometry_uses_single_uniform_color():
    widget = MoleculeWidget3D()
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 1.5, 0.0, 0.0, 0),
    ])

    verts = widget._cylinder_verts.reshape(-1, 10)
    colors = verts[:, 6:9]
    unique_colors = np.unique(np.round(colors, 6), axis=0)
    expected_color = np.array(molecule3d._DEFAULT_BOND_COLOR)

    assert widget._cylinder_count > 0
    assert unique_colors.shape == (1, 3)
    np.testing.assert_allclose(unique_colors[0], expected_color, atol=1e-6)


def test_bond_geometry_uses_configured_bond_color():
    widget = MoleculeWidget3D()
    widget.set_bond_color("#66584a")
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 1.5, 0.0, 0.0, 0),
    ])

    verts = widget._cylinder_verts.reshape(-1, 10)
    unique_colors = np.unique(np.round(verts[:, 6:9], 6), axis=0)

    assert unique_colors.shape == (1, 3)
    np.testing.assert_allclose(unique_colors[0], molecule3d._hex_to_rgb_float("#66584a"), atol=1e-6)


def test_selected_bond_uses_single_selection_color():
    widget = MoleculeWidget3D()
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 1.5, 0.0, 0.0, 0),
    ])
    widget.selected_bonds = {("C1", "O1")}
    widget._build_geometry()

    verts = widget._cylinder_verts.reshape(-1, 10)
    colors = verts[:, 6:9]
    unique_colors = np.unique(np.round(colors, 6), axis=0)

    assert unique_colors.shape == (1, 3)
    np.testing.assert_allclose(unique_colors[0], molecule3d._SEL_COLOR, atol=1e-6)
    # Selected bonds carry a selected-flag of 1.0 in the last vertex column
    np.testing.assert_allclose(verts[:, 9], 1.0)


# ------------------------------------------------------------------
# Connectivity
# ------------------------------------------------------------------

def test_connections_built():
    """Two bonded atoms should produce one connection."""
    widget = MoleculeWidget3D()
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("C2", "C", 1.5, 0.0, 0.0, 0),
    ])
    assert len(widget.connections) == 1


def test_no_connections_far_apart():
    widget = MoleculeWidget3D()
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("C2", "C", 10.0, 0.0, 0.0, 0),
    ])
    assert len(widget.connections) == 0


# ------------------------------------------------------------------
# CIF loading (via viewer3D)
# ------------------------------------------------------------------

def test_viewer3d_load_cif():
    w = MoleculeViewer3DWidget()
    w.load_file(data / "1979688_small.cif")
    assert len(w.render_widget.atoms) == 94


def test_viewer3d_load_xyz():
    w = MoleculeViewer3DWidget()
    w.load_file(data / "test_molecule.xyz")
    assert len(w.render_widget.atoms) == 5


def test_viewer3d_load_shelx():
    w = MoleculeViewer3DWidget()
    w.load_file(data / "test_molecule.res")
    assert len(w.render_widget.atoms) == 5


def test_viewer3d_unsupported_format():
    # MoleculeLoader checks the extension before the file existence, so a
    # ValueError is raised even though fake.pdb does not exist on disk.
    w = MoleculeViewer3DWidget()
    with pytest.raises(ValueError, match="Unsupported file format"):
        w.load_file(data / "fake.pdb")


def test_viewer3d_missing_file():
    w = MoleculeViewer3DWidget()
    with pytest.raises(FileNotFoundError):
        w.load_file("nonexistent.cif")


# ------------------------------------------------------------------
# Rendering sanity (no crash)
# ------------------------------------------------------------------

def test_widget3d_grab_does_not_crash():
    """widget.grab() must not raise even when OpenGL is unavailable."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.show()
    atoms = [
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 1.5, 0.0, 0.0, 0),
    ]
    widget.open_molecule(atoms)
    pixmap = widget.grab()
    assert not pixmap.isNull()


def test_viewer3d_renders_without_crash():
    w = MoleculeViewer3DWidget()
    w.load_file(data / "1979688_small.cif")
    w.resize(800, 600)
    w.show()
    pixmap = w.grab()
    assert not pixmap.isNull()


def test_label_overlay_does_not_blacken_background():
    """Regression: enabling labels must not flip the GL background to black.

    Root cause of the original bug: ``QOpenGLWidget`` renders into a private
    FBO that Qt's compositor reads.  Constructing a ``QPainter(self)`` on the
    widget rebinds the current GL render target to the paint-engine-owned
    FBO.  The buggy code did ``glClear(...)`` *before* constructing the
    ``QPainter`` and outside any ``begin/endNativePainting`` bracket, so the
    clear hit the wrong framebuffer.  The molecule then rendered into the
    paint-engine FBO that was never cleared, giving a black background with
    only the molecule + text composited on top.

    The earlier attempt to test this with ``widget.grab()`` failed because
    ``QWidget.grab()`` on ``QOpenGLWidget`` uses a *different* paint route
    (``QWidget::render``) that doesn't trigger the bug.  The reliable probe
    is :meth:`QOpenGLWidget.grabFramebuffer`, which forces a real ``paintGL``
    pass through the live compositor route and reads back the actual FBO
    Qt would composite to the screen.

    The test renders a single carbon at the centre of a 200×200 widget with
    a distinctive teal background, then reads a corner pixel both with
    labels off (control) and on (regression).  Both must show the configured
    background colour.
    """
    if not molecule3d._HAS_PYOPENGL or not molecule3d._IS_GL_WIDGET:
        pytest.skip("requires real OpenGL context")
    skip_without_real_gl()

    widget = MoleculeWidget3D()
    bg = QtGui.QColor(50, 150, 200)  # distinctive teal, far from black
    widget.set_background_color(bg)
    widget.resize(200, 200)
    widget.show()
    QtWidgets.QApplication.processEvents()

    if widget._gl_failed:
        pytest.skip("OpenGL context creation failed in this environment")
    if not hasattr(widget, "grabFramebuffer"):
        pytest.skip("QOpenGLWidget.grabFramebuffer() unavailable")

    # Single atom at origin.  It projects to the centre of the widget, so
    # corner pixels are guaranteed to be pure background.
    widget.open_molecule([Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0)])
    QtWidgets.QApplication.processEvents()

    expected = (bg.red(), bg.green(), bg.blue())
    tol = 4  # tight: glClear should give exactly the configured colour

    def corner_rgb(labels_on: bool) -> tuple[int, int, int]:
        widget.show_labels(labels_on)
        widget.update()
        QtWidgets.QApplication.processEvents()
        img = widget.grabFramebuffer()
        c = img.pixelColor(3, 3)
        return c.red(), c.green(), c.blue()

    rgb_off = corner_rgb(False)
    rgb_on = corner_rgb(True)

    def _close(actual: tuple[int, int, int]) -> bool:
        return all(abs(a - e) <= tol for a, e in zip(actual, expected))

    # Sanity: labels-off must show the configured background.  If this fails
    # the test environment can't render the GL widget at all.
    if not _close(rgb_off):
        pytest.skip(
            f"GL framebuffer readback returned {rgb_off} with labels OFF; "
            f"expected ~{expected}.  The environment cannot render GL — "
            f"the regression assertion would be meaningless here."
        )

    assert _close(rgb_on), (
        f"Corner pixel with labels ON = {rgb_on}, expected ~{expected}.  "
        f"The QPainter label overlay clobbered the GL framebuffer — likely "
        f"the QPainter was constructed outside the begin/endNativePainting "
        f"bracket, or glClear() ran before QPainter rebound the FBO."
    )


# ------------------------------------------------------------------
# Matrix helpers (unit tests; no GL context required)
# ------------------------------------------------------------------

def test_mv_matrix_shape():
    widget = MoleculeWidget3D()
    mv = widget._compute_mv_matrix()
    assert mv.shape == (4, 4)
    assert mv.dtype == np.float32


def test_proj_matrix_shape():
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    proj = widget._compute_proj_matrix()
    assert proj.shape == (4, 4)
    # Orthographic projection keeps w unchanged.
    assert proj[3, 2] == pytest.approx(0.0)
    assert proj[3, 3] == pytest.approx(1.0)


def test_screen_to_ray_viewspace_orthographic():
    widget = MoleculeWidget3D()
    widget.resize(800, 600)

    center_origin, center_dir = widget._screen_to_ray_viewspace(400.0, 300.0)
    left_origin, left_dir = widget._screen_to_ray_viewspace(200.0, 300.0)

    np.testing.assert_allclose(center_dir, [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(left_dir, [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(center_origin, [0.0, 0.0, 0.0], atol=1e-6)
    assert left_origin[0] < center_origin[0]


def test_ray_sphere_hit_viewspace_uses_ray_origin_for_ortho():
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0)])

    mv = widget._compute_mv_matrix()
    center_origin, center_dir = widget._screen_to_ray_viewspace(400.0, 300.0)
    edge_origin, edge_dir = widget._screen_to_ray_viewspace(0.0, 300.0)

    hit_center = widget._ray_sphere_hit_viewspace(
        center_origin, center_dir, widget.atoms[0].center, widget.atoms[0].display_radius, mv
    )
    hit_edge = widget._ray_sphere_hit_viewspace(
        edge_origin, edge_dir, widget.atoms[0].center, widget.atoms[0].display_radius, mv
    )

    assert hit_center is not None
    assert hit_edge is None


def test_molecule_bounds():
    widget = MoleculeWidget3D()
    widget.open_molecule([
        Atomtuple("C1", "C", -1.0, 0.0, 0.0, 0),
        Atomtuple("C2", "C",  1.0, 0.0, 0.0, 0),
    ])
    np.testing.assert_allclose(widget._molecule_center, [0.0, 0.0, 0.0], atol=0.01)
    assert widget._molecule_radius >= 1.0


# ------------------------------------------------------------------
# ADP with a real CIF (no GL required for the tensor maths)
# ------------------------------------------------------------------

def test_npd_atom_renders_as_cube():
    """Atoms with non-positive-definite ADP tensors must render as cubes.

    p21c.cif contains an Al1 atom with U33 ≈ -0.0137, which makes its U_cart
    non-positive-definite.  The atom must be routed to the cube draw list
    (not the sphere bucket) in *both* ADP and isotropic mode — same behaviour
    as the 2-D widget.
    """
    from fastmolwidget.loader import MoleculeLoader

    loader_widget = MoleculeWidget3D()
    loader = MoleculeLoader(loader_widget)
    loader.load_file(data / "p21c.cif")
    widget = loader_widget

    al1 = next(a for a in widget.atoms if a.label == "Al1")
    assert al1.u_cart is not None
    assert al1.adp_valid is False, "Al1 in p21c.cif must be flagged NPD"
    assert al1.npd_half_edge > 0.0, "NPD half-edge must be set for cube sizing"

    for show_adps in (True, False):
        widget.show_adps(show_adps)
        npd_labels = {a.label for a in widget._npd_draw_list}
        assert "Al1" in npd_labels, f"cube missing with show_adps={show_adps}"
        assert widget._cube_count > 0, "Cube index buffer must be populated"
        # 6 faces × 2 triangles × 3 indices = 36 indices per cube.
        assert widget._cube_count % 36 == 0
        assert widget._cube_count // 36 == len(widget._npd_draw_list)


def test_npd_atom_is_not_drawn_as_sphere_with_adps_off():
    """The NPD atom must not leak into the sphere bucket in isotropic mode.

    Its ``u_iso`` (trace/3) may be negative, which used to reach
    ``sqrt(u_iso)`` in the sphere-geometry builder.
    """
    from fastmolwidget.loader import MoleculeLoader

    widget = MoleculeWidget3D()
    MoleculeLoader(widget).load_file(data / "p21c.cif")
    widget.show_adps(False)

    npd_labels = {a.label for a in widget._npd_draw_list}
    adp_labels = {a.label for a in widget._adp_draw_list}
    assert npd_labels == {"Al1"}
    assert adp_labels == set()
    # Every remaining atom went to the sphere bucket.
    assert widget._sphere_count // 6 == len(widget.atoms) - 1


def test_npd_atom_hit_test_uses_cube_bounds_with_adps_off():
    """Picking an NPD atom must use the cube bound regardless of the ADP toggle."""
    from fastmolwidget.loader import MoleculeLoader

    widget = MoleculeWidget3D()
    MoleculeLoader(widget).load_file(data / "p21c.cif")
    al1 = next(a for a in widget.atoms if a.label == "Al1")

    # sqrt(3) * half-edge — the cube's bounding sphere.
    assert molecule3d._npd_bound_radius(al1) == pytest.approx(
        al1.npd_half_edge * np.sqrt(3.0)
    )
    # u_iso of an NPD atom may be negative, so the usual sphere radius is
    # unavailable — this is exactly why the dedicated bound exists.
    assert al1.npd_half_edge > 0.0


def test_adp_tensors_computed():
    """ADP atoms from a CIF must have valid u_cart tensors attached."""
    from fastmolwidget.loader import MoleculeLoader

    w = MoleculeWidget3D()
    loader = MoleculeLoader(w)
    loader.load_file(data / "1979688_small.cif")
    widget = w

    aniso_atoms = [a for a in widget.atoms if a.u_cart is not None and a.adp_valid]
    assert len(aniso_atoms) > 0
    for atom in aniso_atoms[:5]:
        assert atom.adp_A_matrix is not None
        assert atom.adp_A_matrix.shape == (3, 3)
        assert atom.adp_billboard_r > 0.0


# ------------------------------------------------------------------
# Bond hit-testing (depth ordering fix)
# ------------------------------------------------------------------

def test_ray_bond_returns_viewspace_t():
    """_ray_bond_screen must return a viewspace t comparable to atom t values.

    Specifically, a bond whose midpoint is closer to the camera (smaller
    viewspace z absolute value) must return a *smaller* t than one farther away.
    """
    widget = MoleculeWidget3D()
    widget.resize(800, 600)

    # Two atoms on screen centre so bonds project through the click point.
    widget.open_molecule([
        Atomtuple("C1", "C", -0.5, 0.0, 0.0, 0),
        Atomtuple("C2", "C",  0.5, 0.0, 0.0, 0),
        Atomtuple("C3", "C", -0.5, 0.0, -2.0, 0),
        Atomtuple("C4", "C",  0.5, 0.0, -2.0, 0),
    ])

    mv = widget._compute_mv_matrix()
    proj = widget._compute_proj_matrix()

    p1_near = widget.atoms[0].center
    p2_near = widget.atoms[1].center
    p1_far  = widget.atoms[2].center
    p2_far  = widget.atoms[3].center

    # Click exactly at the screen centre
    sx, sy = 400.0, 300.0
    t_near = widget._ray_bond_screen(sx, sy, p1_near, p2_near, mv, proj)
    t_far  = widget._ray_bond_screen(sx, sy, p1_far,  p2_far,  mv, proj)

    assert t_near is not None, "Near bond should register a hit"
    assert t_far  is not None, "Far bond should register a hit"
    # Near bond is closer to the camera → smaller t.
    assert t_near < t_far, (
        f"Near bond t={t_near:.3f} must be less than far bond t={t_far:.3f}"
    )


def test_ray_bond_returns_interpolated_t_for_slanted_bond():
    """_ray_bond_screen interpolates viewspace t at the click point.

    A slanted bond whose endpoints are at very different z-values must return
    a t value that is interpolated at the projection of the click point onto
    the screen-space line segment — not the average of the endpoint depths.
    """
    widget = MoleculeWidget3D()
    widget.resize(800, 600)

    # Bond runs from (−1, 0, 0) to (1, 0, −4) — large z difference.
    widget.open_molecule([
        Atomtuple("C1", "C", -1.0, 0.0,  0.0, 0),
        Atomtuple("C2", "C",  1.0, 0.0, -4.0, 0),
    ])

    mv   = widget._compute_mv_matrix()
    proj = widget._compute_proj_matrix()

    # Project both endpoints to screen.
    def project(pos):
        p4 = np.array([*pos, 1.0], dtype=np.float32)
        eye  = mv @ p4
        clip = proj @ eye
        ndc  = clip[:3] / clip[3]
        w, h = widget.width(), widget.height()
        return np.array(
            [(ndc[0] + 1.0) * 0.5 * w, (1.0 - ndc[1]) * 0.5 * h],
            dtype=np.float32,
        ), float(eye[2])

    sp1, z1 = project(widget.atoms[0].center)
    sp2, z2 = project(widget.atoms[1].center)

    # Click one-quarter of the way along the screen segment.
    click = sp1 + 0.25 * (sp2 - sp1)
    sx, sy = float(click[0]), float(click[1])

    t_result = widget._ray_bond_screen(sx, sy, widget.atoms[0].center, widget.atoms[1].center, mv, proj)
    assert t_result is not None, "Bond should register a hit at the one-quarter point"

    # The expected viewspace t at parametric 0.25 along the segment.
    z_expected = z1 + 0.25 * (z2 - z1)
    t_expected = -z_expected
    assert abs(t_result - t_expected) < 0.5, (
        f"Interpolated t={t_result:.3f} should be near expected t={t_expected:.3f}"
    )


def test_bond_selected_when_in_front_of_atom():
    """Clicking on a bond in front of an atom selects the bond, not the atom.

    The old code tested bonds only when no atom was hit; this test verifies
    that a bond closer to the camera wins over an atom behind it by comparing
    the viewspace t values returned by each hit-tester directly.
    """
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.show_adps(False)  # use sphere hit-testing, simpler geometry

    # Atom at (0, 0, -5) — behind the bond in view space.
    # Bond C1–C2 runs along X at z=0 (i.e. closer to camera).
    #
    # In view space the camera looks along -Z, so z=0 > z=–5 (closer).
    # The atom's world position (0,0,-5) will be rotated by the MV matrix but
    # the bond (along X at z=0) is effectively in the near plane.
    # We place the bond along the screen midline so the click hits it.
    widget.open_molecule([
        Atomtuple("N1", "N",  0.0, 0.0, -5.0, 0),  # farther atom (behind bond)
        Atomtuple("C1", "C", -0.5, 0.0,  0.0, 0),  # bond endpoint (near)
        Atomtuple("C2", "C",  0.5, 0.0,  0.0, 0),  # bond endpoint (near)
    ])

    mv   = widget._compute_mv_matrix()
    proj = widget._compute_proj_matrix()

    # Project the far atom to find its screen position, then click there.
    # That pixel should be covered by the near bond, so the bond wins.
    pos4 = np.array([0.0, 0.0, -5.0, 1.0], dtype=np.float32)
    clip = proj @ (mv @ pos4)
    ndc  = clip[:3] / clip[3]
    w, h = widget.width(), widget.height()
    sx = (ndc[0] + 1.0) * 0.5 * w
    sy = (1.0 - ndc[1]) * 0.5 * h

    # Test the hit-testing methods directly (no QMouseEvent required).
    ray_origin, ray_dir = widget._screen_to_ray_viewspace(sx, sy)

    # Compute t for the far atom sphere.
    t_atom = widget._ray_sphere_hit_viewspace(
        ray_origin, ray_dir, widget.atoms[0].center,
        widget.atoms[0].display_radius, mv
    )

    # Compute t for the near bond (C1–C2).
    t_bond = widget._ray_bond_screen(
        sx, sy, widget.atoms[1].center, widget.atoms[2].center, mv, proj
    )

    assert t_atom is not None, "Far atom should be hit"
    assert t_bond is not None, "Near bond should register a hit"
    # Bond is closer → smaller t.
    assert t_bond < t_atom, (
        f"Near bond t={t_bond:.3f} must be less than far atom t={t_atom:.3f}"
    )


# ------------------------------------------------------------------
# Hover labels (atom name + bond distance)
# ------------------------------------------------------------------

from qtpy import QtCore  # noqa: E402  (used by the hover tests below)


def _project_to_screen(widget: MoleculeWidget3D, world_pos: np.ndarray) -> tuple[float, float]:
    """Project a world-space point to widget screen coordinates."""
    mv = widget._compute_mv_matrix()
    proj = widget._compute_proj_matrix()
    p4 = np.array([*world_pos, 1.0], dtype=np.float32)
    clip = proj @ (mv @ p4)
    ndc = clip[:3] / clip[3]
    w, h = widget.width(), widget.height()
    return (ndc[0] + 1.0) * 0.5 * w, (1.0 - ndc[1]) * 0.5 * h


def _make_two_atom_widget3d(label1: str = "C1", elem1: str = "C",
                            label2: str = "O1", elem2: str = "O",
                            dx: float = 1.5) -> MoleculeWidget3D:
    """Build a sized 3-D widget with two atoms ``dx`` Å apart on the X axis."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple(label1, elem1, 0.0, 0.0, 0.0, 0),
        Atomtuple(label2, elem2, dx,  0.0, 0.0, 0),
    ])
    return widget


def test_hover_atom_sets_hover_label_3d():
    widget = _make_two_atom_widget3d()
    sx, sy = _project_to_screen(widget, widget.atoms[0].center)

    widget._update_hover(QtCore.QPointF(sx, sy))
    assert widget._hover_atom_label == "C1"
    # Atom hover wins → no bond hover state.
    assert widget._hover_bond is None
    assert widget._hover_bond_distance is None
    assert widget._hover_cursor is None


def test_hover_bond_records_distance_in_angstrom_3d():
    widget = _make_two_atom_widget3d(dx=1.5)
    a, b = widget.atoms[0], widget.atoms[1]
    sx1, sy1 = _project_to_screen(widget, a.center)
    sx2, sy2 = _project_to_screen(widget, b.center)
    mx, my = (sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0

    widget._update_hover(QtCore.QPointF(mx, my))
    assert widget._hover_bond == ("C1", "O1")
    assert widget._hover_bond_distance == pytest.approx(1.5, abs=1e-3)
    assert widget._hover_cursor is not None
    assert widget._hover_cursor.x() == pytest.approx(mx)
    assert widget._hover_cursor.y() == pytest.approx(my)
    assert widget._hover_atom_label is None


def test_hover_atom_priority_over_bond_3d():
    """When the cursor sits over an atom, atom hover wins over bond hover."""
    widget = _make_two_atom_widget3d(dx=1.5)
    sx, sy = _project_to_screen(widget, widget.atoms[0].center)

    widget._update_hover(QtCore.QPointF(sx, sy))
    assert widget._hover_atom_label == "C1"
    assert widget._hover_bond is None


def test_hover_excludes_hidden_hydrogens_3d():
    """A bond whose endpoint is a hidden hydrogen must not be hoverable."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("H1", "H", 1.0, 0.0, 0.0, 0),
    ])
    widget.show_hydrogens(False)

    # Cursor over the hidden hydrogen position.
    sx, sy = _project_to_screen(widget, widget.atoms[1].center)
    widget._update_hover(QtCore.QPointF(sx, sy))
    assert widget._hover_atom_label is None
    assert widget._hover_bond is None

    # Cursor on the bond midpoint between C1 and the hidden H1.
    sx1, sy1 = _project_to_screen(widget, widget.atoms[0].center)
    mx, my = (sx + sx1) / 2.0, (sy + sy1) / 2.0
    widget._update_hover(QtCore.QPointF(mx, my))
    assert widget._hover_bond is None


def test_leave_event_clears_hover_state_3d():
    widget = _make_two_atom_widget3d(dx=1.5)
    a, b = widget.atoms[0], widget.atoms[1]
    sx1, sy1 = _project_to_screen(widget, a.center)
    sx2, sy2 = _project_to_screen(widget, b.center)
    widget._update_hover(QtCore.QPointF((sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0))
    assert widget._hover_bond is not None

    widget.leaveEvent(QtCore.QEvent(QtCore.QEvent.Type.Leave))
    assert widget._hover_atom_label is None
    assert widget._hover_bond is None
    assert widget._hover_bond_distance is None
    assert widget._hover_cursor is None


def test_drag_clears_hover_state_3d():
    """A mouse drag must suppress both atom and bond hover labels."""
    widget = _make_two_atom_widget3d(dx=1.5)
    a, b = widget.atoms[0], widget.atoms[1]
    sx1, sy1 = _project_to_screen(widget, a.center)
    sx2, sy2 = _project_to_screen(widget, b.center)
    mx, my = (sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0
    widget._update_hover(QtCore.QPointF(mx, my))
    assert widget._hover_bond is not None

    # Simulate the start of a left-button drag.
    widget._lastPos = QtCore.QPointF(mx, my)
    drag_event = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseMove,
        QtCore.QPointF(mx + 30, my + 30),
        QtCore.QPointF(mx + 30, my + 30),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    widget.mouseMoveEvent(drag_event)

    assert widget._hover_atom_label is None
    assert widget._hover_bond is None
    assert widget._hover_bond_distance is None
    assert widget._hover_cursor is None


def test_hover_state_default_values_3d():
    """Newly constructed widget must have no hover state set."""
    widget = MoleculeWidget3D()
    assert widget._hover_atom_label is None
    assert widget._hover_bond is None
    assert widget._hover_bond_distance is None
    assert widget._hover_cursor is None
    # Mouse tracking must be enabled so hover events fire without a button.
    assert widget.hasMouseTracking() is True


# ------------------------------------------------------------------
# Save-image button (3D viewer)
# ------------------------------------------------------------------

def test_save_image_button_exists_3d():
    """MoleculeViewer3DWidget must have a Save Image button."""
    w = MoleculeViewer3DWidget()
    assert hasattr(w, '_save_image_button')
    assert isinstance(w._save_image_button, QtWidgets.QPushButton)


def test_save_image_preserves_labels_off_3d(tmp_path, monkeypatch):
    """Labels must remain off during and after saving when they were off."""
    w = MoleculeViewer3DWidget()
    w.load_file(data / 'test_molecule.xyz')
    w.render_widget.show_labels(False)

    labels_during: list[bool] = []

    def _mock_save(path, **kwargs):
        labels_during.append(w.render_widget.labels)

    monkeypatch.setattr(w.render_widget, 'save_image', _mock_save)
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        'getSaveFileName',
        staticmethod(lambda *a, **kw: (str(tmp_path / 'out.png'), 'PNG Image (*.png)')),
    )

    w._save_image_button.click()

    assert labels_during == [False], "Labels must stay False during save_image()"
    assert w.render_widget.labels is False, "Labels must still be False after save"


def test_save_image_preserves_labels_on_3d(tmp_path, monkeypatch):
    """Labels must remain on during and after saving when they were on."""
    w = MoleculeViewer3DWidget()
    w.load_file(data / 'test_molecule.xyz')
    w.render_widget.show_labels(True)

    labels_during: list[bool] = []

    def _mock_save(path, **kwargs):
        labels_during.append(w.render_widget.labels)

    monkeypatch.setattr(w.render_widget, 'save_image', _mock_save)
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        'getSaveFileName',
        staticmethod(lambda *a, **kw: (str(tmp_path / 'out.png'), 'PNG Image (*.png)')),
    )

    w._save_image_button.click()

    assert labels_during == [True], "Labels must stay True during save_image()"
    assert w.render_widget.labels is True, "Labels must still be True after save"


def test_save_image_cancelled_does_not_call_save_3d(monkeypatch):
    """Cancelling the file dialog must not trigger save_image at all."""
    w = MoleculeViewer3DWidget()
    called = []

    monkeypatch.setattr(w.render_widget, 'save_image', lambda *a, **kw: called.append(1))
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        'getSaveFileName',
        staticmethod(lambda *a, **kw: ('', '')),  # user cancelled
    )

    w._save_image_button.click()

    assert called == [], "save_image must not be called when dialog is cancelled"


def test_save_image_3d_labels_appear_in_file(tmp_path):
    """Labels must be visible in the saved PNG when labels are enabled (3D).

    Uses grabFramebuffer() + QPainter overlay path.  Skipped on headless CI
    where no real OpenGL context is available.

    Saves the same scene twice (labels off / on), then counts pixels that
    differ between the two images.  Text glyphs produce a visible difference,
    regardless of the specific label colour value.
    """
    import numpy as np
    from PIL import Image

    if not molecule3d._HAS_PYOPENGL or not molecule3d._IS_GL_WIDGET:
        pytest.skip("requires real OpenGL context")
    skip_without_real_gl()

    widget = MoleculeWidget3D()
    widget.resize(400, 300)
    widget.show()
    QtWidgets.QApplication.processEvents()

    if widget._gl_failed:
        pytest.skip("OpenGL context creation failed in this environment")
    if not hasattr(widget, "grabFramebuffer"):
        pytest.skip("QOpenGLWidget.grabFramebuffer() unavailable")

    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 1.5, 0.0, 0.0, 0),
    ])
    QtWidgets.QApplication.processEvents()

    # Verify grabFramebuffer returns something useful (not a blank/zero image).
    fb = widget.grabFramebuffer()
    if fb.isNull() or fb.bits() is None:
        pytest.skip("grabFramebuffer returned a null image — GL not rendering")
    bits = fb.bits()
    if hasattr(bits, "setsize"):  # PyQt returns an unsized sip.voidptr
        bits.setsize(fb.sizeInBytes())
    fb_arr = np.frombuffer(bits, dtype=np.uint8).reshape(fb.height(), fb.width(), 4)
    if fb_arr.max() < 10:
        pytest.skip("grabFramebuffer returned a blank image — GL not rendering")

    path_off = tmp_path / 'labels_off_3d.png'
    path_on  = tmp_path / 'labels_on_3d.png'

    widget.show_labels(False)
    widget.save_image(path_off, image_scale=1.0)

    widget.show_labels(True)
    widget.save_image(path_on,  image_scale=1.0)

    arr_off = np.array(Image.open(path_off).convert('RGB'))
    arr_on  = np.array(Image.open(path_on).convert('RGB'))

    diff = np.abs(arr_on.astype(int) - arr_off.astype(int)).sum(axis=2)
    n_changed = int((diff > 5).sum())

    assert n_changed > 50, (
        f"Expected significant pixel differences when labels are ON "
        f"(only {n_changed} pixels changed — labels may not be rendered "
        f"into the saved 3D image)."
    )


def test_atom_labels_render_readable_glyphs_3d():
    """Labels overlaid on the GL widget must render as actual glyph shapes,
    not as the empty ``.notdef`` rectangle ("tofu") that Qt's OpenGL paint
    engine substitutes when it cannot rasterise a font.

    Approach:
    1. Build the same label string ("C1") on a transparent ``QImage`` with
       the *same* ``QFont`` using the raster paint engine — this is the
       ground-truth glyph mask (always correct because raster rendering
       does not go through GL).
    2. Read the live widget framebuffer with labels OFF (control) and ON
       (regression).  Subtract the two to isolate the pixels added by the
       label overlay.
    3. Compare the diff mask against the reference glyph mask:
       - The overlapping pixel count must be a significant fraction of the
         reference mask area (proves real glyphs were drawn).
       - The diff mask must NOT look like a filled or outlined rectangle
         (which is what tofu glyphs produce).  We test this by checking
         that the diff mask is *not* a near-perfect axis-aligned box: the
         ratio of mask pixels to bounding-box area for "C1" rendered with
         a normal font is well below 1.0 (lots of empty interior + curved
         strokes), whereas a tofu rectangle outline gives a ratio close to
         the box's perimeter/area which is also low — so we additionally
         require shape correlation with the reference glyph.
    """
    if not molecule3d._HAS_PYOPENGL or not molecule3d._IS_GL_WIDGET:
        pytest.skip("requires real OpenGL context")
    skip_without_real_gl()

    widget = MoleculeWidget3D()
    bg = QtGui.QColor(255, 255, 255)
    widget.set_background_color(bg)
    widget.resize(400, 300)
    widget.show()
    QtWidgets.QApplication.processEvents()

    if widget._gl_failed:
        pytest.skip("OpenGL context creation failed in this environment")
    if not hasattr(widget, "grabFramebuffer"):
        pytest.skip("QOpenGLWidget.grabFramebuffer() unavailable")

    # Single carbon at origin so the label sits near widget centre.
    widget.open_molecule([Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0)])
    QtWidgets.QApplication.processEvents()

    def grab_rgb(labels_on: bool) -> np.ndarray:
        widget.show_labels(labels_on)
        widget.update()
        QtWidgets.QApplication.processEvents()
        img = widget.grabFramebuffer()
        if img is None or img.isNull():
            pytest.skip("grabFramebuffer() returned a null image (no GL context)")
        img = img.convertToFormat(
            QtGui.QImage.Format.Format_RGB32
        )
        h, w = img.height(), img.width()
        buf = img.constBits()
        if buf is None:
            pytest.skip("constBits() returned None (GL context unavailable)")
        if hasattr(buf, "setsize"):
            buf.setsize(img.sizeInBytes())  # PyQt5/6 path
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
        # Drop the unused alpha-byte slot of Format_RGB32 → RGB.
        return arr[:, :, [2, 1, 0]].copy()

    rgb_off = grab_rgb(False)
    rgb_on = grab_rgb(True)

    if rgb_off.max() < 10:
        pytest.skip("framebuffer empty — GL not actually rendering")

    # Pixels that changed when labels were turned on.
    diff = np.abs(rgb_on.astype(int) - rgb_off.astype(int)).sum(axis=2)
    label_mask = diff > 20
    if not label_mask.any():
        pytest.fail("No label pixels appeared when labels were enabled.")

    # Build the ground-truth glyph reference using the raster engine.
    label_text = "C1"
    base_size = max(1, widget.fontsize)
    font = QtGui.QFont()
    font.setPixelSize(base_size)
    metrics = QtGui.QFontMetrics(font)
    tw = metrics.horizontalAdvance(label_text)
    th = metrics.height()
    pad = 4
    ref_w, ref_h = tw + 2 * pad, th + 2 * pad
    ref_img = QtGui.QImage(
        ref_w, ref_h, QtGui.QImage.Format.Format_ARGB32_Premultiplied
    )
    ref_img.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(ref_img)
    try:
        p.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
        p.setFont(font)
        p.setPen(widget.label_color)
        p.drawText(pad, pad + metrics.ascent(), label_text)
    finally:
        p.end()
    ref_ptr = ref_img.constBits()
    if hasattr(ref_ptr, "setsize"):
        ref_ptr.setsize(ref_img.sizeInBytes())
    ref_arr = np.frombuffer(ref_ptr, dtype=np.uint8).reshape(ref_h, ref_w, 4)
    ref_mask = ref_arr[:, :, 3] > 32  # alpha-based glyph mask
    ref_pixels = int(ref_mask.sum())
    assert ref_pixels > 20, "raster glyph reference is empty — test broken"

    # Crop the live label region from the diff mask using the bounding box
    # of the differing pixels (much more robust than projecting screen
    # coords because the label is offset a few pixels from the atom).
    ys, xs = np.where(label_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = label_mask[y0:y1, x0:x1]
    crop_pixels = int(crop.sum())

    # --- Assertion 1 ---------------------------------------------------
    # Number of changed pixels must be in the same order of magnitude as
    # the reference glyph.  A tofu rectangle outline for "C1" at 18 px
    # pixel-size is roughly 2*(width + height) ≈ 60–80 pixels; a rendered
    # "C1" glyph fill is typically 80–200 pixels.  We require enough
    # changed pixels that *something* is drawn, then we test the shape.
    assert crop_pixels >= max(20, ref_pixels // 3), (
        f"Only {crop_pixels} label pixels detected (reference glyph has "
        f"{ref_pixels}). The label overlay is missing or near-empty."
    )

    # --- Assertion 2 ---------------------------------------------------
    # Rule out tofu (a hollow rectangle with empty interior).  For an
    # axis-aligned hollow rectangle, every pixel of the mask lies on the
    # bounding-box border; the interior pixel count is 0.  A real glyph
    # like "C1" has substantial interior content (the bowl of "C" is open
    # but the strokes themselves have thickness, and "1" is essentially
    # a filled line).  We measure the *interior fill ratio*: the fraction
    # of mask pixels that are NOT on the outermost 1-pixel border of the
    # bounding box.  A hollow rectangle gives 0; a filled glyph gives
    # close to 1.
    ch, cw = crop.shape
    if ch < 4 or cw < 4:
        pytest.fail(
            f"Label region too small ({cw}×{ch}) — cannot distinguish "
            f"a tofu rectangle from real glyphs."
        )
    interior = crop[1:-1, 1:-1]
    interior_pixels = int(interior.sum())
    interior_ratio = interior_pixels / max(1, crop_pixels)
    assert interior_ratio > 0.5, (
        f"Label mask looks like a hollow rectangle (interior_ratio="
        f"{interior_ratio:.2f}, crop={cw}×{ch}, pixels={crop_pixels}). "
        f"Glyphs are likely rendering as ‘.notdef’ tofu rectangles."
    )

    # --- Assertion 3 ---------------------------------------------------
    # Shape sanity: the live label crop must broadly resemble the
    # reference glyph.  We compare *aspect ratios* — a "C1" glyph is much
    # wider than tall (≈ 1.3–1.7); a single tofu rectangle for two chars
    # would have a similar aspect, but a full filled rectangle would too,
    # so the aspect alone is not enough — combined with the interior_ratio
    # check above, however, it is decisive.
    live_aspect = cw / ch
    ref_aspect = ref_w / ref_h
    # Allow a generous 50 % tolerance — exact pixel sizes vary across
    # platforms / DPI but the overall proportion must be sane.
    assert 0.5 * ref_aspect <= live_aspect <= 2.0 * ref_aspect, (
        f"Label aspect ratio {live_aspect:.2f} differs wildly from the "
        f"reference glyph aspect {ref_aspect:.2f} — labels are not being "
        f"rendered as text."
    )


# ------------------------------------------------------------------
# align_best_view – 3D renderer
# ------------------------------------------------------------------

def test_align_best_view_is_rotation_matrix_3d():
    """align_best_view() must yield a valid rotation matrix (det≈1, R@Rᵀ≈I)."""
    widget = MoleculeWidget3D()
    atoms = [
        Atomtuple("C1", "C",  0.0,  0.0, 0.0, 0),
        Atomtuple("C2", "C",  3.0,  0.0, 0.0, 0),
        Atomtuple("C3", "C",  1.5,  2.0, 0.0, 0),
        Atomtuple("C4", "C",  1.5,  1.0, 1.0, 0),
        Atomtuple("O1", "O", -1.0, -1.0, 2.0, 0),
    ]
    widget.open_molecule(atoms)
    widget.align_best_view()

    R = widget._rot_matrix.astype(np.float64)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-5)


def test_align_best_view_planar_atoms_z_is_thin_direction_3d():
    """For atoms in the XY plane the camera Z row must align with original Z."""
    widget = MoleculeWidget3D()
    atoms = [
        Atomtuple("C1", "C", -5.0,  0.0, 0.0, 0),
        Atomtuple("C2", "C",  5.0,  0.0, 0.0, 0),
        Atomtuple("C3", "C",  0.0,  5.0, 0.0, 0),
        Atomtuple("C4", "C",  0.0, -5.0, 0.0, 0),
    ]
    widget.open_molecule(atoms)
    widget.align_best_view()

    z_camera = widget._rot_matrix[2]
    assert abs(abs(z_camera[2]) - 1.0) < 1e-4


def test_align_best_view_noop_on_empty_3d():
    """align_best_view() must not crash or alter rotation on an empty widget."""
    widget = MoleculeWidget3D()
    widget.align_best_view()
    np.testing.assert_array_equal(widget._rot_matrix, np.eye(3, dtype=np.float32))


def test_align_best_view_noop_on_single_atom_3d():
    """align_best_view() must leave rotation unchanged with a single atom."""
    widget = MoleculeWidget3D()
    widget.open_molecule([Atomtuple("C1", "C", 1.0, 2.0, 3.0, 0)])
    widget.align_best_view()
    np.testing.assert_array_equal(widget._rot_matrix, np.eye(3, dtype=np.float32))


def test_align_best_view_hydrogen_filter_3d():
    """H atoms must not influence PCA when show_hydrogens_flag is False."""
    widget = MoleculeWidget3D()
    widget.show_hydrogens(False)

    # Heavy atoms: flat in XY (no Z spread)
    # H atoms: far out in Z – would distort PCA if included
    atoms = [
        Atomtuple("C1", "C", -5.0,  0.0,  0.0, 0),
        Atomtuple("C2", "C",  5.0,  0.0,  0.0, 0),
        Atomtuple("C3", "C",  0.0,  3.0,  0.0, 0),
        Atomtuple("C4", "C",  0.0, -3.0,  0.0, 0),
        Atomtuple("H1", "H",  0.0,  0.0, 20.0, 0),
        Atomtuple("H2", "H",  0.0,  0.0,-20.0, 0),
    ]
    widget.open_molecule(atoms)
    widget.align_best_view()

    z_camera = widget._rot_matrix[2]
    assert abs(abs(z_camera[2]) - 1.0) < 1e-4


def test_align_best_view_in_protocol():
    """MoleculeWidget3D must still satisfy MoleculeWidgetProtocol after adding align_best_view."""
    widget = MoleculeWidget3D()
    assert isinstance(widget, MoleculeWidgetProtocol)
    assert hasattr(MoleculeWidgetProtocol, "align_best_view")


def test_align_best_view_rot_matrix_changes_3d():
    """After align_best_view() the rotation matrix must differ from identity."""
    widget = MoleculeWidget3D()
    # Atoms that are clearly tilted: main spread is along (1,1,1) diagonal
    atoms = [
        Atomtuple("C1", "C", -4.0, -4.0, -4.0, 0),
        Atomtuple("C2", "C",  4.0,  4.0,  4.0, 0),
        Atomtuple("C3", "C", -4.0,  0.0,  0.0, 0),
        Atomtuple("C4", "C",  4.0,  0.0,  0.0, 0),
    ]
    widget.open_molecule(atoms)
    widget.align_best_view()

    # The rotation matrix must not equal the identity
    assert not np.allclose(widget._rot_matrix, np.eye(3, dtype=np.float32), atol=1e-3)


# ------------------------------------------------------------------
# set_visible_parts / partsChanged (MoleculeWidget3D)
# ------------------------------------------------------------------

class TestVisibleParts3D:
    """Tests for the disorder-part filter in MoleculeWidget3D."""

    def _make_atoms(self):
        return [
            Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
            Atomtuple("C2", "C", 1.5, 0.0, 0.0, 1),
            Atomtuple("C3", "C", 3.0, 0.0, 0.0, 2),
        ]

    def test_available_parts_after_open_molecule(self):
        widget = MoleculeWidget3D()
        widget.open_molecule(self._make_atoms())
        assert widget.available_parts == frozenset({0, 1, 2})

    def test_visible_parts_default_is_none(self):
        widget = MoleculeWidget3D()
        widget.open_molecule(self._make_atoms())
        assert widget._visible_parts is None

    def test_parts_changed_signal_emitted(self):
        widget = MoleculeWidget3D()
        received: list[frozenset] = []
        widget.partsChanged.connect(received.append)
        widget.open_molecule(self._make_atoms())
        assert len(received) == 1
        assert received[0] == frozenset({0, 1, 2})

    def test_set_visible_parts_filters_sphere_geometry(self):
        widget = MoleculeWidget3D()
        widget.open_molecule(self._make_atoms())
        widget.set_visible_parts({0, 1})
        # Only atoms with part 0 or 1 should be in the sphere geometry.
        # We check via available_parts and _visible_parts consistency.
        assert widget._visible_parts == {0, 1}

    def test_set_visible_parts_none_shows_all(self):
        widget = MoleculeWidget3D()
        widget.open_molecule(self._make_atoms())
        widget.set_visible_parts({0})
        widget.set_visible_parts(None)
        assert widget._visible_parts is None

    def test_set_visible_parts_empty_hides_all(self):
        widget = MoleculeWidget3D()
        widget.open_molecule(self._make_atoms())
        widget.set_visible_parts(set())
        assert widget._visible_parts == set()

    def test_parts_reset_on_new_open_molecule(self):
        widget = MoleculeWidget3D()
        widget.open_molecule(self._make_atoms())
        widget.set_visible_parts({0})
        # Loading a new molecule must reset _visible_parts to None.
        widget.open_molecule([Atomtuple("N1", "N", 0.0, 0.0, 0.0, 0)])
        assert widget._visible_parts is None
        assert widget.available_parts == frozenset({0})


# ------------------------------------------------------------------
# set_visible_parts / partsChanged (MoleculeViewer3DWidget)
# ------------------------------------------------------------------

class TestViewerPartControls3D:
    """Tests for the part-filter UI in MoleculeViewer3DWidget."""

    def _disordered_atoms(self):
        return [
            Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
            Atomtuple("C2", "C", 1.5, 0.0, 0.0, 1),
            Atomtuple("C3", "C", 3.0, 0.0, 0.0, 2),
        ]

    def test_part_container_hidden_when_no_disorder(self):
        viewer = MoleculeViewer3DWidget()
        viewer._render_widget.open_molecule([Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0)])
        assert viewer._part_widget.isHidden()

    def test_part_container_shown_when_disorder_present(self):
        viewer = MoleculeViewer3DWidget()
        viewer._render_widget.open_molecule(self._disordered_atoms())
        assert not viewer._part_widget.isHidden()

    def test_combo_has_correct_items(self):
        viewer = MoleculeViewer3DWidget()
        viewer._render_widget.open_molecule(self._disordered_atoms())
        assert viewer._part_widget.checked_values() == [0, 1, 2]

    def test_unchecking_part_calls_set_visible_parts(self):
        viewer = MoleculeViewer3DWidget()
        viewer._render_widget.open_molecule(self._disordered_atoms())
        # Simulate unticking Part 2 (index 2 in the model).
        item = viewer._part_widget._combo.model().item(2)
        from qtpy.QtCore import Qt
        item.setCheckState(Qt.CheckState.Unchecked)
        assert 2 not in (viewer._render_widget._visible_parts or set())

    def test_all_checked_passes_none_to_renderer(self):
        """When all parts are ticked the renderer receives None (no filter)."""
        viewer = MoleculeViewer3DWidget()
        viewer._render_widget.open_molecule(self._disordered_atoms())
        # All should be ticked → visible_parts is None
        assert viewer._render_widget._visible_parts is None

    def test_part_container_hidden_after_single_part_reload(self):
        viewer = MoleculeViewer3DWidget()
        viewer._render_widget.open_molecule(self._disordered_atoms())
        assert not viewer._part_widget.isHidden()
        # Reload with a single-part structure
        viewer._render_widget.open_molecule([Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0)])
        assert viewer._part_widget.isHidden()



# ------------------------------------------------------------------
# Interactive disorder-moiety dragging (Ctrl+drag)
# ------------------------------------------------------------------

def _make_chain_widget3d() -> MoleculeWidget3D:
    """Anchor C1 - moiety C2 - moiety C3, a straight chain along X."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("C2", "C", 1.5, 0.0, 0.0, 0),
        Atomtuple("C3", "C", 3.0, 0.0, 0.0, 0),
    ])
    return widget


def _ctrl_left_mouse_event(event_type, pos) -> QtGui.QMouseEvent:
    return QtGui.QMouseEvent(
        event_type,
        pos,
        pos,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )


def _bond_angle(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float:
    """Angle a-vertex-b in radians, used to check riding geometry."""
    u = np.asarray(a, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    v = np.asarray(b, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    cos = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def test_ctrl_drag_no_selection_drags_whole_molecule_as_free_body():
    """No anchor selected: Ctrl+drag treats the whole connected molecule as
    a free body and still creates a permanent part-2 duplicate."""
    widget = _make_chain_widget3d()
    assert not widget.selected_atoms
    n_atoms_before = len(widget.atoms)

    sx, sy = _project_to_screen(widget, widget.atoms[2].center)
    pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, pos))
    # Duplication only happens once real movement is confirmed, never on a
    # plain Ctrl+click - a move event at the same position is enough.
    widget.mouseMoveEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseMove, pos))

    assert widget._disorder_drag_session is not None
    # Every original atom duplicated: C1, C2, C3 -> +3 new atoms.
    assert len(widget.atoms) == n_atoms_before + 3
    labels = {a.label for a in widget.atoms}
    assert {"C1B", "C2B", "C3B"} <= labels
    parts = {a.label: a.part for a in widget.atoms}
    assert parts["C1"] == 1 and parts["C2"] == 1 and parts["C3"] == 1
    assert parts["C1B"] == 2 and parts["C2B"] == 2 and parts["C3B"] == 2


def test_ctrl_click_without_movement_does_not_duplicate_anything():
    """A plain Ctrl+click (press+release, no movement) must not split
    anything - it is ordinary add/remove-from-selection."""
    widget = _make_chain_widget3d()
    widget.selected_atoms = {"C1"}
    c3 = next(a for a in widget.atoms if a.label == "C3")
    n_atoms_before = len(widget.atoms)

    sx, sy = _project_to_screen(widget, c3.center)
    pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, pos))
    assert widget._disorder_drag_session is None
    widget.mouseReleaseEvent(QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonRelease, pos, pos,
        QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    ))

    assert len(widget.atoms) == n_atoms_before
    # Ordinary Ctrl+click semantics: C3 toggled into the selection.
    assert "C3" in widget.selected_atoms


def test_ctrl_drag_duplicates_moiety_and_keeps_originals_fixed():
    """Ctrl+drag on C3 (with C1 selected as anchor) never moves C2/C3
    themselves; a permanent part-2 duplicate is dragged instead."""
    widget = _make_chain_widget3d()
    widget.selected_atoms = {"C1"}
    c1 = next(a for a in widget.atoms if a.label == "C1")
    c2_before = next(a for a in widget.atoms if a.label == "C2").center.copy()
    c3_before = next(a for a in widget.atoms if a.label == "C3").center.copy()

    press_pos_world = next(a for a in widget.atoms if a.label == "C3").center
    sx, sy = _project_to_screen(widget, press_pos_world)
    press_pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, press_pos))
    assert widget._disorder_drag_session is None  # not yet - press alone never starts it

    target_world = c1.center + np.array([0.0, 3.0, 0.0], dtype=np.float32)
    tx, ty = _project_to_screen(widget, target_world)
    move_pos = QtCore.QPointF(tx, ty)
    widget.mouseMoveEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseMove, move_pos))

    assert widget._disorder_drag_session is not None
    assert widget._disorder_drag_session.mode == 'elastic'

    by_label = {a.label: a for a in widget.atoms}
    assert "C2B" in by_label and "C3B" in by_label
    assert by_label["C2"].part == 1 and by_label["C3"].part == 1
    assert by_label["C2B"].part == 2 and by_label["C3B"].part == 2
    # Anchor is not duplicated.
    assert not any(a.label == "C1B" for a in widget.atoms)

    # Originals never moved.
    assert by_label["C2"].center == pytest.approx(c2_before, abs=1e-9)
    assert by_label["C3"].center == pytest.approx(c3_before, abs=1e-9)
    assert by_label["C1"].center == pytest.approx(np.array([0.0, 0.0, 0.0]), abs=1e-9)
    # The duplicate moved towards the target instead.
    assert by_label["C3B"].center[1] > 1.0
    assert float(np.linalg.norm(by_label["C2B"].center - c1.center)) == pytest.approx(1.5, abs=0.1)
    assert float(
        np.linalg.norm(by_label["C3B"].center - by_label["C2B"].center)
    ) == pytest.approx(1.5, abs=0.1)

    widget.mouseReleaseEvent(QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonRelease,
        move_pos, move_pos,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    ))
    assert widget._disorder_drag_session is None
    # The split is permanent: still there after release.
    assert any(a.label == "C3B" for a in widget.atoms)


def test_ctrl_drag_again_reuses_existing_duplicate():
    """Re-dragging the original atom must not create a second duplicate, and
    must move that original (part 1) itself so both halves of the split can
    be positioned independently."""
    widget = _make_chain_widget3d()
    widget.selected_atoms = {"C1"}
    c3 = next(a for a in widget.atoms if a.label == "C3")

    sx, sy = _project_to_screen(widget, c3.center)
    pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, pos))
    widget.mouseMoveEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseMove, pos))
    assert widget._disorder_drag_session is not None
    widget.mouseReleaseEvent(QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonRelease, pos, pos,
        QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    ))
    n_atoms_after_first_drag = len(widget.atoms)

    # Grab the original C3 again and move.
    widget.mousePressEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, pos))
    widget.mouseMoveEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseMove, pos))
    assert widget._disorder_drag_session is not None
    assert len(widget.atoms) == n_atoms_after_first_drag  # no new duplicate
    c3_index = next(i for i, a in enumerate(widget.atoms) if a.label == "C3")
    # The original is dragged, not redirected to its part-2 counterpart.
    assert widget._disorder_drag_session.grabbed_index == c3_index
    assert c3_index in widget._disorder_duplicate_of


def test_ctrl_drag_does_nothing_when_grabbed_atom_is_the_anchor():
    widget = _make_chain_widget3d()
    widget.selected_atoms = {"C1"}
    c1 = widget.atoms[0]
    sx, sy = _project_to_screen(widget, c1.center)
    pos = QtCore.QPointF(sx, sy)

    widget.mousePressEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, pos))
    widget.mouseMoveEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseMove, pos))
    assert widget._disorder_drag_session is None
def test_ctrl_drag_riding_hydrogen_keeps_its_geometry_at_its_carbon():
    """A hydrogen on the dragged moiety must ride its carbon: identical C-H
    bond length and identical H-C-C angle before and after the drag, with the
    offset itself rotating along with the carbon's frame."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("C2", "C", 1.5, 0.0, 0.0, 0),
        Atomtuple("H1", "H", 1.5, 1.0, 0.0, 0),
    ])
    widget.selected_atoms = {"C1"}

    by_label_before = {a.label: a.center.copy() for a in widget.atoms}
    original_offset = by_label_before["H1"] - by_label_before["C2"]
    original_length = float(np.linalg.norm(original_offset))
    original_angle = _bond_angle(
        by_label_before["C1"], by_label_before["C2"], by_label_before["H1"],
    )

    c2 = next(a for a in widget.atoms if a.label == "C2")
    sx, sy = _project_to_screen(widget, c2.center)
    press_pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, press_pos))

    target_world = np.array([1.5, 4.0, 0.0], dtype=np.float32)
    tx, ty = _project_to_screen(widget, target_world)
    move_pos = QtCore.QPointF(tx, ty)
    widget.mouseMoveEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseMove, move_pos))

    by_label = {a.label: a for a in widget.atoms}
    assert "C2B" in by_label and "H1B" in by_label
    new_offset = by_label["H1B"].center - by_label["C2B"].center
    assert np.linalg.norm(new_offset) == pytest.approx(original_length, abs=1e-4)
    assert _bond_angle(
        by_label["C1"].center, by_label["C2B"].center, by_label["H1B"].center,
    ) == pytest.approx(original_angle, abs=1e-4)
    # The carbon's frame turned, so the offset must have turned with it -
    # a translation-only riding rule would leave it unchanged.
    assert np.linalg.norm(new_offset - original_offset) > 0.1
    # Originals are untouched, as with any moiety drag.
    assert by_label["C2"].center == pytest.approx(by_label_before["C2"])
    assert by_label["H1"].center == pytest.approx(by_label_before["H1"])


def test_compute_riding_atoms_finds_every_bonded_hydrogen():
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("H1", "H", 0.0, 1.0, 0.0, 0),
        Atomtuple("C2", "C", 1.5, 0.0, 0.0, 0),
    ])
    label_to_index = {a.label: i for i, a in enumerate(widget.atoms)}
    riding = widget._compute_riding_atoms()
    assert riding == {label_to_index["H1"]: label_to_index["C1"]}


def test_compute_riding_atoms_uses_closest_of_several_bonds():
    """A hydrogen the bond table gave two partners rides on the nearer one,
    and only ever on an atom it is actually bonded to on screen."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("O1", "O", 0.0, 0.0, 0.0, 0),
        Atomtuple("H1", "H", 0.0, 0.98, 0.0, 0),
        Atomtuple("O2", "O", 0.0, 2.1, 0.0, 0),
    ])
    label_to_index = {a.label: i for i, a in enumerate(widget.atoms)}
    h1 = label_to_index["H1"]
    bonded = {
        other for a, b in widget.connections for other in ((b,) if a == h1 else (a,) if b == h1 else ())
    }
    parent = widget._compute_riding_atoms()[h1]
    assert len(bonded) == 2, "test needs a hydrogen with two drawn bonds"
    assert parent in bonded
    assert parent == label_to_index["O1"]


# ------------------------------------------------------------------
# Single free-atom dragging (Ctrl+Shift+drag)
# ------------------------------------------------------------------

def _ctrl_shift_left_mouse_event(event_type, pos) -> QtGui.QMouseEvent:
    mods = (
        QtCore.Qt.KeyboardModifier.ControlModifier
        | QtCore.Qt.KeyboardModifier.ShiftModifier
    )
    return QtGui.QMouseEvent(
        event_type,
        pos,
        pos,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.LeftButton,
        mods,
    )


def test_ctrl_shift_drag_moves_only_the_grabbed_atom():
    """Ctrl+Shift+drag on C3 must move only C3; C1/C2 stay untouched and
    nothing is duplicated."""
    widget = _make_chain_widget3d()
    n_atoms_before = len(widget.atoms)
    c1_before = widget.atoms[0].center.copy()
    c2_before = widget.atoms[1].center.copy()

    c3 = next(a for a in widget.atoms if a.label == "C3")
    sx, sy = _project_to_screen(widget, c3.center)
    press_pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(_ctrl_shift_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, press_pos))
    assert widget._single_atom_drag_index is None  # not yet - press alone never starts it

    target_world = np.array([5.0, 5.0, 0.0], dtype=np.float32)
    tx, ty = _project_to_screen(widget, target_world)
    move_pos = QtCore.QPointF(tx, ty)
    widget.mouseMoveEvent(_ctrl_shift_left_mouse_event(QtCore.QEvent.Type.MouseMove, move_pos))

    assert widget._single_atom_drag_index is not None
    # No duplication at all.
    assert len(widget.atoms) == n_atoms_before

    by_label = {a.label: a for a in widget.atoms}
    assert by_label["C1"].center == pytest.approx(c1_before, abs=1e-9)
    assert by_label["C2"].center == pytest.approx(c2_before, abs=1e-9)
    assert by_label["C3"].center == pytest.approx(target_world, abs=1e-3)
    # Parts/labels are untouched.
    assert by_label["C3"].part == 0
    assert not any(a.label.endswith("B") for a in widget.atoms)

    widget.mouseReleaseEvent(QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonRelease,
        move_pos, move_pos,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    ))
    assert widget._single_atom_drag_index is None


def test_ctrl_shift_click_without_movement_moves_nothing():
    """A plain Ctrl+Shift+click (press+release, no movement) must not move
    or duplicate anything."""
    widget = _make_chain_widget3d()
    n_atoms_before = len(widget.atoms)
    positions_before = {a.label: a.center.copy() for a in widget.atoms}

    c3 = next(a for a in widget.atoms if a.label == "C3")
    sx, sy = _project_to_screen(widget, c3.center)
    pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(_ctrl_shift_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, pos))
    assert widget._single_atom_drag_index is None
    widget.mouseReleaseEvent(QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonRelease, pos, pos,
        QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    ))

    assert len(widget.atoms) == n_atoms_before
    for label, center in positions_before.items():
        by_label = next(a for a in widget.atoms if a.label == label)
        assert by_label.center == pytest.approx(center)


def test_ctrl_shift_drag_ignores_selected_anchors():
    """Ctrl+Shift+drag must behave identically regardless of selection - it
    never treats any atom as an anchor and never builds a moiety."""
    widget = _make_chain_widget3d()
    widget.selected_atoms = {"C1"}  # would be an anchor for plain Ctrl+drag
    n_atoms_before = len(widget.atoms)

    c2 = next(a for a in widget.atoms if a.label == "C2")
    sx, sy = _project_to_screen(widget, c2.center)
    press_pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(_ctrl_shift_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, press_pos))

    target_world = np.array([2.0, 4.0, 0.0], dtype=np.float32)
    tx, ty = _project_to_screen(widget, target_world)
    move_pos = QtCore.QPointF(tx, ty)
    widget.mouseMoveEvent(_ctrl_shift_left_mouse_event(QtCore.QEvent.Type.MouseMove, move_pos))

    assert widget._single_atom_drag_index is not None
    assert widget._disorder_drag_session is None
    assert len(widget.atoms) == n_atoms_before

    by_label = {a.label: a for a in widget.atoms}
    assert by_label["C2"].center == pytest.approx(target_world, abs=1e-3)
    assert by_label["C1"].center == pytest.approx(np.array([0.0, 0.0, 0.0]), abs=1e-9)
    assert by_label["C3"].center == pytest.approx(np.array([3.0, 0.0, 0.0]), abs=1e-9)



# ------------------------------------------------------------------
# Bond-split torsion dragging (Ctrl+drag with a bond selected)
# ------------------------------------------------------------------

def _make_bent_chain_widget3d() -> MoleculeWidget3D:
    """C1 - C2 along +X, then a bent tail C3 - C4 off that axis."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("C2", "C", 1.5, 0.0, 0.0, 0),
        Atomtuple("C3", "C", 2.2, 1.2, 0.0, 0),
        Atomtuple("C4", "C", 3.4, 1.6, 0.0, 0),
    ])
    return widget


def _run_bond_split_drag(widget: MoleculeWidget3D, grab_label: str, target_world):
    """Ctrl+press on *grab_label*, then Ctrl+move to *target_world*."""
    grabbed = next(a for a in widget.atoms if a.label == grab_label)
    sx, sy = _project_to_screen(widget, grabbed.center)
    press_pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(
        _ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, press_pos))
    tx, ty = _project_to_screen(widget, np.asarray(target_world, dtype=np.float32))
    move_pos = QtCore.QPointF(tx, ty)
    widget.mouseMoveEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseMove, move_pos))
    return move_pos


def test_bond_split_drag_uses_torsion_mode():
    widget = _make_bent_chain_widget3d()
    widget.selected_bonds = {("C1", "C2")}
    _run_bond_split_drag(widget, "C3", [2.2, 0.0, 1.4])

    assert widget._disorder_drag_session is not None
    assert widget._disorder_drag_session.mode == 'torsion'


def test_bond_split_drag_anchors_the_far_end_and_duplicates_the_rest():
    """The far bond end is the anchor: it neither moves nor is duplicated,
    while everything from the near end onwards becomes part 2."""
    widget = _make_bent_chain_widget3d()
    widget.selected_bonds = {("C1", "C2")}
    _run_bond_split_drag(widget, "C3", [2.2, 0.0, 1.4])

    by_label = {a.label: a for a in widget.atoms}
    # Far end: untouched, never duplicated.
    assert "C1B" not in by_label
    assert by_label["C1"].center == pytest.approx(np.array([0.0, 0.0, 0.0]), abs=1e-9)
    # Near end and beyond: duplicated into part 2.
    assert {"C2B", "C3B", "C4B"} <= set(by_label)
    for label in ("C2", "C3", "C4"):
        assert by_label[label].part == 1
    for label in ("C2B", "C3B", "C4B"):
        assert by_label[label].part == 2


def test_bond_split_drag_keeps_the_originals_fixed():
    widget = _make_bent_chain_widget3d()
    widget.selected_bonds = {("C1", "C2")}
    before = {a.label: a.center.copy() for a in widget.atoms}
    _run_bond_split_drag(widget, "C3", [2.2, 0.0, 1.4])

    by_label = {a.label: a for a in widget.atoms}
    for label in ("C1", "C2", "C3", "C4"):
        assert by_label[label].center == pytest.approx(before[label], abs=1e-9)


def test_bond_split_drag_lets_the_near_bond_atom_tumble():
    """The near end of the selected bond travels with the fragment rather
    than being pinned, so it may leave the bond axis (a tumble)."""
    widget = _make_bent_chain_widget3d()
    widget.selected_bonds = {("C1", "C2")}
    # A target that no pure rotation about the C1-C2 axis can reach, so the
    # flexibility term has to contribute.
    _run_bond_split_drag(widget, "C3", [3.6, 0.0, 2.6])

    by_label = {a.label: a for a in widget.atoms}
    near = by_label["C2B"].center
    # Distance from the C1-C2 axis (the X axis) must have grown from zero.
    assert float(np.linalg.norm(near[1:])) > 0.01
    # ...while the bond to the fixed far end is still respected.
    assert float(np.linalg.norm(near - by_label["C1"].center)) == pytest.approx(
        1.5, rel=0.1)


def test_bond_split_drag_declines_an_unrelated_bond():
    """Selecting a bond in a different fragment must not start a drag."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("C2", "C", 1.5, 0.0, 0.0, 0),
        Atomtuple("O1", "O", 9.0, 0.0, 0.0, 0),
        Atomtuple("O2", "O", 10.4, 0.0, 0.0, 0),
    ])
    n_atoms_before = len(widget.atoms)
    widget.selected_bonds = {("O1", "O2")}
    _run_bond_split_drag(widget, "C2", [1.5, 1.5, 0.0])

    assert widget._disorder_drag_session is None
    assert len(widget.atoms) == n_atoms_before  # nothing duplicated either


def test_atom_selection_still_uses_elastic_mode():
    """The bond path must not disturb the existing atom-anchored drag."""
    widget = _make_bent_chain_widget3d()
    widget.selected_atoms = {"C1"}
    assert not widget.selected_bonds
    _run_bond_split_drag(widget, "C3", [2.2, 0.0, 1.4])

    assert widget._disorder_drag_session is not None
    assert widget._disorder_drag_session.mode == 'elastic'


# ------------------------------------------------------------------
# Dragging either half of an existing split (part 1 and part 2)
# ------------------------------------------------------------------

def _complete_ctrl_drag(widget: MoleculeWidget3D, grab_label: str, target_world):
    """Full Ctrl press-move-release on *grab_label*; returns the session used."""
    grabbed = next(a for a in widget.atoms if a.label == grab_label)
    sx, sy = _project_to_screen(widget, grabbed.center)
    press_pos = QtCore.QPointF(sx, sy)
    widget.mousePressEvent(
        _ctrl_left_mouse_event(QtCore.QEvent.Type.MouseButtonPress, press_pos))
    tx, ty = _project_to_screen(widget, np.asarray(target_world, dtype=np.float32))
    move_pos = QtCore.QPointF(tx, ty)
    widget.mouseMoveEvent(_ctrl_left_mouse_event(QtCore.QEvent.Type.MouseMove, move_pos))
    session = widget._disorder_drag_session
    widget.mouseReleaseEvent(QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonRelease, move_pos, move_pos,
        QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    ))
    return session


def test_dragging_part_one_after_a_split_moves_the_residual_part():
    """Once split, grabbing an original (part 1) atom drags that half - the
    part-2 copy is left exactly where it was."""
    widget = _make_bent_chain_widget3d()
    widget.selected_atoms = {"C1"}
    _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])
    after_split = {a.label: a.center.copy() for a in widget.atoms}

    _complete_ctrl_drag(widget, "C3", [2.2, -1.4, 0.2])
    now = {a.label: a.center for a in widget.atoms}

    assert not np.allclose(now["C3"], after_split["C3"])       # part 1 moved
    assert now["C3B"] == pytest.approx(after_split["C3B"])     # part 2 untouched
    assert now["C1"] == pytest.approx(np.array([0.0, 0.0, 0.0]), abs=1e-9)


def test_dragging_either_part_never_creates_more_duplicates():
    widget = _make_bent_chain_widget3d()
    widget.selected_atoms = {"C1"}
    _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])
    n_atoms = len(widget.atoms)

    _complete_ctrl_drag(widget, "C3", [2.2, -1.4, 0.2])    # part 1
    _complete_ctrl_drag(widget, "C3B", [2.2, 0.0, -1.4])   # part 2
    _complete_ctrl_drag(widget, "C3", [2.4, -1.0, 0.5])    # part 1 again

    assert len(widget.atoms) == n_atoms
    labels = [a.label for a in widget.atoms]
    assert len(labels) == len(set(labels))  # no duplicate labels either


def test_dragging_part_one_uses_the_part_one_atom_itself():
    widget = _make_bent_chain_widget3d()
    widget.selected_atoms = {"C1"}
    _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])

    session = _complete_ctrl_drag(widget, "C3", [2.2, -1.4, 0.2])
    c3_index = next(i for i, a in enumerate(widget.atoms) if a.label == "C3")
    assert session is not None
    assert session.grabbed_index == c3_index


def test_bond_split_can_drag_both_parts_independently():
    """The same works in torsion mode, and each half keeps rotating about the
    bond with the far end anchored."""
    widget = _make_bent_chain_widget3d()
    widget.selected_bonds = {("C1", "C2")}
    first = _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])
    assert first is not None and first.mode == 'torsion'
    after_split = {a.label: a.center.copy() for a in widget.atoms}

    second = _complete_ctrl_drag(widget, "C3", [2.2, -1.3, 0.3])
    assert second is not None and second.mode == 'torsion'
    now = {a.label: a.center for a in widget.atoms}

    assert not np.allclose(now["C3"], after_split["C3"])
    assert now["C3B"] == pytest.approx(after_split["C3B"])
    assert now["C1"] == pytest.approx(np.array([0.0, 0.0, 0.0]), abs=1e-9)
    # The part-1 fragment still hangs off the anchor at the right distance.
    assert float(np.linalg.norm(now["C2"] - now["C1"])) == pytest.approx(1.5, rel=0.05)


def test_bond_split_dragging_part_two_resolves_the_axis_to_part_two():
    """With the *part-1* bond still selected, grabbing a part-2 atom must
    rotate about the part-2 copy of that bond - not anchor the wrong atom."""
    widget = _make_bent_chain_widget3d()
    widget.selected_bonds = {("C1", "C2")}
    _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])
    after_split = {a.label: a.center.copy() for a in widget.atoms}

    session = _complete_ctrl_drag(widget, "C3B", [2.2, 0.0, -1.5])
    assert session is not None and session.mode == 'torsion'

    labels = {i: a.label for i, a in enumerate(widget.atoms)}
    assert labels[session._solver.far] == "C1"    # anchor is the shared atom
    assert labels[session._solver.near] == "C2B"  # axis follows the part-2 copy

    now = {a.label: a.center for a in widget.atoms}
    assert not np.allclose(now["C3B"], after_split["C3B"])
    assert now["C3"] == pytest.approx(after_split["C3"])


def test_matching_split_atom_maps_between_parts():
    widget = _make_bent_chain_widget3d()
    widget.selected_atoms = {"C1"}
    _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])

    index = {a.label: i for i, a in enumerate(widget.atoms)}
    # Original -> duplicate side and back again.
    assert widget._matching_split_atom(index["C2"], index["C2B"]) == index["C2B"]
    assert widget._matching_split_atom(index["C2B"], index["C2"]) == index["C2"]
    # Same side is a no-op.
    assert widget._matching_split_atom(index["C2"], index["C3"]) == index["C2"]
    # An atom that was never duplicated (the anchor) has only one version.
    assert widget._matching_split_atom(index["C1"], index["C2B"]) == index["C1"]


# ------------------------------------------------------------------
# Disorder-part colouring
# ------------------------------------------------------------------

def test_part_fade_leaves_the_first_part_untouched():
    assert molecule3d._part_fade(0) == 0.0
    assert molecule3d._part_fade(1) == 0.0


def test_part_fade_grows_with_the_part_number_and_is_capped():
    fade2 = molecule3d._part_fade(2)
    fade3 = molecule3d._part_fade(3)
    assert 0.0 < fade2 < fade3
    assert molecule3d._part_fade(99) == pytest.approx(molecule3d._PART_FADE_MAX)


def test_fade_towards_white_blends_and_clamps():
    green = (0.0, 1.0, 0.0)
    assert molecule3d._fade_towards_white(green, 0.0) == pytest.approx(green)
    assert molecule3d._fade_towards_white(green, 1.0) == pytest.approx((1.0, 1.0, 1.0))
    assert molecule3d._fade_towards_white(green, 0.5) == pytest.approx((0.5, 1.0, 0.5))
    # Out-of-range amounts must not produce colours outside [0, 1].
    assert molecule3d._fade_towards_white(green, 5.0) == pytest.approx((1.0, 1.0, 1.0))
    assert molecule3d._fade_towards_white(green, -3.0) == pytest.approx(green)


def test_atom_colour_fades_the_second_part_only():
    widget = _make_bent_chain_widget3d()
    widget.selected_atoms = {"C1"}
    _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])
    widget.selected_atoms.clear()

    by_label = {a.label: a for a in widget.atoms}
    normal = widget._atom_color(by_label["C3"])
    faded = widget._atom_color(by_label["C3B"])

    assert normal == pytest.approx(by_label["C3"].color_f)  # part 1 unchanged
    assert faded != pytest.approx(normal)
    # Paler means every channel moved towards white.
    assert all(f >= n for f, n in zip(faded, normal, strict=True))
    assert any(f > n for f, n in zip(faded, normal, strict=True))


def test_atom_colour_keeps_the_element_hue_ordering():
    """Fading must wash the colour out, not recolour it - so a green atom
    stays greener than it is red even in the second part."""
    widget = MoleculeWidget3D()
    widget.resize(800, 600)
    widget.open_molecule([
        Atomtuple("C1", "C", 0.0, 0.0, 0.0, 0),
        Atomtuple("F1", "F", 1.4, 0.0, 0.0, 2),
    ])
    fluorine = next(a for a in widget.atoms if a.label == "F1")
    faded = widget._atom_color(fluorine)
    assert faded[1] > faded[0]  # still green-dominant


def test_selection_colour_wins_over_part_fade():
    widget = _make_bent_chain_widget3d()
    widget.selected_atoms = {"C1"}
    _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])

    widget.selected_atoms = {"C3B"}
    by_label = {a.label: a for a in widget.atoms}
    assert widget._atom_color(by_label["C3B"]) == pytest.approx(molecule3d._SEL_COLOR)


def test_bond_colour_follows_the_later_part():
    widget = _make_bent_chain_widget3d()
    widget.selected_atoms = {"C1"}
    _complete_ctrl_drag(widget, "C3", [2.2, 0.0, 1.4])
    widget.selected_atoms.clear()

    by_label = {a.label: a for a in widget.atoms}
    part1_bond = widget._bond_color(by_label["C1"], by_label["C2"])
    part2_bond = widget._bond_color(by_label["C1"], by_label["C2B"])

    assert part1_bond == pytest.approx(widget._bond_rgb)
    assert all(p2 >= p1 for p2, p1 in zip(part2_bond, part1_bond, strict=True))
    assert any(p2 > p1 for p2, p1 in zip(part2_bond, part1_bond, strict=True))


def test_undisordered_structure_is_not_faded_at_all():
    widget = _make_bent_chain_widget3d()
    for atom in widget.atoms:
        assert widget._atom_color(atom) == pytest.approx(atom.color_f)
        assert widget._bond_color(atom, atom) == pytest.approx(widget._bond_rgb)


# ------------------------------------------------------------------
# Anisotropic hydrogen atoms
# ------------------------------------------------------------------

def _load3d(path: Path) -> MoleculeWidget3D:
    from fastmolwidget.loader import MoleculeLoader

    widget = MoleculeWidget3D()
    MoleculeLoader(widget).load_file(path)
    return widget


def _hydrogens3d(widget: MoleculeWidget3D) -> list:
    return [a for a in widget.atoms if a.type_ in HYDROGEN_ELEMENTS]


def test_anisotropic_hydrogen_keeps_tensor_3d():
    """Hydrogens must not be excluded from ADP processing."""
    widget = _load3d(data / "nospera2.cif")
    hydrogens = _hydrogens3d(widget)
    assert len(hydrogens) == 2
    for atom in hydrogens:
        assert atom.u_cart is not None
        assert atom.adp_valid
        assert atom.u_iso is not None


def test_anisotropic_hydrogen_in_adp_draw_list_3d():
    """With ADPs on the H is an ellipsoid; with ADPs off a fixed sphere."""
    from fastmolwidget.atoms import HYDROGEN_DISPLAY_RADIUS

    widget = _load3d(data / "nospera2.cif")

    widget.show_adps(True)
    assert {a.label for a in _hydrogens3d(widget)} <= {
        a.label for a in widget._adp_draw_list
    }

    widget.show_adps(False)
    assert not any(a.type_ in HYDROGEN_ELEMENTS for a in widget._adp_draw_list)
    for atom in _hydrogens3d(widget):
        assert atom.display_radius == pytest.approx(HYDROGEN_DISPLAY_RADIUS)


def test_riding_hydrogen_has_no_tensor_3d():
    """A riding hydrogen stays isotropic and keeps the fixed radius."""
    from fastmolwidget.atoms import HYDROGEN_DISPLAY_RADIUS

    widget = _load3d(data / "1979688_small.cif")
    riding = [a for a in _hydrogens3d(widget) if a.u_cart is None]
    assert riding
    for atom in riding:
        assert atom.u_iso is None
        assert atom.display_radius == pytest.approx(HYDROGEN_DISPLAY_RADIUS)
    for show in (True, False):
        widget.show_adps(show)
        assert not any(a.u_cart is None for a in widget._adp_draw_list)


# ------------------------------------------------------------------
# Vectorised geometry builders
# ------------------------------------------------------------------

def _reference_cylinder(p1, p2, radius, color, n_seg=20, selected=False):
    """Straightforward scalar cylinder mesh, as the builder used to do it.

    Kept here purely as the reference the vectorised ``_make_cylinders`` is
    checked against - a bond loop like this cost 0.13 ms *per bond*, which is
    why the real implementation batches every bond into one set of array
    operations.
    """
    axis = p2 - p1
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None, None
    u = axis / length
    ref = np.array([1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0],
                   dtype=np.float32)
    v = np.cross(u, ref)
    v = v / np.linalg.norm(v)
    w = np.cross(u, v)

    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    normals = (np.cos(angles)[:, None] * v[None, :]
               + np.sin(angles)[:, None] * w[None, :])

    verts = np.zeros((2 * n_seg, 10), dtype=np.float32)
    sel_flag = 1.0 if selected else 0.0
    for i in range(n_seg):
        verts[i, :3] = p1 + radius * normals[i]
        verts[i, 3:6] = normals[i]
        verts[i, 6:9] = color
        verts[i, 9] = sel_flag
        verts[n_seg + i, :3] = p2 + radius * normals[i]
        verts[n_seg + i, 3:6] = normals[i]
        verts[n_seg + i, 6:9] = color
        verts[n_seg + i, 9] = sel_flag

    idx = []
    for i in range(n_seg):
        next_i = (i + 1) % n_seg
        idx.extend([i, i + n_seg, next_i, next_i, i + n_seg, next_i + n_seg])
    return verts, np.array(idx, dtype=np.uint32)


def test_batched_cylinders_match_the_scalar_mesh():
    """Batching bonds must not change a single vertex of the mesh."""
    rng = np.random.default_rng(0)
    for trial in range(200):
        p1 = (rng.normal(size=3) * 5).astype(np.float32)
        p2 = (rng.normal(size=3) * 5).astype(np.float32)
        color = tuple(rng.random(3).astype(np.float32))
        selected = trial % 3 == 0
        radius = float(rng.random() * 0.2 + 0.01)

        expected_v, expected_i = _reference_cylinder(
            p1, p2, radius, color, selected=selected,
        )
        got_v, got_i = molecule3d._make_cylinder(
            p1, p2, radius, color, selected=selected,
        )
        assert np.array_equal(got_i, expected_i)
        # float32 round-off only; the maths itself is identical.
        assert got_v == pytest.approx(expected_v, abs=1e-5)


def test_batched_cylinders_handle_axis_aligned_bonds():
    """The perpendicular-vector choice must survive axis-aligned bonds."""
    for direction in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]):
        p1 = np.zeros(3, dtype=np.float32)
        p2 = np.array(direction, dtype=np.float32)
        expected_v, expected_i = _reference_cylinder(p1, p2, 0.1, (0.2, 0.3, 0.4))
        got_v, got_i = molecule3d._make_cylinder(p1, p2, 0.1, (0.2, 0.3, 0.4))
        assert np.array_equal(got_i, expected_i)
        assert got_v == pytest.approx(expected_v, abs=1e-5)
        assert np.isfinite(got_v).all()


def test_batched_cylinders_drop_degenerate_bonds():
    """A zero-length bond has no mesh and must not poison its neighbours."""
    verts, idx, keep = molecule3d._make_cylinders(
        np.array([[0, 0, 0], [1, 2, 3], [0, 0, 0]], dtype=np.float32),
        np.array([[1, 0, 0], [1, 2, 3], [0, 1, 0]], dtype=np.float32),
        0.1,
        np.tile(np.array([0.2, 0.3, 0.4], dtype=np.float32), (3, 1)),
    )
    assert list(keep) == [True, False, True]
    assert len(verts) == 2
    assert np.isfinite(verts).all()
    # Indices stay contiguous across the surviving bonds.
    assert idx.max() == verts.shape[0] * verts.shape[1] - 1


def test_sphere_and_cylinder_geometry_survive_a_real_structure():
    """The vectorised builders produce sane buffers for a loaded file."""
    widget = _load3d(data / "p21c.cif")
    widget._build_geometry()

    assert widget._sphere_count > 0
    assert widget._sphere_verts.size == widget._sphere_count // 6 * 4 * 10
    assert np.isfinite(widget._sphere_verts).all()

    assert widget._cylinder_count > 0
    assert np.isfinite(widget._cylinder_verts).all()
    assert widget._cylinder_idx.max() < widget._cylinder_verts.size // 10


def test_drag_frames_defer_the_density_recontour():
    """Re-contouring the map costs ~50x a whole drag frame's geometry.

    The map does not depend on the atom positions at all - only the clip
    region around the visible atoms does - so the surface is rebuilt once on
    release rather than on every mouse-move event.
    """
    widget = _load3d(data / "p21c.cif")
    widget._density_map = object()  # only its presence is checked here

    rebuilds = []
    widget._build_density_geometry = lambda: rebuilds.append(1)  # type: ignore[method-assign]

    moved = {0: np.asarray(widget.atoms[0].center, dtype=float) + 0.05}

    widget._single_atom_drag_index = 0  # a drag is now in progress
    for _ in range(4):
        widget._apply_drag_positions(moved)

    assert rebuilds == []                       # nothing re-contoured mid-drag
    assert widget._density_needs_rebuild is True

    widget.end_drag()
    assert len(rebuilds) == 1                   # exactly once, on release
    assert widget._density_needs_rebuild is False

    # A second release with nothing pending must not rebuild again.
    widget.end_drag()
    assert len(rebuilds) == 1


def test_drag_frames_rebuild_density_immediately_outside_a_drag():
    """Outside a gesture there is nothing to defer to, so rebuild at once."""
    widget = _load3d(data / "p21c.cif")
    widget._density_map = object()

    rebuilds = []
    widget._build_density_geometry = lambda: rebuilds.append(1)  # type: ignore[method-assign]

    widget._apply_drag_positions(
        {0: np.asarray(widget.atoms[0].center, dtype=float) + 0.05},
    )
    assert len(rebuilds) == 1
    assert widget._density_needs_rebuild is False


def test_moiety_drag_keeps_showing_the_normal_map():
    """The softened-ADP snapping guide is never drawn: during a guided moiety
    drag, and after it, the cage shows the normal residual-density map."""
    pytest.importorskip("fastmolwidget.density_cpp")
    from types import SimpleNamespace

    from fastmolwidget.density import calculate_residual_density
    from fastmolwidget.disorder_drag import DensityGuide

    path = data / "BB_LJ45_a.res"
    widget = _load3d(path)
    widget.show_residual_density()
    normal_verts = widget._density_verts.copy()

    guide_map = calculate_residual_density(
        path, flatten_adps=['C1X', 'CL2', 'CL3', 'H1A', 'H1B'])
    widget._disorder_drag_session = SimpleNamespace(  # a guided moiety drag
        density=DensityGuide.from_map(guide_map))

    widget._apply_drag_positions({0: np.asarray(widget.atoms[0].center, dtype=float)})
    assert np.array_equal(widget._density_verts, normal_verts)

    widget.end_drag()
    assert widget.residual_density_map is not guide_map
    assert np.array_equal(widget._density_verts, normal_verts)


def test_ctrl_delete_deletes_the_selected_bond_and_writes_free():
    from qtpy.QtCore import Qt

    viewer = MoleculeViewer3DWidget()
    viewer.load_file(data / 'BB_LJ45_a.res')
    widget = viewer.render_widget

    def platinum_carbon():
        return [(i, j) for i, j in widget.connections
                if {widget.atoms[i].label, widget.atoms[j].label} == {'PT1', 'C11'}]

    (pair,) = platinum_carbon()
    key = ('C11', 'PT1')
    widget.selected_bonds = {key}
    widget._picked_bond_indices[key] = pair
    widget.keyPressEvent(QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.ControlModifier))

    assert platinum_carbon() == []
    assert 'FREE PT1 C11' in viewer.edit_session.document.text.upper()
    viewer.undo()
    assert len(platinum_carbon()) == 1
