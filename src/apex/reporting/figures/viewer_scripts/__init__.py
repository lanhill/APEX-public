"""Scripts that external programs run to draw a scene.

:mod:`apex.reporting.figures.viewers` writes the scene and starts them as files, each under
``launcher.py``, by the interpreter that has the viewer's Python package (ParaView's own,
or one with ``rips`` or ``pyvista``). They therefore use only the standard library, NumPy,
Matplotlib and that package, and never import APEX.
"""
