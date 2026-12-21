"""Visual sensing subsystem (Subsystem 1) for ATLAS-Assist.

Keep package initialization free of eager submodule imports so running
`python -m atlas_assist.sensing.frame_inspector` via `runpy` never triggers
a pre-loaded `sys.modules` RuntimeWarning.
"""
