"""The calculations behind the default analyses, one module each, free of Qt.

A default analysis is offered for an experiment's files when the experiment
names it in ``Experiment.analyses``. Each module holds a calculation;
:mod:`~pytweezer.analyses.default.registry` maps every analysis name to it and
:mod:`~pytweezer.analyses.default.service` runs it on a file. The views and the
``ANALYSES`` registry are in :mod:`pytweezer.GUI.default_analyses`.
"""
