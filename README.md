# pytweezer

Control software for the Rb and CaF tweezer experiments at the Centre for Cold
Matter, Imperial College London. PyQt6 GUIs, ZMQ messaging and sipyco RPC
servers coordinate device drivers (cameras, MOTMaster experiment sequencers)
across the lab PCs.

Documentation: https://coldmatter.github.io/pytweezer/

## Licence

pytweezer is released under the [BSD 3-clause licence](LICENSE).
Copyright © 2026, Imperial College, London. All rights reserved.

## Acknowledgements

pytweezer takes inspiration from other experiment-control software:

- [ARTIQ](https://git.m-labs.hk/M-Labs/artiq) (M-Labs): the experiment
  framework, with its experiments, arguments, scheduler and pipelines, takes
  inspiration from ARTIQ's.
- [ndscan](https://github.com/OxfordIonTrapGroup/ndscan) (Oxford Ion Trap
  Group): our approach to scans, parameters and results takes inspiration
  from ndscan's.
- balic, the experiment-control software of AG Schaetz at the University of
  Freiburg, developed mostly by Markus Debatin, Fabian Thielemann, Pascal
  Weckesser, Joachim Siemund and Thomas Walker. Many of pytweezer's ideas
  were first worked out there.

pytweezer takes ideas from these projects but contains none of their code.
It depends on [sipyco](https://github.com/m-labs/sipyco) (M-Labs) for RPC,
which is distributed under its own licence, LGPL-3.0.
