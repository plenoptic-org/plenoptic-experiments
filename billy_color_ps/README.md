# Check Color PS implementation

(This directory contains Billy's check of this, see `ps_color_matlab_vs_plen`
for Daniel's. The four helper functions in `compare_matlab_plenoptic.py` are
copied and lightly modified from Daniel's version.)

In matlab, run `get_statististics.m` to generate check files. Edit that file to
change the images and initialization parameters.

That file needs three matlab packages:
[matlabPyrTools](https://github.com/LabForComputationalVision/matlabPyrTools),
[textureSynth](https://github.com/labForComputationalVision/textureSynth), and
[colorTextureSynth](https://www.cns.nyu.edu/pub/eero/colorTextureSynth.tgz)
(that last is link to a tarball hosted on the LCV website, not a github repo).

Then run `compare_matlab_plenoptic.py` to compare the two, editing that file to
set the images and initialization parameters. This requires the color
implementation of the Portilla-Simoncelli model, which (as of this writing) is
on the `color-ps` branch.
