# Third-party sources

## ACT

Adapted from https://github.com/tonyzhaozh/act at commit
`742c753c0d4a5d87076c8f69e5628c79a8cc5488`.
The Lift distribution contains the model code used by the Panda task, the
[ACT license](third_party/lift/act_lift/LICENSE), the
[DETR license](third_party/lift/act_lift/detr/LICENSE) and the upstream
[DETR attribution](third_party/lift/act_lift/detr/README.md). The upstream
bimanual simulation assets, task scripts and example environment are omitted.
The [adapter](scripts/lift/tools/adapt_act.py) changes `detr/models/detr_vae.py`
for 9D states, 7D actions and first/last decoder layer selection, and
`detr/models/backbone.py` for optional torchvision weight initialization.

## Demonstration data

Training uses RoboMimic Lift proficient-human demonstrations, obtained through
`chaoqi-liu/robomimic_mt4_ph` (community conversion) and official source metadata
from `robomimic/robomimic_datasets`, `v1.5/lift/ph/demo_v15.hdf5`.
See upstream dataset cards for attribution and licensing. Original training
videos and demonstration datasets are not included in the ordinary Git repository.

## Visual initialization

ResNet18 ImageNet initialization is provided by torchvision, downloaded from
https://download.pytorch.org/models/resnet18-f37072fd.pth .
The locally saved checkpoint contains the resulting trained model parameters.
No checkpoint download has been published by this project.

## Simulation dependencies

MuJoCo and robosuite are installed dependencies, not relicensed by this project.
No new license for original project code is selected by this documentation.

## Three-dimensional Push-T

[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) is a Git submodule
at `f57e1633ffed59761bc8e568cfe7530c4b33381c`. Its nested
[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) checkout at
`5d0be1499634d3176258c8f2e31f5fe816497b0a` provides the ACT policy and
client/server interfaces. See [Push-T environment requirements](env/pusht/README.md)
for Isaac Sim, Isaac Lab, CuRobo, and the local compatibility patches.

The fixed split uses [RoboDojo demonstrations](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)
for `push_T/arx_x5` at dataset revision
`1127bda94f172d757386945af3eb3a6754d1a4e6`. The fixed92 expert recording is
generated separately. Obtain datasets and simulation assets from their respective
sources and follow the terms supplied by each provider.
